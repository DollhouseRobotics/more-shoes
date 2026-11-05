"""Stage 2 run lifecycle: provenance, Miniverse run, loop, checkpoints, resume.

The run directory is the durable identity of one prior-training job, laid out
like Stage 1's: ``miniverse.json`` (run binding, teacher identity),
``miniverse-spool``, ``metrics.jsonl``, ``preservation.jsonl``,
``resume.pt`` (resumable state, every ``latest_interval`` iterations),
``checkpoints/latest.pt`` (latest inference state, same cadence), and
``checkpoints/policy_*.pt`` (numbered retention). Every saved inference step
has its own ``exports/iter_*`` bundle and ``checkpoints.json`` publication
entry, including latest-only saves. Restarting with the same directory and
teacher resumes the same Miniverse run; a different teacher is refused.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from gpc_mjlab.tasks.tracking.mdp.motion_library import MotionLibrary
from gpc_mjlab.tasks.tracking.rl import export as E
from gpc_mjlab.tasks.tracking.rl import stage2_export as X
from gpc_mjlab.tasks.tracking.rl.stage1_run import ORGANIZATION_ID, provenance, upload_bundle
from gpc_mjlab.tasks.tracking.rl.stage2 import Stage2Trainer
from gpc_mjlab.tasks.tracking.rl.stage2_cfg import Stage2Cfg
from gpc_mjlab.tasks.tracking.rl.telemetry import CheckpointPublisher, Telemetry, client

TEACHER_STATUSES = ("smoke", "stage1", "stage1.5-candidate", "stage1.5-accepted")
NAME = "GPC motion prior"


def check_teacher_status(status: str, info: dict) -> None:
  """The launcher declares what the teacher is; refuse inconsistent labels so a
  smoke or Stage 1 tracker is never published as the accepted Stage 1.5 teacher."""
  if status not in TEACHER_STATUSES:
    raise ValueError(f"teacher status must be one of {TEACHER_STATUSES}")
  stage = info["stage"]
  if ("smoke" in stage or "smoke" in info) != (status == "smoke"):
    raise ValueError(f"teacher file stage {stage!r} does not match status {status!r}")
  if status.startswith("stage1.5") and stage != "1.5":
    raise ValueError(f"status {status!r} needs a Stage 1.5 checkpoint, got stage {stage!r}")
  if status == "stage1" and stage != "1":
    raise ValueError(f"status 'stage1' needs a Stage 1 checkpoint, got stage {stage!r}")


class Stage2Run:
  def __init__(
    self,
    cfg: Stage2Cfg,
    motions: Path,
    teacher: Path,
    teacher_status: str,
    run_dir: Path,
    device: str,
    name: str,
  ):
    self.cfg, self.motions, self.run_dir, self.device = cfg, Path(motions), Path(run_dir), device
    self.run_dir.mkdir(parents=True, exist_ok=True)
    self.job_id = name
    self.trainer = Stage2Trainer(cfg, self.motions, Path(teacher), device)
    check_teacher_status(teacher_status, self.trainer.teacher_info)
    self.teacher_status = teacher_status
    self.start_names = list(cfg.example_clips) or E.select_examples(self.motions)
    self.starts = MotionLibrary(self.motions, "cpu", clip_names=self.start_names)
    self.binding_path = self.run_dir / "miniverse.json"
    self.binding = self._bind_miniverse()
    self.telemetry = Telemetry(self.run_dir, self.binding["run_id"], cfg.flush_seconds)
    self.publisher = CheckpointPublisher(self.run_dir, self.telemetry.run, self.job_id)

  # --- Miniverse binding --------------------------------------------------
  def _graph(self) -> X.PriorPolicyGraph:
    t, c = self.trainer, self.cfg
    return X.PriorPolicyGraph(t.prior, t.teacher, c.top_p, c.temperature, c.action_clip)

  def _metadata(self, prov: dict) -> dict:
    return {
      "stage": "gpc-mjlab Stage 2 generative prior",
      "job": self.job_id,
      "width": {"d_model": self.cfg.d_model, "ff": self.cfg.ff_size},
      "sampling": {"top_p": self.cfg.top_p, "temperature": self.cfg.temperature},
      "teacher": self.trainer.teacher_info | {"status": self.teacher_status},
      "start_poses": self.start_names,
      "code": prov["code"],
      "dataset_revision": prov["dataset"].get("revision"),
      "robot": prov["robot"],
      "visibility": "private",
    }

  def _bind_miniverse(self) -> dict:
    teacher = self.trainer.teacher_info
    if self.binding_path.exists():
      binding = json.loads(self.binding_path.read_text())
      if binding["teacher"]["sha256"] != teacher["sha256"]:
        raise ValueError("this run directory was created with a different teacher checkpoint")
      return binding
    prov = provenance(self.cfg, self.motions, self.device, self.start_names)
    prov |= {"stage": "2", "teacher": teacher | {"status": self.teacher_status}}
    bundle_id = f"gpc-mjlab-stage2-{self.job_id}"
    info = X.build_bundle(
      self.run_dir / "bundle" / "source",
      self._graph(),
      self.starts,
      self.cfg.demo_seeds,
      bundle_id,
      NAME,
      {"iteration": 0, "job": self.job_id},
      self._metadata(prov),
    )
    uploaded = upload_bundle(Path(info["archive"]), f"{bundle_id}:{info['archive_sha256']}")
    revision = uploaded.get("revisionId") or uploaded.get("revision", {}).get("id")
    if uploaded.get("state") != "ready" or not revision:
      raise RuntimeError(f"source bundle not ready: {uploaded}")
    run = (
      client()
      .training(spool_dir=self.run_dir / "miniverse-spool")
      .create(
        f"gpc-mjlab stage2 {self.job_id}",
        bundle_id,
        revision,
        organization_id=ORGANIZATION_ID,
        project="gpc-mjlab",
        config=prov,
        tags=["stage2", "prior", f"width-{self.cfg.d_model}", f"teacher-{self.teacher_status}"],
        idempotency_key=f"gpc-mjlab:stage2:{self.job_id}",
      )
    )
    binding = {
      "run_id": run.id,
      "bundle_id": bundle_id,
      "source_revision": revision,
      "source_bundle": info,
      "upload": uploaded,
      "teacher": teacher | {"status": self.teacher_status},
      "provenance": prov,
      "created": time.time(),
    }
    self.binding_path.write_text(json.dumps(binding, indent=2))
    return binding

  # --- checkpoints ------------------------------------------------------------
  def _save(self, state: dict, path: Path) -> None:
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)

  def save_latest(self) -> None:
    """Resumable state plus the latest inference state (GPC-code 'last' cadence)."""
    self._save(self.trainer.resumable_state(), self.run_dir / "resume.pt")
    self._save(self.trainer.policy_state(), self.run_dir / "checkpoints" / "latest.pt")

  def policy_checkpoint(self, *, numbered: bool = True) -> dict:
    t, it = self.trainer, self.trainer.iteration
    filename = f"policy_{it:07d}.pt" if numbered else "latest.pt"
    native = self.run_dir / "checkpoints" / filename
    self._save(t.policy_state(), native)
    graph = self._graph()
    out = self.run_dir / "exports" / f"iter_{it:07d}"
    info = X.build_bundle(
      out,
      graph,
      self.starts,
      self.cfg.demo_seeds,
      self.binding["bundle_id"],
      NAME,
      {"iteration": it, "job": self.job_id, "native_sha256": E.sha256(native)},
      {"iteration": it},
      embodiment_from=self.run_dir / "bundle" / "source" / "embodiment",
    )
    onnx = Path(info["onnx"])
    parity = X.parity(graph, onnx, X.parity_samples(self.starts, it))
    loop = X.closed_loop_check(out, self.starts, t.prior, t.teacher, self.cfg)
    record = {
      "step": it,
      "label": f"iter-{it}",
      "models": {"prior": str(onnx)},
      "onnx": str(onnx),
      "onnx_sha256": info["onnx_sha256"],
      "native": str(native),
      "native_sha256": E.sha256(native),
      "teacher": t.teacher_info | {"status": self.teacher_status},
      "parity": parity,
      "latency": X.latency(onnx),
      "closed_loop": loop,
    }
    (out.parent / f"iter_{it:07d}.json").write_text(json.dumps(record, indent=2))
    self.publisher.submit(record)
    return (
      parity
      | record["latency"]
      | {
        "export/closed_loop_survival_rate": loop["survival_rate"],
        "export/closed_loop_mean_survival_s": loop["mean_survival_s"],
        "export/closed_loop_token_mismatch_steps": float(loop["token_mismatch_steps"]),
        "export/closed_loop_max_action_diff": loop["max_abs_action_diff"],
      }
    )

  # --- loop ---------------------------------------------------------------------
  def log(self, metrics: dict, step: int) -> None:
    metrics = (
      metrics
      | self.publisher.summary()
      | {
        "telemetry/flushes": float(self.telemetry.flushes),
        "telemetry/flush_failures": float(self.telemetry.flush_failures),
      }
    )
    self.telemetry.log(metrics, step)

  def evaluate(self) -> None:
    t = self.trainer
    metrics, before, after = t.evaluate()
    with (self.run_dir / "preservation.jsonl").open("a") as f:
      record = {"iteration": t.iteration, "before": before, "after": after}
      f.write(json.dumps(record | {"preserved": before == after}) + "\n")
    self.log(metrics, t.iteration)
    shown = ("heldout_val/token_cross", "gen_val/surv", "gen_val/code_match", "eval/")
    print(
      f"[eval] it={t.iteration} "
      + " ".join(f"{k}={v:.4g}" for k, v in sorted(metrics.items()) if k.startswith(shown)),
      flush=True,
    )

  def run(self, iterations: int) -> None:
    cfg, t = self.cfg, self.trainer
    resume = self.run_dir / "resume.pt"
    if resume.exists():
      t.load_resumable(torch.load(resume, map_location=self.device, weights_only=False))
      print(f"[resume] iteration {t.iteration}, transitions {t.transitions}", flush=True)
    else:
      t.start()
      self.evaluate()  # untrained-prior baseline at iteration 0
    per_iteration = cfg.num_envs * cfg.rollout_steps
    stop = min(iterations, cfg.max_transitions // per_iteration)
    while t.iteration < stop:
      t.train_iteration()
      it = t.iteration
      if it % cfg.log_interval == 0:
        stats = t.pop_stats()
        self.log(stats, it)
        keys = ("prior/loss", "prior/accuracy", "episodes/length_s", "time/iteration_s")
        print(
          f"[train] it={it} " + " ".join(f"{k}={stats[k]:.4g}" for k in keys if k in stats),
          flush=True,
        )
      if it % cfg.eval_interval == 0 or it == stop:
        self.evaluate()
      numbered = it % cfg.checkpoint_interval == 0 or it == stop
      latest = it % cfg.latest_interval == 0 or it == stop
      if numbered or latest:
        self.log(self.policy_checkpoint(numbered=numbered), it)
      if latest:
        self.save_latest()
    self.publisher.wait(3600)
    self.log(self.publisher.summary(), t.iteration)
    self.telemetry.close()
