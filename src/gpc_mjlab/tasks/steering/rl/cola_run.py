"""Joystick CoLA run lifecycle: Miniverse run, loop, checkpoints and resume.

Layout like Stage 2: ``config.json``, ``miniverse.json`` (run binding and the
frozen prior's identity), ``miniverse-spool``, ``metrics.jsonl``,
``preservation.jsonl``, ``resume.pt``, ``checkpoints/latest.pt`` and numbered
``checkpoints/policy_*.pt``, ``exports/iter_*`` with one ledger entry in
``checkpoints.json`` per published step. Re-running with the same directory
resumes the same Miniverse run; a different prior is refused.

``offline`` (owner decision 2026-11-10, during a Miniverse bundle-upload
outage) builds the same source bundle and exports, with their parity and
closed-loop checks, but creates no Miniverse run, uploads no metrics and
publishes no checkpoints; ``miniverse.json`` then records ``"offline": true``.
"""

from __future__ import annotations

import gc
import json
import time
import traceback
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import torch

from gpc_mjlab.rl import prior as P
from gpc_mjlab.rl.cola import ColaPolicy
from gpc_mjlab.rl.networks import Tracker
from gpc_mjlab.tasks.steering.rl import cola_export as X
from gpc_mjlab.tasks.steering.rl.cola import ColaTrainer
from gpc_mjlab.tasks.steering.rl.cola_cfg import ColaCfg
from gpc_mjlab.tasks.tracking.mdp import observations as O
from gpc_mjlab.tasks.tracking.rl import export as E
from gpc_mjlab.tasks.tracking.rl.stage1 import HISTORY_DIM
from gpc_mjlab.tasks.tracking.rl.stage1_run import ORGANIZATION_ID, provenance, upload_bundle
from gpc_mjlab.tasks.tracking.rl.stage2_async import CTX, export_worker_init
from gpc_mjlab.tasks.tracking.rl.stage2_cfg import Stage2Cfg
from gpc_mjlab.tasks.tracking.rl.telemetry import CheckpointPublisher, Telemetry, client


def _policy_from_state(state: dict) -> ColaPolicy:
  cfg = ColaCfg.from_dict(state["cfg"])
  d = state["prior_info"]["d_model"]
  s2 = Stage2Cfg(d_model=d)
  prior = P.CodePrior(O.OBS_DIM, d, s2.num_layers, s2.num_heads, s2.dropout)
  prior.load_state_dict(state["prior"])
  tracker = Tracker(O.ENCODER_DIM, HISTORY_DIM, 27)
  tracker.load_state_dict(state["tracker"])
  policy = ColaPolicy(prior, tracker, cfg.action_clip, cfg.rank, cfg.alpha)
  policy.adapters.load_state_dict(state["adapters"])
  return policy.eval()


def export_checkpoint(run_dir: str, bundle_id: str, state: dict, native: str, sha: str) -> dict:
  """Export, parity-check and closed-loop-check one saved policy state."""
  cfg = ColaCfg.from_dict(state["cfg"])
  policy = _policy_from_state(state)
  graph = X.ColaPolicyGraph(policy, cfg)
  it = state["iteration"]
  out = Path(run_dir) / "exports" / f"iter_{it:07d}"
  info = X.build_bundle(
    out,
    graph,
    bundle_id,
    {"iteration": it, "native_sha256": sha},
    {"iteration": it},
    cfg.speed_max,
    embodiment_from=Path(run_dir) / "bundle" / "source" / "embodiment",
    gaze=X.gaze_constants(cfg),
  )
  onnx = Path(info["onnx"])
  record = {
    "step": it,
    "label": f"iter-{it}",
    "models": {"policy": str(onnx)},
    "onnx": str(onnx),
    "onnx_sha256": info["onnx_sha256"],
    "native": native,
    "native_sha256": sha,
    "prior": state["prior_info"],
    "parity": X.parity(graph, onnx, X.parity_samples(it)),
    "latency": X.latency(onnx),
    "closed_loop": X.closed_loop_check(out, policy, cfg.fallen_height),
  }
  (out.parent / f"iter_{it:07d}.json").write_text(json.dumps(record, indent=2))
  # Free ONNX Runtime sessions held in reference cycles: the long-lived export
  # worker rarely runs a full collection, so their threads would accumulate.
  gc.collect()
  return record


def export_metrics(record: dict) -> dict:
  loop = record["closed_loop"]
  out = record["parity"] | record["latency"]
  out |= {
    "export/closed_loop_fell": float(loop["fell_at_step"] >= 0),
    "export/closed_loop_token_mismatch_steps": float(loop["token_mismatch_steps"]),
    "export/closed_loop_max_action_diff": loop["max_abs_action_diff"],
  }
  for i, seg in enumerate(loop["segments"]):
    out[f"export/closed_loop_seg{i}_forward_mps"] = seg["mean_body_velocity_second_half"][0]
    out[f"export/closed_loop_seg{i}_left_mps"] = seg["mean_body_velocity_second_half"][1]
    out[f"export/closed_loop_seg{i}_look_yaw_range_rad"] = seg["look_yaw_range_rad"]
  return out


class ColaRun:
  def __init__(
    self,
    cfg: ColaCfg,
    prior: Path,
    run_dir: Path,
    device: str,
    name: str,
    offline: bool = False,
  ):
    self.cfg, self.run_dir, self.device, self.job_id = cfg, Path(run_dir), device, name
    self.offline = offline
    self.prior_path = Path(prior)
    self.trainer = ColaTrainer(cfg, self.prior_path, device)
    self.run_dir.mkdir(parents=True, exist_ok=True)
    self.binding_path = self.run_dir / "miniverse.json"
    self.binding = self._bind_miniverse()
    self.telemetry = Telemetry(self.run_dir, self.binding["run_id"], cfg.flush_seconds)
    self.publisher = (
      None if offline else CheckpointPublisher(self.run_dir, self.telemetry.run, self.job_id)
    )
    self.exporter: ProcessPoolExecutor | None = None
    self.exports: list[tuple[int, Future]] = []
    self.export_failures = 0

  def _bind_miniverse(self) -> dict:
    info = self.trainer.prior_info
    if self.binding_path.exists():
      binding = json.loads(self.binding_path.read_text())
      if binding["prior"]["sha256"] != info["sha256"]:
        raise ValueError("this run directory was created with a different Stage 2 prior")
      if binding.get("offline", False) != self.offline:
        raise ValueError("--offline must match how this run directory was created")
      return binding
    prov = provenance(self.cfg, None, self.device, [])  # RLFT uses no motion corpus
    prov |= {"stage": "rlft-cola", "prior": info}
    bundle_id = f"gpc-mjlab-rlft-{self.job_id}"
    meta = {
      "stage": "gpc-mjlab joystick CoLA RLFT",
      "job": self.job_id,
      "prior": info,
      "code": prov["code"],
      "robot": prov["robot"],
      "visibility": "private",
    }
    built = X.build_bundle(
      self.run_dir / "bundle" / "source",
      X.ColaPolicyGraph(self.trainer.policy, self.cfg),
      bundle_id,
      {"iteration": 0, "job": self.job_id},
      meta,
      self.cfg.speed_max,
      gaze=X.gaze_constants(self.cfg),
    )
    if self.offline:
      binding = {
        "offline": True,
        "run_id": None,
        "bundle_id": bundle_id,
        "source_bundle": built,
        "prior": info,
        "provenance": prov,
        "created": time.time(),
      }
      self.binding_path.write_text(json.dumps(binding, indent=2))
      return binding
    uploaded = upload_bundle(Path(built["archive"]), f"{bundle_id}:{built['archive_sha256']}")
    revision = uploaded.get("revisionId") or uploaded.get("revision", {}).get("id")
    if uploaded.get("state") != "ready" or not revision:
      raise RuntimeError(f"source bundle not ready: {uploaded}")
    run = (
      client()
      .training(spool_dir=self.run_dir / "miniverse-spool")
      .create(
        f"gpc-mjlab rlft {self.job_id}",
        bundle_id,
        revision,
        organization_id=ORGANIZATION_ID,
        project="gpc-mjlab",
        config=prov,
        tags=["rlft", "cola", "joystick", f"prior-{info['iteration']}"],
        idempotency_key=f"gpc-mjlab:rlft:{self.job_id}",
      )
    )
    binding = {
      "run_id": run.id,
      "bundle_id": bundle_id,
      "source_revision": revision,
      "source_bundle": built,
      "upload": uploaded,
      "prior": info,
      "provenance": prov,
      "created": time.time(),
    }
    self.binding_path.write_text(json.dumps(binding, indent=2))
    return binding

  def _save(self, state: dict, path: Path) -> None:
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)

  def checkpoint(self, numbered: bool) -> None:
    t, it = self.trainer, self.trainer.iteration
    self._save(t.resumable_state(), self.run_dir / "resume.pt")
    state = t.policy_state()
    native = self.run_dir / "checkpoints" / (f"policy_{it:07d}.pt" if numbered else "latest.pt")
    self._save(state, native)
    args = (str(self.run_dir), self.binding["bundle_id"], state, str(native), E.sha256(native))
    if self.exporter is None:
      record = export_checkpoint(*args)
      if self.publisher is not None:
        self.publisher.submit(record)
      self.log(export_metrics(record), it)
    else:
      self.exports.append((it, self.exporter.submit(export_checkpoint, *args)))

  def drain_exports(self, wait: bool = False) -> None:
    while self.exports and (wait or self.exports[0][1].done()):
      step, future = self.exports.pop(0)
      try:
        record = future.result()
      except Exception as error:  # native checkpoint kept on disk; training continues
        self.export_failures += 1
        print(f"[export] step {step} failed:\n{traceback.format_exc()}", flush=True)
        if isinstance(error, BrokenProcessPool) and not wait:
          self.exporter.shutdown(wait=False)
          self.exporter = self._start_exporter()
        continue
      if self.publisher is not None:
        self.publisher.submit(record)
      self.log(export_metrics(record), record["step"])

  def _start_exporter(self) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(
      self.cfg.export_workers, mp_context=CTX, initializer=export_worker_init, initargs=(2,)
    )

  def log(self, metrics: dict, step: int) -> None:
    if self.publisher is not None:
      metrics = metrics | self.publisher.summary()
    metrics |= {
      "telemetry/flushes": float(self.telemetry.flushes),
      "telemetry/flush_failures": float(self.telemetry.flush_failures),
      "export/backlog": float(len(self.exports)),
      "export/failures": float(self.export_failures),
    }
    self.telemetry.log(metrics, step)

  def evaluate(self, base: bool = False) -> None:
    t = self.trainer
    metrics, before, after = t.evaluate(base=base)
    with (self.run_dir / "preservation.jsonl").open("a") as f:
      rec = {"iteration": t.iteration, "base": base, "before": before, "after": after}
      f.write(json.dumps(rec | {"preserved": before == after}) + "\n")
    self.log(metrics, t.iteration)
    p = "eval_base" if base else "eval"
    keys = (
      "reward/task",
      "success_rate",
      "survival_rate",
      "task/velocity_error_mps",
      "task/facing_error_rad",
      "idle/gaze_error_rad",
      "idle/head_yaw_from_pelvis_rad",
      "idle/offcenter_look_error_rad",
      "idle/arm_offset_rad",
      "idle/pelvis_speed_mps",
      "idle/ankle_speed_mps",
      "policy/kl_base_sum",
      "training_state_preserved",
    )
    print(
      f"[{p}] it={t.iteration} " + " ".join(f"{k}={metrics[f'{p}/{k}']:.4g}" for k in keys),
      flush=True,
    )

  def run(self, iterations: int) -> None:
    cfg, t = self.cfg, self.trainer
    resume = self.run_dir / "resume.pt"
    if resume.exists():
      t.load_resumable(torch.load(resume, map_location="cpu", weights_only=False))
      print(f"[resume] iteration {t.iteration}", flush=True)
    else:
      t.start()
      self.evaluate(base=True)  # frozen-prior baseline, same seeds
    if cfg.export_workers > 0:
      self.exporter = self._start_exporter()
    stop = min(iterations, cfg.target_transitions // (cfg.num_envs * cfg.rollout_steps))
    try:
      while t.iteration < stop:
        t.train_iteration()
        it = t.iteration
        stats = t.pop_stats()
        self.log(stats, it)
        keys = (
          "reward/task",
          "task/velocity_error_mps",
          "task/facing_error_rad",
          "idle/gaze_error_rad",
          "episodes/length_s",
          "policy/kl_base_sum",
          "actor/updates",
          "time/iteration_s",
        )
        print(
          f"[train] it={it} " + " ".join(f"{k}={stats[k]:.4g}" for k in keys if k in stats),
          flush=True,
        )
        if it % cfg.eval_interval == 0 or it == stop:
          self.evaluate()
        if it % cfg.checkpoint_interval == 0 or it == stop:
          self.checkpoint(numbered=it % cfg.numbered_interval == 0 or it == stop)
        self.drain_exports()
    finally:
      self.drain_exports(wait=True)
      if self.exporter is not None:
        self.exporter.shutdown()
      if self.publisher is not None:
        self.publisher.wait(3600)
        self.log(self.publisher.summary(), t.iteration)
      self.telemetry.close()
