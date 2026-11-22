"""Safe-Fall CoLA run lifecycle: the joystick CoLA run layout with the
Safe-Fall trainer, bundle and checks.

``miniverse.json`` also binds the motion-archive manifest and the
joystick-start bank; resuming with a different prior, archive or bank is
refused.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

from gpc_mjlab.rl import prior as P
from gpc_mjlab.rl.cola import ColaPolicy
from gpc_mjlab.rl.networks import Tracker
from gpc_mjlab.tasks.safe_fall import mdp as M
from gpc_mjlab.tasks.safe_fall.rl import safe_fall_export as X
from gpc_mjlab.tasks.safe_fall.rl.safe_fall import SafeFallTrainer, load_bank, push_conditions
from gpc_mjlab.tasks.safe_fall.rl.safe_fall_cfg import SafeFallCfg
from gpc_mjlab.tasks.steering.rl.cola_run import ColaRun
from gpc_mjlab.tasks.tracking.mdp import observations as O
from gpc_mjlab.tasks.tracking.rl import export as E
from gpc_mjlab.tasks.tracking.rl.stage2_cfg import Stage2Cfg


def policy_from_state(state: dict) -> ColaPolicy:
  """Adapted policy of a Safe-Fall-family state (Safe-Fall or a variant
  with more configuration fields)."""
  cfg = state["cfg"]
  if state.get("task_dim", 60) != M.TASK_DIM:
    raise ValueError(
      f"checkpoint task input is {state.get('task_dim', 60)}-D (state-estimated heights and "
      f"velocity, before 2026-11-22); this code uses the {M.TASK_DIM}-D proprioceptive frame. "
      "Load it with gpc-mjlab b7628b3 or earlier."
    )
  d = state["prior_info"]["d_model"]
  s2 = Stage2Cfg(d_model=d)
  j = O.PolicyJoints.from_teacher(state["prior_info"]["teacher"])
  prior = P.CodePrior(j.obs_dim, d, s2.num_layers, s2.num_heads, s2.dropout)
  prior.load_state_dict(state["prior"])
  tracker = Tracker(j.encoder_dim, j.history_dim, j.num, joints=j)
  tracker.load_state_dict(state["tracker"])
  policy = ColaPolicy(prior, tracker, cfg["action_clip"], cfg["rank"], cfg["alpha"], M.TASK_DIM)
  policy.adapters.load_state_dict(state["adapters"])
  return policy.eval()


def export_checkpoint(
  run_dir: str, bundle_id: str, state: dict, native: str, sha: str, look: dict | None = None
) -> dict:
  """Export, parity-check and closed-loop-check one saved policy state.
  ``look`` is the bundle name, description and controller labels of a
  Safe-Fall variant (``safe_fall_export.build_bundle``)."""
  look = X.SAFE_FALL_LOOK | (look or {})
  binding = json.loads((Path(run_dir) / "miniverse.json").read_text())
  bank = load_bank(Path(binding["provenance"]["starts"]["path"]))
  pushes = push_conditions(state["cfg"]["eval_push_mps"])
  policy = policy_from_state(state)
  graph = X.SafeFallPolicyGraph(policy)
  it = state["iteration"]
  out = Path(run_dir) / "exports" / f"iter_{it:07d}"
  info = X.build_bundle(
    out,
    graph,
    bundle_id,
    {"iteration": it, "native_sha256": sha},
    {"iteration": it},
    bank,
    pushes,
    embodiment_from=Path(run_dir) / "bundle" / "source" / "embodiment",
    look=look,
  )
  onnx = Path(info["onnx"])
  samples = X.parity_samples(bank, it, joints=graph.joints)
  record = {
    "step": it,
    "label": f"iter-{it}",
    "models": {"policy": str(onnx)},
    "onnx": str(onnx),
    "onnx_sha256": info["onnx_sha256"],
    "native": native,
    "native_sha256": sha,
    "prior": state["prior_info"],
    "parity": X.parity(graph, onnx, samples),
    "latency": X.latency(onnx, samples[0]),
    "closed_loop": X.closed_loop_check(out, policy, pushes, controllers=look["controllers"]),
  }
  (out.parent / f"iter_{it:07d}.json").write_text(json.dumps(record, indent=2))
  gc.collect()  # release ONNX Runtime sessions held in reference cycles
  return record


def export_metrics(record: dict) -> dict:
  out = record["parity"] | record["latency"]
  for r in record["closed_loop"]["rollouts"]:
    mode = "damping" if r["controller"] == X.CONTROLLERS[1] else "policy"
    key = f"export/closed_loop_{r['push']}_{mode}"
    out[f"{key}_peak_floor_force_kn"] = r["peak_floor_force_n"] / 1000
    out[f"{key}_final_torso_height_m"] = r["final_torso_height_m"]
    out["export/closed_loop_token_mismatch_steps"] = out.get(
      "export/closed_loop_token_mismatch_steps", 0.0
    ) + float(r["token_mismatch_steps"])
    out["export/closed_loop_max_action_diff"] = max(
      out.get("export/closed_loop_max_action_diff", 0.0), r["max_abs_action_diff"]
    )
  return out


class SafeFallRun(ColaRun):
  stage = "rlft-safe-fall"
  title = "gpc-mjlab Safe-Fall CoLA RLFT"
  run_prefix = "safe-fall"
  export_fn = staticmethod(export_checkpoint)
  eval_keys = (
    "reward/task",
    "peak_floor_force_kn",
    "peak_torso_force_kn",
    "settled_lying_rate",
    "settled_torso_height_m",
    "policy/kl_base_sum",
    "training_state_preserved",
  )
  train_keys = (
    "reward/task",
    "task/torso_height_m",
    "task/lying",
    "task/peak_floor_force_n",
    "policy/kl_base_sum",
    "actor/updates",
    "time/iteration_s",
  )

  def __init__(
    self,
    cfg: SafeFallCfg,
    prior: Path,
    motions: Path,
    starts: Path,
    run_dir: Path,
    device: str,
    name: str,
  ):
    self.motions, self.starts_path = Path(motions), Path(starts).resolve()
    super().__init__(cfg, prior, run_dir, device, name)
    bound = self.binding["provenance"]
    if bound["starts"]["sha256"] != E.sha256(self.starts_path):
      raise ValueError("this run directory was created with a different joystick-start bank")
    if bound["motions_manifest_sha256"] != E.sha256(self.motions / "manifest.json"):
      raise ValueError("this run directory was created with a different motion archive")

  def make_trainer(self) -> SafeFallTrainer:
    return SafeFallTrainer(self.cfg, self.prior_path, self.motions, self.starts_path, self.device)

  def source_bundle(self, out: Path, bundle_id: str, provenance: dict, metadata: dict) -> dict:
    t = self.trainer
    graph = X.SafeFallPolicyGraph(t.policy)
    return X.build_bundle(out, graph, bundle_id, provenance, metadata, t.bank, t.conditions)

  def export_metrics(self, record: dict) -> dict:
    return export_metrics(record)

  def extra_provenance(self) -> dict:
    return {
      "starts": {
        "path": str(self.starts_path),
        "sha256": E.sha256(self.starts_path),
        "meta": self.trainer.bank["meta"],
      },
      "motions_manifest_sha256": E.sha256(self.motions / "manifest.json"),
    }
