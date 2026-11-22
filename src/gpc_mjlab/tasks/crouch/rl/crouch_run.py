"""Crouch CoLA run lifecycle: the joystick CoLA run layout with the crouch
trainer, bundle and checks. Re-running with the same directory resumes the
same Miniverse run; a different prior is refused."""

from __future__ import annotations

import gc
import json
from pathlib import Path

from gpc_mjlab.rl import prior as P
from gpc_mjlab.rl.cola import ColaPolicy
from gpc_mjlab.rl.networks import Tracker
from gpc_mjlab.tasks.crouch.rl import crouch_export as X
from gpc_mjlab.tasks.crouch.rl.crouch import CrouchTrainer
from gpc_mjlab.tasks.crouch.rl.crouch_cfg import CrouchCfg
from gpc_mjlab.tasks.crouch.rl.crouch_env import TASK_DIM
from gpc_mjlab.tasks.steering.rl.cola_run import ColaRun
from gpc_mjlab.tasks.tracking.mdp import observations as O
from gpc_mjlab.tasks.tracking.rl.stage2_cfg import Stage2Cfg


def policy_from_state(state: dict) -> ColaPolicy:
  cfg = CrouchCfg.from_dict(state["cfg"])
  d = state["prior_info"]["d_model"]
  s2 = Stage2Cfg(d_model=d)
  j = O.PolicyJoints.from_teacher(state["prior_info"]["teacher"])
  prior = P.CodePrior(j.obs_dim, d, s2.num_layers, s2.num_heads, s2.dropout)
  prior.load_state_dict(state["prior"])
  tracker = Tracker(j.encoder_dim, j.history_dim, j.num, joints=j)
  tracker.load_state_dict(state["tracker"])
  policy = ColaPolicy(prior, tracker, cfg.action_clip, cfg.rank, cfg.alpha, TASK_DIM)
  policy.adapters.load_state_dict(state["adapters"])
  return policy.eval()


def export_checkpoint(run_dir: str, bundle_id: str, state: dict, native: str, sha: str) -> dict:
  """Export, parity-check and closed-loop-check one saved policy state."""
  cfg = CrouchCfg.from_dict(state["cfg"])
  policy = policy_from_state(state)
  graph = X.CrouchPolicyGraph(policy)
  it = state["iteration"]
  out = Path(run_dir) / "exports" / f"iter_{it:07d}"
  info = X.build_bundle(
    out,
    graph,
    bundle_id,
    {"iteration": it, "native_sha256": sha},
    {"iteration": it},
    embodiment_from=Path(run_dir) / "bundle" / "source" / "embodiment",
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
    "parity": X.parity(graph, onnx, X.parity_samples(it, joints=graph.joints)),
    "latency": X.latency(onnx, joints=graph.joints),
    "closed_loop": X.closed_loop_check(out, policy, cfg.fallen_height),
  }
  (out.parent / f"iter_{it:07d}.json").write_text(json.dumps(record, indent=2))
  gc.collect()  # release ONNX Runtime sessions held in reference cycles
  return record


def export_metrics(record: dict) -> dict:
  loop = record["closed_loop"]
  out = record["parity"] | record["latency"]
  out |= {
    "export/closed_loop_token_mismatch_steps": float(loop["token_mismatch_steps"]),
    "export/closed_loop_max_action_diff": loop["max_abs_action_diff"],
  }
  for r in loop["rollouts"]:
    key = f"export/closed_loop_seed{r['seed']}"
    out[f"{key}_fell"] = float(r["fell_at_step"] >= 0)
    out[f"{key}_final_pelvis_height_m"] = r["final_pelvis_height_m"]
    out[f"{key}_final_torso_height_m"] = r["final_torso_height_m"]
  return out


class CrouchRun(ColaRun):
  stage = "rlft-crouch"
  title = "gpc-mjlab crouch CoLA RLFT"
  run_prefix = "crouch"
  export_fn = staticmethod(export_checkpoint)
  eval_keys = (
    "reward/task",
    "success_rate",
    "survival_rate",
    "final_pelvis_height_m",
    "final_torso_height_m",
    "final_heading_change_deg",
    "final_drift_m",
    "policy/kl_base_sum",
    "training_state_preserved",
  )
  train_keys = (
    "reward/task",
    "task/pelvis_height_m",
    "task/torso_height_m",
    "task/yaw_rate_radps",
    "task/planar_speed_mps",
    "task/fallen",
    "episodes/length_s",
    "policy/kl_base_sum",
    "actor/updates",
    "time/iteration_s",
  )

  def make_trainer(self) -> CrouchTrainer:
    return CrouchTrainer(self.cfg, self.prior_path, self.device)

  def source_bundle(self, out: Path, bundle_id: str, provenance: dict, metadata: dict) -> dict:
    graph = X.CrouchPolicyGraph(self.trainer.policy)
    return X.build_bundle(out, graph, bundle_id, provenance, metadata)

  def export_metrics(self, record: dict) -> dict:
    return export_metrics(record)
