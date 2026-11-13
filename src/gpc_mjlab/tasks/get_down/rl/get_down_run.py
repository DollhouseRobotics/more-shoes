"""Get-down CoLA run lifecycle: the Safe-Fall run with the get-down
trainer, bundle labels and printed keys.

The policy graph, Miniverse controller and checks are Safe-Fall's (same task
input). ``miniverse.json`` also binds the AMP reference clips.
"""

from __future__ import annotations

from pathlib import Path

from gpc_mjlab.tasks.get_down.rl.get_down import GetDownTrainer
from gpc_mjlab.tasks.safe_fall.rl import safe_fall_export as X
from gpc_mjlab.tasks.safe_fall.rl import safe_fall_run as SF

LOOK = dict(
  name="GPC get down (CoLA)",
  description=(
    "Task-adapted generative prior that lowers the robot onto its back slowly and "
    "naturally from wherever it is: standing, walking or just pushed. Trained with an "
    "adversarial motion prior on a smooth get-down-on-back reference, a pelvis-height "
    "reward and floor-impact penalties. Switch to damping mode to compare."
  ),
  controllers=("Get down", X.CONTROLLERS[1]),
)


def export_checkpoint(run_dir: str, bundle_id: str, state: dict, native: str, sha: str) -> dict:
  return SF.export_checkpoint(run_dir, bundle_id, state, native, sha, look=LOOK)


class GetDownRun(SF.SafeFallRun):
  stage = "rlft-get-down"
  title = "gpc-mjlab get-down CoLA RLFT (AMP)"
  run_prefix = "get-down"
  tags = ("rlft", "cola", "get-down", "amp")
  export_fn = staticmethod(export_checkpoint)
  eval_keys = (
    "reward/task",
    "reward/amp_style",
    "peak_floor_force_kn",
    "peak_pelvis_down_speed_mps",
    "settled_on_back_rate",
    "settled_pelvis_height_m",
    "policy/kl_base_sum",
    "training_state_preserved",
  )
  train_keys = (
    "reward/task",
    "reward/amp_style",
    "reward/pelvis_height",
    "task/on_back",
    "task/peak_floor_force_n",
    "disc/accuracy",
    "policy/kl_base_sum",
    "actor/updates",
    "time/iteration_s",
  )

  def make_trainer(self) -> GetDownTrainer:
    return GetDownTrainer(self.cfg, self.prior_path, self.motions, self.starts_path, self.device)

  def source_bundle(self, out: Path, bundle_id: str, provenance: dict, metadata: dict) -> dict:
    t = self.trainer
    graph = X.SafeFallPolicyGraph(t.policy)
    return X.build_bundle(
      out, graph, bundle_id, provenance, metadata, t.bank, t.conditions, look=LOOK
    )

  def extra_provenance(self) -> dict:
    return super().extra_provenance() | {"amp_reference": self.trainer.reference_info}
