"""Dollhouse G1 (g1_body25_head2) Stage 1 tracking environment variants."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg

from super_adapter.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from super_adapter.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg


def dollhouse_g1_tracking_env_cfg(
  num_envs: int = 4096,
  play: bool = False,
  reset_perturbation: bool | None = None,
  shoe_probability: float = 0.0,
  shoe_solref: bool = False,
  actuator_friction: bool = False,
  shoe_ranges: dict | None = None,
  shoe_profile: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Training variant, or ``play``: nominal physics and no reset perturbation.

  ``reset_perturbation`` overrides the reset-pose perturbation independently
  (evaluation keeps training physics randomization but starts on reference).
  ``shoe_probability`` puts random shoes on that fraction of resets (events.py).
  """
  perturb = (not play) if reset_perturbation is None else reset_perturbation
  cfg = make_tracking_env_cfg(
    num_envs,
    nominal_physics=play,
    reset_perturbation=perturb,
    shoe_probability=shoe_probability,
    shoe_solref=shoe_solref,
    actuator_friction=actuator_friction,
    shoe_ranges=shoe_ranges,
    shoe_profile=shoe_profile,
  )
  cfg.scene.entities = {"robot": G1.get_dollhouse_g1_robot_cfg()}
  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  action.scale = {f"^{n}$": s for n, s in G1.ACTION_SCALE.items()}
  return cfg
