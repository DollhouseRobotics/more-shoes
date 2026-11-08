"""Safe-Fall CoLA RLFT configuration.

Values marked Paper are Robo-GPC Appendix A.4 (Table 4 and the Safe-Fall
paragraph). Adapter and PPO settings are the shared CoLA RLFT settings
(``RlftCfg``, G1 gpc single-GPU recipe) except where overridden here. Values
marked Choice fill gaps the paper leaves open and are recorded in
docs/safe-fall-implementation.md.
"""

from __future__ import annotations

from dataclasses import dataclass

from gpc_mjlab.tasks.steering.rl.cola_cfg import RlftCfg


@dataclass
class SafeFallCfg(RlftCfg):
  # --- Paper: KL and starts -----------------------------------------------
  kl_beta: float = 0.05  # relative to the unconditioned prior
  joystick_fraction: float = 0.5  # resets replaced by joystick-rollout states
  # --- Paper: Table 4 weights and thresholds (penalty weights are magnitudes) --
  horizontal_weight: float = 0.5
  low_weight: float = 1.5
  low_height: float = 0.12  # torso_link height (m)
  precision_weight: float = 0.5
  stillness_weight: float = 0.5
  arms_weight: float = 0.3
  body_impact_weight: float = 0.007
  body_impact_n: float = 327.0
  torso_impact_weight: float = 0.014
  torso_impact_n: float = 150.0
  wrist_impact_weight: float = 0.014
  wrist_impact_n: float = 100.0
  body_impact_initial: float = 0.0002
  torso_impact_initial: float = 0.0004
  wrist_impact_initial: float = 0.0004
  action_rate_weight: float = 0.1
  joint_limit_weight: float = 10.0
  # --- Choice: kernels, gates and schedule ---------------------------------
  stand_height: float = 0.8  # low-torso reward rises linearly from here (torso standing height)
  precision_height_scale: float = 0.04
  precision_horizontal_scale: float = 0.1  # on 1 - |torso x . world z|
  lying_height: float = 0.2  # lying pose gate for stillness and arms
  lying_horizontal: float = 0.8  # |torso x . world z| above this (37 deg band)
  still_speed_scale: float = 0.3  # pelvis linear speed (m/s)
  still_spin_scale: float = 1.0  # torso angular speed (rad/s)
  hand_distance: float = 0.3  # hand-to-torso distance allowed before decay (m)
  hand_scale: float = 0.1
  impact_ramp_iterations: int = 500
  # --- Choice: episodes -----------------------------------------------------
  episode_steps: int = 250  # 5 s, bootstrapped timeout
  joint_limit_terminate_rad: float = 1.0  # beyond the physical range, as steering
  # --- Choice: budget and evaluation ----------------------------------------
  target_transitions: int = 2000 * 4096 * 32
  eval_envs: int = 144  # 9 push conditions x 16 starts (paper: x 8)
  eval_steps: int = 250
  eval_push_mps: tuple[float, ...] = (0.6, 1.0)
  eval_lying_s: float = 1.0  # final window over which settled metrics are averaged
