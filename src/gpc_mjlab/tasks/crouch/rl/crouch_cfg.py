"""Crouch CoLA RLFT configuration.

Adapter, PPO and run settings are the shared CoLA RLFT settings (``RlftCfg``,
G1 gpc single-GPU recipe). The reward targets and episode settings are ours
(spec "Crouch CoLA on the Stage 2 prior"), recorded in
docs/crouch-implementation.md.
"""

from __future__ import annotations

from dataclasses import dataclass

from gpc_mjlab.tasks.steering.rl.cola_cfg import RlftCfg


@dataclass
class CrouchCfg(RlftCfg):
  # --- Reward: crouch targets from FK of a balanced flat-foot crouch (knee 1.8
  # rad, ankle -0.75 rad, CoM over mid-foot); standing is 0.75 m / 0.98 m.
  pelvis_target: float = 0.52  # pelvis free-joint height (m)
  torso_target: float = 0.71  # torso_link nominal CoM height (m)
  height_sigma: float = 0.15  # Gaussian kernel width (m)
  pelvis_weight: float = 1.0
  torso_weight: float = 1.0
  # --- Reward: joystick-task regularizers ----------------------------------
  action_rate_weight: float = -0.1
  joint_limit_weight: float = -10.0
  contact_weight: float = -0.1
  contact_threshold_n: float = 1.0
  # --- Reward: stay in place (owner request 2026-11-10): checkpoint 1500 of
  # the first run turned 25-48 deg while crouching from standing.
  yaw_rate_weight: float = -1.0  # per (rad/s)^2 of world yaw rate
  planar_speed_weight: float = -2.0  # per (m/s)^2 of pelvis world planar speed
  # --- Episodes: joystick task, with a fallen height below the crouch -------
  episode_steps: int = 1000  # 20 s, bootstrapped timeout
  fallen_height: float = 0.30  # pelvis height; the crouch target is 0.52 m
  fallen_uprightness: float = 0.6
  fallen_grace_steps: int = 150
  joint_limit_terminate_rad: float = 1.0  # beyond the physical range
  reset_joint_noise: float = 0.02
  # --- Evaluation: success at the end of the 8 s evaluation ------------------
  success_height_error: float = 0.05  # both heights within this of the target (m)
  # --- Budget ----------------------------------------------------------------
  target_transitions: int = 2000 * 4096 * 32
