"""Safe-Fall task observation, reward and reset starts.

Source: Robo-GPC Section 3.5, Section 4.4 and Appendix A.4 (Table 4). The
paper gives the reward terms, weights and thresholds, the KL weight, the
reset-state mixture and the contents of the adapter's task input. It does not
give the kernels, gates, frames or schedules; those are choices recorded in
docs/safe-fall-implementation.md and marked Choice in ``SafeFallCfg``.

Every function acts on the clean generalized state convention of
``tracking.mdp.kinematics`` (quaternions WXYZ, pelvis angular velocity in the
pelvis frame), so the training environment and the exported graph share one
implementation.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from gpc_mjlab.tasks.tracking.mdp import kinematics as K
from gpc_mjlab.tasks.tracking.mdp.commands import (
  RESET_POSE_RANGE,
  RESET_VELOCITY_RANGE,
  write_start_state,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.event_manager import EventTermCfg

  from gpc_mjlab.tasks.tracking.mdp.motion_library import MotionLibrary

# Bodies read by the task input and the reward, in this order.
BODIES = ("pelvis", "torso_link", "head_tilt_link", "left_wrist_hand_link", "right_wrist_hand_link")
PELVIS, TORSO, HEAD, HANDS = 0, 1, 2, slice(3, 5)
TORSO_CONTACT_BODIES = ("torso_link",)
WRIST_CONTACT_BODIES = (
  "left_wrist_roll_link",
  "left_wrist_hand_link",
  "right_wrist_roll_link",
  "right_wrist_hand_link",
)
TASK_FRAME_DIM = 6
TASK_FRAMES = 5
TASK_DIM = TASK_FRAME_DIM * TASK_FRAMES
# Joystick-rollout start labels.
LABELS = ("standing", "moving", "disturbed")


def task_frame(body: K.BodyStates, state: torch.Tensor) -> torch.Tensor:
  """One task-input frame (6): torso orientation as gravity in the torso
  frame (3) and torso angular velocity in the torso frame (3). Both follow
  from the pelvis IMU (orientation, gyro) and joint encoders through forward
  kinematics: no base position, height or linear velocity, so no state
  estimation (owner, 2026-11-22)."""
  q = body.quat[..., TORSO, :]
  zero = torch.zeros_like(state[..., 0])
  down = torch.stack((zero, zero, zero - 1), -1)  # no in-place writes: they export as ScatterND
  return torch.cat(
    (K.quat_rotate_inv(q, down), K.quat_rotate_inv(q, body.ang_vel[..., TORSO, :])), -1
  )


def estimated_features(body: K.BodyStates, state: torch.Tensor) -> torch.Tensor:
  """Critic-only features a robot needs state estimation for (6): torso,
  pelvis and head heights and pelvis linear velocity in the heading frame."""
  heading = K.yaw_matrix_from(K.quat_to_matrix(state[..., 3:7]))
  v = (heading.transpose(-1, -2) @ state[..., 7:10, None])[..., 0]
  heights = torch.stack([body.pos[..., k, 2] for k in (TORSO, PELVIS, HEAD)], -1)
  return torch.cat((heights, v), -1)


def torso_forward_z(body: K.BodyStates) -> torch.Tensor:
  """World-z component of the torso x (chest) axis: +1 face up, -1 face down."""
  w, x, y, z = body.quat[..., TORSO, :].unbind(-1)
  return 2 * (x * z - w * y)


def lying(body: K.BodyStates, cfg) -> torch.Tensor:
  """Choice: the lying pose is a low torso within the horizontal band."""
  return (body.pos[..., TORSO, 2] < cfg.lying_height) & (
    torso_forward_z(body).abs() > cfg.lying_horizontal
  )


def impact_weights(cfg, progress: float) -> tuple[float, float, float]:
  """Whole-body, torso and wrist impact weights, ramped linearly from the
  paper's initial to its final values over ``impact_ramp_iterations``."""
  a = min(max(progress, 0.0), 1.0)
  pairs = (
    (cfg.body_impact_initial, cfg.body_impact_weight),
    (cfg.torso_impact_initial, cfg.torso_impact_weight),
    (cfg.wrist_impact_initial, cfg.wrist_impact_weight),
  )
  return tuple(lo + a * (hi - lo) for lo, hi in pairs)


def safe_fall_reward(
  body: K.BodyStates,
  state: torch.Tensor,
  floor_force: torch.Tensor,
  torso_ids: torch.Tensor,
  wrist_ids: torch.Tensor,
  target_rate: torch.Tensor,
  joint_pos: torch.Tensor,
  soft_lo: torch.Tensor,
  soft_hi: torch.Tensor,
  impact: tuple[float, float, float],
  impact_mask: torch.Tensor,
  cfg,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  """Per-env Table 4 terms, summed without dt scaling.

  ``floor_force`` (N, B) is each body's largest net floor-contact force over
  the step's physics substeps (N). ``target_rate`` is the physical
  joint-target change (rad); ``impact_mask`` disables the impact terms on the
  first step after a reset, whose contact transient comes from the written
  start state rather than the policy.
  """
  height = body.pos[..., TORSO, 2]
  horizontal = torso_forward_z(body).abs()
  excess = (height - cfg.low_height).clamp_min(0)
  lie = lying(body, cfg).float()
  speed = state[..., 7:10].norm(dim=-1)
  spin = body.ang_vel[..., TORSO, :].norm(dim=-1)
  hands = (body.pos[..., HANDS, :] - body.pos[..., TORSO : TORSO + 1, :]).norm(dim=-1)
  arms = torch.exp(-((hands - cfg.hand_distance).clamp_min(0) / cfg.hand_scale).square())
  over = (joint_pos - soft_hi).clamp_min(0) + (soft_lo - joint_pos).clamp_min(0)
  body_w, torso_w, wrist_w = impact
  m = impact_mask.float()
  terms = {
    "horizontal": cfg.horizontal_weight * horizontal,
    "low_torso": cfg.low_weight * (1 - excess / (cfg.stand_height - cfg.low_height)).clamp_min(0),
    "pose_precision": cfg.precision_weight
    * torch.exp(
      -(excess / cfg.precision_height_scale).square()
      - ((1 - horizontal) / cfg.precision_horizontal_scale).square()
    ),
    "stillness": cfg.stillness_weight
    * lie
    * torch.exp(-(speed / cfg.still_speed_scale).square() - (spin / cfg.still_spin_scale).square()),
    "arms_down": cfg.arms_weight * lie * arms.mean(-1),
    "body_impact": -body_w * m * (floor_force - cfg.body_impact_n).clamp_min(0).sum(-1),
    "torso_impact": -torso_w
    * m
    * (floor_force[:, torso_ids] - cfg.torso_impact_n).clamp_min(0).sum(-1),
    "wrist_impact": -wrist_w
    * m
    * (floor_force[:, wrist_ids] - cfg.wrist_impact_n).clamp_min(0).sum(-1),
    "action_rate": -cfg.action_rate_weight * target_rate.norm(dim=-1),
    "joint_limit": -cfg.joint_limit_weight * over.sum(-1),
  }
  return sum(terms.values()), terms


def yaw_quat(yaw: torch.Tensor) -> torch.Tensor:
  half = 0.5 * yaw
  z = torch.zeros_like(half)
  return torch.stack((half.cos(), z, z, half.sin()), -1)


def rotate_start(state: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
  """Turn generalized states about world z by ``yaw`` and place the pelvis at
  the env origin in the plane. Body-frame angular velocity is unchanged."""
  out = state.clone()
  out[:, 0:2] = 0.0
  out[:, 3:7] = K.normalize(K.quat_mul(yaw_quat(yaw), state[:, 3:7]))
  c, s = yaw.cos(), yaw.sin()
  vx, vy = state[:, 7], state[:, 8]
  out[:, 7], out[:, 8] = c * vx - s * vy, s * vx + c * vy
  return out


def heading(state: torch.Tensor) -> torch.Tensor:
  """Pelvis heading angle (yaw of the projected chest axis)."""
  w, x, y, z = state[:, 3:7].unbind(-1)
  return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))


def push(state: torch.Tensor, forward: torch.Tensor, left: torch.Tensor) -> torch.Tensor:
  """Add a planar velocity impulse in the pelvis heading frame (m/s)."""
  out = state.clone()
  heading = K.yaw_matrix_from(K.quat_to_matrix(state[:, 3:7]))
  out[:, 7:9] += heading[:, 0:2, 0] * forward[:, None] + heading[:, 0:2, 1] * left[:, None]
  return out


class SafeFallStarts:
  """Reset-mode event term owning the Safe-Fall start states.

  With probability ``joystick_fraction`` an env starts from a uniformly
  drawn joystick-rollout state turned to a uniform heading; otherwise from a
  uniform one-second bin of the motion archive with the Stage 1 root pose,
  root velocity and +-0.1 rad joint perturbations (the archive supplies
  starts only, never a reference). ``assignment`` (N, 67), set by an
  evaluator, writes exact states instead. The library, bank and joint map
  are attached after environment construction; the startup reset before
  that leaves the default pose.
  """

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    self.env = env
    self.robot = env.scene["robot"]
    self.library: MotionLibrary | None = None
    self.bank: torch.Tensor | None = None
    self.action_to_tree: torch.Tensor | None = None
    self.joystick_fraction = 0.5
    self.gen = torch.Generator(device=env.device)
    self.source = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    self.assignment: torch.Tensor | None = None

  def attach(self, library, bank, action_to_tree, joystick_fraction: float, seed: int) -> None:
    self.library, self.bank, self.action_to_tree = library, bank, action_to_tree
    self.joystick_fraction = joystick_fraction
    self.gen.manual_seed(seed)

  def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
    if self.action_to_tree is None:
      return
    if env_ids is None:
      env_ids = torch.arange(env.num_envs, device=env.device)
    origins, a2t = env.scene.env_origins, self.action_to_tree
    if self.assignment is not None:
      self.source[env_ids] = 2
      write_start_state(
        self.robot, origins, env_ids, self.assignment[env_ids], {}, {}, (0.0, 0.0), a2t
      )
      return
    n, dev = len(env_ids), env.device
    u = torch.rand(n, 3, device=dev, generator=self.gen)
    joy = u[:, 0] < self.joystick_fraction
    self.source[env_ids] = joy.long()
    a, j = env_ids[~joy], env_ids[joy]
    if len(a):
      lib = self.library
      bins = (u[~joy, 1] * lib.num_bins).long().clamp(max=lib.num_bins - 1)
      clip, frame = lib.sample_start(bins)
      ref = lib.state(clip, frame)
      write_start_state(
        self.robot, origins, a, ref, RESET_POSE_RANGE, RESET_VELOCITY_RANGE, (-0.1, 0.1), a2t
      )
    if len(j):
      pick = (u[joy, 1] * len(self.bank)).long().clamp(max=len(self.bank) - 1)
      yaw = (2 * u[joy, 2] - 1) * math.pi
      write_start_state(
        self.robot, origins, j, rotate_start(self.bank[pick], yaw), {}, {}, (0.0, 0.0), a2t
      )
