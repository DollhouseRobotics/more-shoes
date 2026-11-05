"""SuperMimic Table A.2 tracking reward with BeyondMimic body-pose alignment,
plus the Extreme-RGMT foot-slip penalty (weight -0.1, MJLab feet_slip form).

Per-step weighted sum without a control-dt multiplier; maximum unpenalized
value 5. Used identically for simulator transitions, replay and imagination.
Body index 0 is the pelvis and index 1 the torso anchor (TRACKED_BODIES).
"""

from __future__ import annotations

import torch

from gpc_mjlab.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from gpc_mjlab.tasks.tracking.mdp import kinematics as K
from gpc_mjlab.tasks.tracking.mdp.observations import local_state

ANCHOR = 1
FEET = tuple(G1.TRACKED_BODIES.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link"))
# A flat foot on the ground puts the ankle_roll_link origin at 0.040 m; 1 cm
# above that counts as contact. Kinematic contact, because imagined states
# have no contact sensor.
FOOT_CONTACT_Z = 0.05
MAX_REWARD = 5.0
TERMS = (
  "body_pos",
  "body_ori",
  "body_lin_vel",
  "body_ang_vel",
  "anchor_pos",
  "anchor_ori",
  "action_rate",
  "joint_limit",
  "foot_slip",
)


def align_reference(robot: K.BodyStates, ref: K.BodyStates) -> tuple[torch.Tensor, torch.Tensor]:
  """BeyondMimic body-pose alignment: robot torso XY, reference torso Z,
  yaw-only rotation of (robot anchor x inverse reference anchor)."""
  ra_p, ra_q = robot.pos[..., ANCHOR, :], robot.quat[..., ANCHOR, :]
  fa_p, fa_q = ref.pos[..., ANCHOR, :], ref.quat[..., ANCHOR, :]
  delta_p = torch.cat((ra_p[..., :2], fa_p[..., 2:3]), -1)
  R = K.yaw_matrix_from(K.quat_to_matrix(K.quat_mul(ra_q, K.quat_conj(fa_q))))
  # Yaw rotation as a quaternion about z: (1 + cos, sin) is parallel to the
  # half-angle (cos, sin) pair.
  c, s = R[..., 0, 0], R[..., 1, 0]
  zero = torch.zeros_like(c)
  dq = K.normalize(torch.stack((1 + c + 1e-9, zero, zero, s), -1))
  pos = delta_p[..., None, :] + (ref.pos - fa_p[..., None, :]) @ R.transpose(-1, -2)
  quat = K.quat_mul(dq[..., None, :].expand_as(ref.quat), ref.quat)
  return pos, quat


def tracking_reward(
  robot: K.BodyStates,
  ref: K.BodyStates,
  action: torch.Tensor,
  prev_action: torch.Tensor,
  joint_pos: torch.Tensor,
  soft_lower: torch.Tensor,
  soft_upper: torch.Tensor,
) -> dict[str, torch.Tensor]:
  """Returns weighted per-term rewards and their errors; ``total`` sums them."""
  pos, quat = align_reference(robot, ref)
  e_pos = ((pos - robot.pos) ** 2).sum(-1).mean(-1)
  e_ori = K.quat_angle_sq(robot.quat, quat).mean(-1)
  e_lin = ((ref.lin_vel - robot.lin_vel) ** 2).sum(-1).mean(-1)
  e_ang = ((ref.ang_vel - robot.ang_vel) ** 2).sum(-1).mean(-1)
  e_apos = ((ref.pos[..., ANCHOR, :] - robot.pos[..., ANCHOR, :]) ** 2).sum(-1)
  e_aori = K.quat_angle_sq(robot.quat[..., ANCHOR, :], ref.quat[..., ANCHOR, :])
  rate = ((action - prev_action) ** 2).sum(-1)
  limit = (torch.relu(joint_pos - soft_upper) + torch.relu(soft_lower - joint_pos)).sum(-1)
  # MJLab feet_slip: squared horizontal foot speed while in contact.
  contact = (robot.pos[..., FEET, 2] < FOOT_CONTACT_Z).float()
  slip_sq = (robot.lin_vel[..., FEET, :2] ** 2).sum(-1)
  out = {
    "body_pos": 1.0 * torch.exp(-e_pos / 0.3**2),
    "body_ori": 1.0 * torch.exp(-e_ori / 0.4**2),
    "body_lin_vel": 1.0 * torch.exp(-e_lin / 1.0**2),
    "body_ang_vel": 1.0 * torch.exp(-e_ang / 3.14**2),
    "anchor_pos": 0.5 * torch.exp(-e_apos / 0.3**2),
    "anchor_ori": 0.5 * torch.exp(-e_aori / 0.4**2),
    "action_rate": -0.1 * rate,
    "joint_limit": -2.0 * limit,
    "foot_slip": -0.1 * (slip_sq * contact).sum(-1),
  }
  out["total"] = sum(out[k] for k in TERMS)
  out["err_body_pos_m"] = torch.sqrt(((pos - robot.pos) ** 2).sum(-1)).mean(-1)
  out["err_body_ori_rad"] = torch.sqrt(K.quat_angle_sq(robot.quat, quat)).mean(-1)
  out["err_body_lin_vel"] = torch.sqrt(((ref.lin_vel - robot.lin_vel) ** 2).sum(-1)).mean(-1)
  out["err_anchor_pos_m"] = torch.sqrt(e_apos)
  out["err_anchor_ori_rad"] = torch.sqrt(e_aori)
  out["foot_contact_fraction"] = contact.mean(-1)
  slip = slip_sq.detach().sqrt() * contact
  out["foot_slip_speed"] = slip.sum(-1) / contact.sum(-1).clamp_min(1)
  return out


FAILURE_FEATURE_DIM = 2 + 64


def failure_features(robot_state: torch.Tensor, ref_state: torch.Tensor) -> torch.Tensor:
  """Inputs of the learned failure head: signed pelvis height and gravity-z
  differences to the original reference, plus the local physical state."""
  down = torch.tensor([0.0, 0.0, -1.0], device=robot_state.device).expand_as(robot_state[..., :3])
  gz_robot = K.quat_rotate_inv(robot_state[..., 3:7], down)[..., 2:3]
  gz_ref = K.quat_rotate_inv(ref_state[..., 3:7], down)[..., 2:3]
  dz = robot_state[..., 2:3] - ref_state[..., 2:3]
  return torch.cat((dz, gz_robot - gz_ref, local_state(robot_state)), -1)


def physical_failure(
  robot_state: torch.Tensor, ref_state: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """SuperMimic hard failure on the pelvis against the original reference.

  Returns (failed, |dz| metres, |dgz| dimensionless).
  """
  down = torch.tensor([0.0, 0.0, -1.0], device=robot_state.device).expand_as(robot_state[..., :3])
  gz_robot = K.quat_rotate_inv(robot_state[..., 3:7], down)[..., 2]
  gz_ref = K.quat_rotate_inv(ref_state[..., 3:7], down)[..., 2]
  dz = (robot_state[..., 2] - ref_state[..., 2]).abs()
  dg = (gz_robot - gz_ref).abs()
  return (dz > 0.25) | (dg > 0.8), dz, dg
