"""Crouch task terms: torso height from the generalized state and the reward.

Pelvis height is the free-joint height. Torso height is the height of the
``torso_link`` nominal centre of mass, from forward kinematics of the clean
generalized state. That keeps it current after a step (MJLab's derived body
poses lag one substep) and independent of the per-episode CoM randomization.
"""

from __future__ import annotations

import mujoco
import torch

from gpc_mjlab.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from gpc_mjlab.tasks.tracking.mdp.kinematics import Kinematics, quat_rotate

TORSO_BODY = "torso_link"


class TorsoHeight(torch.nn.Module):
  def __init__(self):
    super().__init__()
    mj = mujoco.MjModel.from_xml_path(str(G1.mjcf_path()))
    self.kin = Kinematics(mj, G1.ACTION_JOINT_NAMES, (TORSO_BODY,))
    com = torch.tensor(mj.body_ipos[mj.body(TORSO_BODY).id], dtype=torch.float32)
    self.register_buffer("com", com)

  def forward(self, state: torch.Tensor) -> torch.Tensor:
    body = self.kin(state, velocities=False)
    pos, quat = body.pos[..., 0, :], body.quat[..., 0, :]
    return (pos + quat_rotate(quat, self.com.expand_as(pos)))[..., 2]


def crouch_reward(
  pelvis_z: torch.Tensor,
  torso_z: torch.Tensor,
  target_rate: torch.Tensor,
  joint_pos: torch.Tensor,
  soft_lo: torch.Tensor,
  soft_hi: torch.Tensor,
  contacts: torch.Tensor,
  yaw_rate: torch.Tensor,
  planar_velocity: torch.Tensor,
  cfg,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  """Per-env reward terms, summed without dt scaling or env averaging.

  Gaussian kernels pull the pelvis and torso heights to their crouch targets;
  the regularizers are the joystick task's (physical joint-target change,
  soft-limit violation, count of non-foot bodies in contact). The
  stay-in-place terms penalize the squared world yaw rate (rad/s) and pelvis
  world planar velocity (m/s).
  """
  over = (joint_pos - soft_hi).clamp_min(0) + (soft_lo - joint_pos).clamp_min(0)

  def kernel(z, target):
    return torch.exp(-0.5 * ((z - target) / cfg.height_sigma).square())

  terms = {
    "pelvis_height": cfg.pelvis_weight * kernel(pelvis_z, cfg.pelvis_target),
    "torso_height": cfg.torso_weight * kernel(torso_z, cfg.torso_target),
    "action_rate": cfg.action_rate_weight * target_rate.norm(dim=-1),
    "joint_limit": cfg.joint_limit_weight * over.sum(-1),
    "contact": cfg.contact_weight * contacts,
    "yaw_rate": cfg.yaw_rate_weight * yaw_rate.square(),
    "planar_speed": cfg.planar_speed_weight * planar_velocity.square().sum(-1),
  }
  return sum(terms.values()), terms
