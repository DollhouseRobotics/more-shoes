"""Get-down task: AMP transition features, pelvis-height reward and the
reference transitions.

Every function acts on the clean generalized state convention of
``tracking.mdp.kinematics`` (quaternions WXYZ, pelvis angular velocity in the
pelvis frame), so simulator states and prepared reference frames share one
implementation.
"""

from __future__ import annotations

import mujoco
import torch

from gpc_mjlab.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from gpc_mjlab.tasks.tracking.mdp import kinematics as K
from gpc_mjlab.tasks.tracking.mdp.motion_library import POLICY_HZ, MotionLibrary

# Key bodies of the AMP frame, in this order (the torso first: on_back reads it).
AMP_BODIES = (
  "torso_link",
  "head_tilt_link",
  "left_wrist_hand_link",
  "right_wrist_hand_link",
  "left_ankle_roll_link",
  "right_ankle_roll_link",
)
AMP_FRAME_DIM = 1 + 6 + 3 + 3 + 2 * K.NJ + 3 * len(AMP_BODIES)  # 85
AMP_DIM = 2 * AMP_FRAME_DIM


def build_amp_kinematics(device: str) -> K.Kinematics:
  mj = mujoco.MjModel.from_xml_path(str(G1.mjcf_path()))
  return K.Kinematics(mj, G1.ACTION_JOINT_NAMES, AMP_BODIES).to(device)


def heading_frame(q: torch.Tensor) -> torch.Tensor:
  """Yaw-only frame from the pelvis lateral (y) axis. The usual forward-axis
  heading degenerates when lying on the back, where the forward axis points
  up; the lateral axis stays horizontal standing and lying on the back."""
  R = K.quat_to_matrix(q)
  ly, lx = R[..., 1, 1], R[..., 0, 1]
  n = torch.sqrt(lx * lx + ly * ly + 1e-12)
  s, c = -lx / n, ly / n  # heading angle of the forward axis = lateral axis - 90 deg
  z, o = torch.zeros_like(c), torch.ones_like(c)
  return torch.stack((c, -s, z, s, c, z, z, z, o), -1).reshape(*c.shape, 3, 3)


def amp_frame(body: K.BodyStates, state: torch.Tensor) -> torch.Tensor:
  """One AMP frame (85): pelvis height (1); pelvis orientation in the heading
  frame as its forward and up axes (6); pelvis linear velocity in the heading
  frame (3); pelvis angular velocity in the pelvis frame (3); joint positions
  and velocities (54); key-body positions relative to the pelvis in the
  heading frame (18)."""
  q = state[..., 3:7]
  Ht = heading_frame(q).transpose(-1, -2)
  R = Ht @ K.quat_to_matrix(q)
  v = (Ht @ state[..., 7:10, None])[..., 0]
  rel = body.pos - state[..., None, 0:3]
  rel = (Ht[..., None, :, :] @ rel[..., None])[..., 0]
  return torch.cat(
    (
      state[..., 2:3],
      R[..., :, 0],
      R[..., :, 2],
      v,
      state[..., 10:13],
      state[..., 13:67],
      rel.flatten(-2),
    ),
    -1,
  )


def chest_up(body: K.BodyStates) -> torch.Tensor:
  """World-z component of the torso x (chest) axis: +1 lying on the back."""
  w, x, y, z = body.quat[..., 0, :].unbind(-1)
  return 2 * (x * z - w * y)


def torso_on_back(body: K.BodyStates, cfg) -> torch.Tensor:
  """Lying on the back: the safe-fall lying gate with the chest facing up."""
  return (body.pos[..., 0, 2] < cfg.lying_height) & (chest_up(body) > cfg.lying_horizontal)


def pelvis_height_reward(height: torch.Tensor, up: torch.Tensor, cfg) -> torch.Tensor:
  """Linear from 0 at the standing pelvis height to the full weight at the
  reference's lying pelvis height and below, scaled by how far the chest
  faces up (``up`` from ``chest_up``, clamped to [0, 1]), so a squat or a
  face-down pose earns little of it."""
  span = cfg.pelvis_stand - cfg.pelvis_low
  low = (1 - (height - cfg.pelvis_low).clamp_min(0) / span).clamp(0, 1)
  return cfg.pelvis_weight * low * up.clamp(0, 1)


@torch.no_grad()
def reference_transitions(
  library: MotionLibrary, tail_s: float, kin: K.Kinematics, cfg
) -> tuple[torch.Tensor, list[float]]:
  """Consecutive-frame AMP transitions (M, 170) of every library clip and
  each clip's end time. A clip runs from its first frame to ``tail_s``
  before the end of its first stretch lying on the back (``torso_on_back``),
  which drops the start of standing up again."""
  out, ends = [], []
  for c in range(library.num_clips):
    frames = torch.arange(int(library.lengths[c]), device=library.device)
    s = library.state(torch.full_like(frames, c), frames)
    body = kin(s, velocities=False)
    lying = torso_on_back(body, cfg).tolist()
    if True not in lying:
      raise ValueError(f"reference clip {library.clips[c]['name']} never lies on its back")
    first = lying.index(True)
    stop = lying.index(False, first) if False in lying[first:] else len(lying)
    last = stop - 1 - round(tail_s * POLICY_HZ)
    if last <= first:
      raise ValueError(f"reference clip {library.clips[c]['name']} lies down too briefly")
    f = amp_frame(body, s)[: last + 1]
    out.append(torch.cat((f[:-1], f[1:]), -1))
    ends.append(last / POLICY_HZ)
  return torch.cat(out), ends
