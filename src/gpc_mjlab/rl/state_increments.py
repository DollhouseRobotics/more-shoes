"""Local-frame state increments for the learned dynamics (66 scalars).

For a generalized state ``s`` (kinematics.py convention) with heading frame
``H`` (yaw of the pelvis orientation), the increment to ``s'`` is

  [0:3]   H^T (p' - p)                 pelvis displacement in heading axes
  [3:6]   log(q^-1 q')                 rotation increment in the pelvis frame
  [6:9]   H^T (v' - v)                 linear-velocity change in heading axes
  [9:12]  w' - w                       body angular-velocity change
  [12:39] q' - q, [39:66] qd' - qd     joint changes

``compose`` inverts ``increment`` exactly, composing the rotation on the
tangent space so orientations never receive componentwise additions. The
dynamics therefore never sees global XY or yaw.
"""

from __future__ import annotations

import torch

from gpc_mjlab.tasks.tracking.mdp import kinematics as K

INCREMENT_DIM = 66


def _heading(state: torch.Tensor) -> torch.Tensor:
  return K.yaw_matrix_from(K.quat_to_matrix(state[..., 3:7]))


def _to_heading(H: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  return (v[..., None, :] @ H)[..., 0, :]


def _from_heading(H: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  return (H @ v[..., :, None])[..., 0]


def increment(state: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
  H = _heading(state)
  dq = K.quat_to_rotvec(K.quat_mul(K.quat_conj(state[..., 3:7]), nxt[..., 3:7]))
  return torch.cat(
    (
      _to_heading(H, nxt[..., 0:3] - state[..., 0:3]),
      dq,
      _to_heading(H, nxt[..., 7:10] - state[..., 7:10]),
      nxt[..., 10:67] - state[..., 10:67],
    ),
    -1,
  )


def compose(state: torch.Tensor, inc: torch.Tensor) -> torch.Tensor:
  H = _heading(state)
  quat = K.normalize(K.quat_mul(state[..., 3:7], K.quat_from_rotvec(inc[..., 3:6])))
  return torch.cat(
    (
      state[..., 0:3] + _from_heading(H, inc[..., 0:3]),
      quat,
      state[..., 7:10] + _from_heading(H, inc[..., 6:9]),
      state[..., 10:67] + inc[..., 9:66],
    ),
    -1,
  )
