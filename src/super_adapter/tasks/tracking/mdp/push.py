"""Push-recovery episodes for the Stage 1 tracker (our adaptation, spec "Push recovery").

A share of training episodes start from a standing reference frame that the
reference then holds, and receive one horizontal push on ``torso_link``. From
the push start until 1.5 s after it ends, the held reference follows the
robot's position and heading, so tracking re-anchors where the robot recovers
instead of pulling it back. A foot-slide cost on feet near the floor, in push
and normal tracking episodes, discourages stuttering and shuffling. The
tracking reward, contact bonus and termination are otherwise the baseline's.

Everything the reward needs is carried in a per-env event state ``pstate``
(``P_DIM`` floats, layout ``IDX``) that real collection stores in replay.
``advance`` is a pure function of that state and the post-step generalized
state, so real collection and imagination share one implementation, and the
world model receives the scheduled push force as an extra input
(``force_input``). The actor never sees any of it: the critic does
(``critic_features``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from super_adapter.asset_zoo.robots.dollhouse_g1 import shoes as SH
from super_adapter.tasks.tracking.mdp import kinematics as K

DT = 0.02  # policy step
FEET = (5, 8)  # left/right ankle_roll_link in TRACKED_BODIES
# Bare sole in the ankle-roll frame: middle of the foot capsules, heel/centre/toe
# probes 9 cm apart.
SOLE_CENTER = (0.5 * (SH.BARE_X_FRONT + SH.BARE_X_REAR), 0.0, SH.BARE_SOLE_Z)
SOLE_PROBES = (-0.09, 0.0, 0.09)
CONTACT_M = 0.01  # lowest probe below this is a stance foot (touchdown counts)
SLIDE_FULL_M, SLIDE_ZERO_M = 0.01, 0.03  # slide gate fades from 1 to 0 between these
FORCE_SCALE = 100.0  # N per world-model input unit

_NAMES = (
  "push",  # 1 for a push episode (held standing reference)
  "fx",  # push force, world N
  "fy",
  "t0",  # push acts on transitions from episode step t0 ...
  "t1",  # ... up to, not including, t1
  "k",  # steps completed in the episode at this (pre-step) state
  "ax",  # held-reference anchor: translation x, y and yaw
  "ay",
  "ayaw",
  "contact_l",  # stance flags at this state
  "contact_r",
  "touchdowns",  # touchdowns inside the window (metric)
)
IDX = {n: i for i, n in enumerate(_NAMES)}
P_DIM = len(_NAMES)
CRITIC_DIM = 6


@dataclass(frozen=True)
class PushWeights:
  """Foot-slide weights before ``reward_scale`` (tracking is at most 5 per step)
  and the window length after the push, in policy steps."""

  window_steps: int = 75
  slide_push: float = 1.2
  slide_track: float = 0.5


@dataclass
class PushSetup:
  """Push-episode configuration for one training environment. ``share`` and
  ``force_max`` are the curriculum values the trainer updates."""

  weights: PushWeights
  standing: torch.Tensor  # (S, 2) clip and frame of standing starts
  force_min: float = 50.0
  force_max: float = 100.0
  share: float = 0.0
  start_steps: tuple[int, int] = (15, 50)  # push onset 0.3-1.0 s into the episode
  duration_steps: tuple[int, int] = (5, 15)  # 0.1-0.3 s
  settle_steps: int = 50  # episode continues 1 s after the window

  def new_state(self, is_push: torch.Tensor, stance: torch.Tensor) -> torch.Tensor:
    """Fresh event states (n, P_DIM) with sampled push schedules for ``is_push``."""
    n, dev = len(is_push), is_push.device
    mag = self.force_min + torch.rand(n, device=dev) * max(self.force_max - self.force_min, 0.0)
    ang = torch.rand(n, device=dev) * (2 * math.pi)
    t0 = torch.randint(self.start_steps[0], self.start_steps[1] + 1, (n,), device=dev)
    dur = torch.randint(self.duration_steps[0], self.duration_steps[1] + 1, (n,), device=dev)
    force = is_push.float()[:, None] * mag[:, None] * torch.stack((ang.cos(), ang.sin()), -1)
    return scheduled_state(force, t0, t0 + dur, stance, is_push)

  def episode_steps(self, p: torch.Tensor, default: int) -> torch.Tensor:
    limit = col(p, "t1") + self.weights.window_steps + self.settle_steps
    return torch.where(col(p, "push") > 0.5, limit, torch.full_like(limit, default)).long()

  def standing_starts(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    pick = torch.randint(0, len(self.standing), (n,), device=self.standing.device)
    return self.standing[pick, 0], self.standing[pick, 1]


def scheduled_state(
  force_xy: torch.Tensor,
  t0: torch.Tensor,
  t1: torch.Tensor,
  stance: torch.Tensor,
  is_push: torch.Tensor | None = None,
) -> torch.Tensor:
  """Event states (n, P_DIM) at episode start: world force ``force_xy`` (n, 2)
  acting on transitions from step ``t0`` up to ``t1``, feet ``stance`` (n, 2).
  ``is_push`` defaults to all push episodes."""
  n = len(force_xy)
  if is_push is None:
    is_push = torch.ones(n, dtype=torch.bool, device=force_xy.device)
  p = torch.zeros(n, P_DIM, device=force_xy.device)
  return _set(
    p,
    push=is_push.float(),
    fx=force_xy[:, 0],
    fy=force_xy[:, 1],
    t0=t0.float(),
    t1=t1.float(),
    contact_l=stance[:, 0].float(),
    contact_r=stance[:, 1].float(),
  )


def standing_frames(lib, ref_contact: torch.Tensor, speed: float = 0.3, planted: int = 10):
  """(S, 2) clip/frame pairs with both reference feet planted for ``planted``
  frames and pelvis planar speed below ``speed`` m/s: push-episode starts."""
  frames = torch.arange(len(ref_contact), device=ref_contact.device)
  clip = torch.repeat_interleave(torch.arange(lib.num_clips, device=frames.device), lib.lengths)
  local = frames - lib.offsets[clip]
  both = (ref_contact > 0.5).all(-1).float()
  # planted throughout the trailing window, within one clip
  run = torch.cumsum(both, 0)
  lag = (frames - planted).clamp_min(0)
  steady = (run - run[lag] + both[lag]) >= planted + 1
  slow = lib.qvel[:, :2].norm(dim=-1) < speed
  ok = steady & slow & (local >= planted) & (local < lib.lengths[clip] - 3)
  return torch.stack((clip[ok], local[ok]), -1)


def col(p: torch.Tensor, name: str) -> torch.Tensor:
  return p[..., IDX[name]]


def _set(p: torch.Tensor, **values: torch.Tensor) -> torch.Tensor:
  cols = list(p.unbind(-1))
  for name, v in values.items():
    cols[IDX[name]] = v.to(p.dtype)
  return torch.stack(cols, -1)


# --- geometry -------------------------------------------------------------------
_PROBES: dict[str, torch.Tensor] = {}


def feet(x: torch.Tensor) -> torch.Tensor:
  """Left and right ankle-roll rows (..., 2, D) of per-body tensors (..., B, D).
  Slicing, not tuple indexing: no host index copy inside CUDA graph capture."""
  return torch.stack((x[..., FEET[0], :], x[..., FEET[1], :]), -2)


def foot_lowest(bodies: K.BodyStates, lift: torch.Tensor | None = None) -> torch.Tensor:
  """Lowest of the heel, centre and toe sole probes per foot (..., 2), metres.
  The probes sit on the bare sole; with shoes, ``lift`` (the per-env ankle raise
  of the shoe standing flat, (...,) or (..., 1)) is subtracted so a planted shoe
  reads about zero."""
  dev = str(bodies.pos.device)
  if dev not in _PROBES:  # built once per device: no copies inside CUDA graphs
    c = torch.tensor(SOLE_CENTER)
    _PROBES[dev] = (c + torch.tensor([[x, 0.0, 0.0] for x in SOLE_PROBES])).to(bodies.pos.device)
  pos, R = feet(bodies.pos), K.quat_to_matrix(feet(bodies.quat))  # (..., 2, 3), (..., 2, 3, 3)
  points = pos[..., None, :] + (R[..., None, :, :] @ _PROBES[dev][..., None])[..., 0]
  low = points[..., 2].min(-1).values
  if lift is not None:
    low = low - lift.reshape(*low.shape[:-1], 1)
  return low


def _heading(quat: torch.Tensor) -> torch.Tensor:
  """2x2 heading rotation (body x axis projected on the floor)."""
  return K.yaw_matrix_from(K.quat_to_matrix(quat))[..., :2, :2]


def _yaw(quat: torch.Tensor) -> torch.Tensor:
  R = K.quat_to_matrix(quat)
  return torch.atan2(R[..., 1, 0], R[..., 0, 0])


# --- schedule ---------------------------------------------------------------------
def in_window(p: torch.Tensor, k: torch.Tensor, window_steps: int) -> torch.Tensor:
  """Re-anchoring window at episode step ``k``: push start to ``window_steps``
  after the push ends, push episodes only."""
  return (col(p, "push") > 0.5) & (k > col(p, "t0")) & (k - col(p, "t1") <= window_steps)


def force_world(p: torch.Tensor) -> torch.Tensor:
  """Push force (..., 3) acting on the transition from this state."""
  k = col(p, "k")
  on = ((col(p, "push") > 0.5) & (k >= col(p, "t0")) & (k < col(p, "t1"))).to(p.dtype)
  zero = torch.zeros_like(on)
  return torch.stack((col(p, "fx") * on, col(p, "fy") * on, zero), -1)


def force_input(p: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
  """World-model input: the acting push force in the pelvis frame, per 100 N."""
  return K.quat_rotate_inv(state[..., 3:7], force_world(p)) / FORCE_SCALE


def held_reference(ref: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
  """Reference states (B, 67) or (B, F, 67) for push episodes: the held frame
  with zero velocities, moved by the anchor (yaw about the origin, then a
  translation). Other episodes are unchanged."""
  if ref.dim() == p.dim() + 1:
    p = p[..., None, :].expand(*ref.shape[:-1], -1)
  push = (col(p, "push") > 0.5)[..., None]
  yaw = col(p, "ayaw")
  c, s = torch.cos(yaw), torch.sin(yaw)
  x, y = ref[..., 0], ref[..., 1]
  pos = torch.stack((c * x - s * y + col(p, "ax"), s * x + c * y + col(p, "ay"), ref[..., 2]), -1)
  half = 0.5 * yaw
  zero = torch.zeros_like(half)
  dq = torch.stack((torch.cos(half), zero, zero, torch.sin(half)), -1)
  quat = K.quat_mul(dq, ref[..., 3:7])
  moved = torch.cat(
    (
      pos,
      quat,
      torch.zeros_like(ref[..., 7:13]),
      ref[..., 13:40],
      torch.zeros_like(ref[..., 40:67]),
    ),
    -1,
  )
  return torch.where(push, moved, ref)


# --- events and rewards -----------------------------------------------------------
def advance(
  p: torch.Tensor,
  s_next: torch.Tensor,
  bodies: K.BodyStates,
  ref_raw: torch.Tensor,
  w: PushWeights,
  lift: torch.Tensor | None = None,
):
  """One step of the event state from pre-step ``p`` to post-step ``s_next``.

  ``bodies`` are the tracked bodies of ``s_next`` (with velocities) and
  ``ref_raw`` the unmoved reference at the next frame; ``lift`` is the shoe
  ankle raise (``foot_lowest``). Returns (next event
  state, unscaled ``foot_slide`` term with ``total`` and metrics).
  Differentiable through ``s_next``.
  """
  push = col(p, "push") > 0.5
  k = col(p, "k") + 1
  window = in_window(p, k, w.window_steps)

  # Follow the robot's position and heading with the held reference while the
  # window lasts; afterwards the anchor stays where the robot recovered.
  sd, rd = s_next.detach(), ref_raw.detach()
  yaw = _yaw(sd[:, 3:7]) - _yaw(rd[:, 3:7])
  c, s = torch.cos(yaw), torch.sin(yaw)
  ax = sd[:, 0] - (c * rd[:, 0] - s * rd[:, 1])
  ay = sd[:, 1] - (s * rd[:, 0] + c * rd[:, 1])
  p = _set(
    p,
    ax=torch.where(window, ax, col(p, "ax")),
    ay=torch.where(window, ay, col(p, "ay")),
    ayaw=torch.where(window, yaw, col(p, "ayaw")),
  )

  # Foot slide: horizontal speed of feet within 1-3 cm of the floor.
  low = foot_lowest(bodies, lift)
  gate = ((SLIDE_ZERO_M - low) / (SLIDE_ZERO_M - SLIDE_FULL_M)).clamp(0.0, 1.0)
  slide = (gate * feet(bodies.lin_vel)[..., :2].square().sum(-1)).sum(-1)
  slide_w = torch.where(push, w.slide_push, w.slide_track)
  foot_slide = -slide_w * slide

  stance = (low < CONTACT_M).detach()
  was = torch.stack((col(p, "contact_l"), col(p, "contact_r")), -1) > 0.5
  touchdowns = (window[:, None] & stance & ~was).float().sum(-1)
  terms = {
    "foot_slide": foot_slide,
    "total": foot_slide,
    "slide_speed2": slide.detach(),
    "window": window.float(),
  }
  p = _set(
    p,
    k=k,
    contact_l=stance[:, 0].float(),
    contact_r=stance[:, 1].float(),
    touchdowns=col(p, "touchdowns") + touchdowns,
  )
  return p.detach(), terms


def critic_features(p: torch.Tensor, state: torch.Tensor, window_steps: int) -> torch.Tensor:
  """Privileged push features (``CRITIC_DIM``), hand-scaled to about unit range:
  push episode, force acting, re-anchoring window, phase since the push start
  and the push force in the heading frame. All zero for normal episodes."""
  push = (col(p, "push") > 0.5).float()
  k = col(p, "k")
  active = (force_world(p)[..., :2].abs().sum(-1) > 0).float()
  phase = push * ((k - col(p, "t0")) / window_steps).clamp(-1.0, 2.0)
  force = torch.stack((col(p, "fx"), col(p, "fy")), -1)
  local = (force[..., None, :] @ _heading(state[..., 3:7]))[..., 0, :] / FORCE_SCALE
  window = in_window(p, k, window_steps).float()
  return torch.cat(
    (push[..., None], active[..., None], window[..., None], phase[..., None], local), -1
  )
