"""Head model: a body-to-head regressor that drives the two neck joints.

The 25-DoF GPC holds ``head_pan_joint`` and ``head_tilt_joint`` at zero. The
head model predicts their position targets from what the robot itself senses
about its body, so it runs onboard next to the frozen body policy:

- one 56-scalar frame per policy step: the 25 body joint positions relative to
  the default pose, their velocities, pelvis IMU angular velocity and projected
  gravity (``body_frame``). Head joints are never an input, so the body policy
  does not need to observe the head and head motion does not feed back;
- a history of ``frames`` such frames spaced ``stride`` policy steps apart;
- optionally the 16 FSQ codes the prior (or the tracker encoder) chose this
  step, as ``codes / 3``.

The network outputs raw pan/tilt angles (L2 on joint angles). ``postprocess``
is the deployment filter: two cascaded one-pole 4 Hz low-passes (a critically
damped second-order low-pass), a 3 rad/s rate limit and the MJCF joint limits.
The plan's single one-pole stage left the filtered tilt jerk 1.4-2.1 times the
reference head's on held-out clips; the second stage brings it to 0.2-0.7
times for about 0.02 pan R². Its state is (first stage, target), (..., 4).
``HeadGraph`` is the exported single-step model: it keeps the frame buffer and
applies the filter, so the controller only passes the robot state, the codes
and the previous filter state.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from gpc_mjlab.rl.networks import FSQ_DIM, FSQ_HALF_LEVELS, Normalizer, mlp
from gpc_mjlab.tasks.tracking.mdp import kinematics as K

BODY_JOINTS = 25  # canonical action order: every joint before head_pan, head_tilt
HEAD = slice(25, 27)
FRAME_DIM = 2 * BODY_JOINTS + 6
# Additive uniform sensor-noise half widths of the policy frame (SM Table A.1),
# restricted to the body: joint positions, velocities, gyro, gravity.
NOISE_HALF_WIDTH = ((0, 25, 0.01), (25, 50, 0.5), (50, 53, 0.2), (53, 56, 0.05))
HEAD_LIMITS = ((-2.61799, 2.61799), (-0.785398, 0.785398))  # MJCF joint ranges
LOWPASS_HZ = 4.0
RATE_LIMIT = 3.0  # rad/s
POLICY_HZ = 50


def body_frame(state: torch.Tensor, default_q: torch.Tensor) -> torch.Tensor:
  """Onboard body frame (..., 56) from the 67-scalar generalized state."""
  down = torch.tensor([0.0, 0.0, -1.0], device=state.device).expand_as(state[..., :3])
  return torch.cat(
    (
      state[..., 13 : 13 + BODY_JOINTS] - default_q[:BODY_JOINTS],
      state[..., 40 : 40 + BODY_JOINTS],
      state[..., 10:13],
      K.quat_rotate_inv(state[..., 3:7], down),
    ),
    -1,
  )


def noise_scale(device) -> torch.Tensor:
  s = torch.zeros(FRAME_DIM, device=device)
  for lo, hi, w in NOISE_HALF_WIDTH:
    s[lo:hi] = w
  return s


class HeadModel(nn.Module):
  """Body history (B, frames, 56) [+ integer codes (B, 16)] -> raw (B, 2) angles."""

  def __init__(self, frames: int, codes: bool, arch: str = "mlp", width: int = 256):
    super().__init__()
    self.frames, self.codes, self.arch = frames, codes, arch
    self.frame_norm = Normalizer(FRAME_DIM)
    self.target_norm = Normalizer(2)
    extra = FSQ_DIM if codes else 0
    if arch == "mlp":
      self.net = mlp(frames * FRAME_DIM + extra, (width, width), 2, nn.ELU)
    elif arch == "conv":
      c = width // 2
      self.conv = nn.Sequential(
        nn.Conv1d(FRAME_DIM, c, 5, padding=2),
        nn.ELU(),
        nn.Conv1d(c, c, 5, stride=2, padding=2),
        nn.ELU(),
        nn.Conv1d(c, c, 3, stride=2, padding=1),
        nn.ELU(),
      )
      t = math.ceil(math.ceil(frames / 2) / 2)
      self.net = mlp(c * t + extra, (width,), 2, nn.ELU)
    else:
      raise ValueError(f"unknown head architecture {arch}")

  def forward(self, history: torch.Tensor, codes: torch.Tensor | None = None) -> torch.Tensor:
    x = self.frame_norm(history)
    x = self.conv(x.transpose(1, 2)).flatten(1) if self.arch == "conv" else x.flatten(1)
    if self.codes:
      x = torch.cat((x, codes.float() / FSQ_HALF_LEVELS), -1)
    out = self.net(x)
    return out * self.target_norm.std + self.target_norm.mean


def postprocess(raw: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
  """One filter step: (..., 2) raw and (..., 4) state -> new (..., 4) state, whose
  last two values are the target (low-pass, low-pass, rate limit, joint limits)."""
  alpha = 1.0 - math.exp(-2.0 * math.pi * LOWPASS_HZ / POLICY_HZ)
  first = state[..., :2] + alpha * (raw - state[..., :2])
  step = (alpha * (first - state[..., 2:])).clamp(-RATE_LIMIT / POLICY_HZ, RATE_LIMIT / POLICY_HZ)
  lo = torch.tensor([lim[0] for lim in HEAD_LIMITS], device=raw.device)
  hi = torch.tensor([lim[1] for lim in HEAD_LIMITS], device=raw.device)
  return torch.cat((first, torch.minimum(torch.maximum(state[..., 2:] + step, lo), hi)), -1)


def filter_sequence(raw: torch.Tensor) -> torch.Tensor:
  """Targets of ``postprocess`` over (..., T, 2) sequences, starting at rest on raw[0]."""
  out = torch.empty_like(raw)
  state = torch.cat((raw[..., 0, :], raw[..., 0, :]), -1)
  for t in range(raw.shape[-2]):
    state = postprocess(raw[..., t, :], state)
    out[..., t, :] = state[..., 2:]
  return out


class HeadGraph(nn.Module):
  """Exported single step. ``buffer`` holds the last (frames-1)*stride+1 body frames.

  Inputs: robot_state (1, 67) in the generalized-state layout, of which only
  the pelvis quaternion [3:7], gyro [10:13] and body joints [13:38], [40:65]
  are read (all onboard sensors); past (1, (span-1)*56); [codes (1, 16)
  integers]; filter_state (1, 4); reset (1, 1). On reset the buffer is filled
  with the current frame (the controller resets the filter state to the
  measured head, twice). Outputs: position_targets (filtered), raw, buffer,
  filter_state_out.
  """

  def __init__(self, model: HeadModel, stride: int, default_q: torch.Tensor):
    super().__init__()
    self.model = model.cpu().eval()
    self.stride = stride
    self.span = (model.frames - 1) * stride + 1
    self.register_buffer("taps", torch.arange(0, self.span, stride))
    self.register_buffer("default_q", default_q.cpu().float())

  def forward(self, robot_state, past, *rest):
    codes, state, reset = rest if self.model.codes else (None, *rest)
    frame = body_frame(robot_state, self.default_q)
    keep = 1.0 - reset
    past = keep * past + reset * frame.repeat(1, self.span - 1)
    buffer = torch.cat((past, frame), -1)
    history = buffer.reshape(-1, self.span, FRAME_DIM)[:, self.taps]
    raw = self.model(history, codes)
    state = postprocess(raw, state)
    return state[:, 2:], raw, buffer, state
