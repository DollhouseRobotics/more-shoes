"""Stage 1 networks: SuperMimic-native tracker, learned dynamics and critic.

Widths and the continuous 32-D tanh-bounded latent follow SuperMimic Table A.4
(docs/stage1-spec.md "Policy representation"). Activations,
normalization and initialization are not published; the choices here are
recorded in docs/stage1-implementation.md and are unchanged from the FSQ
tracker of gpc-mjlab, so the two differ only in the latent.
"""

from __future__ import annotations

import torch
from torch import nn

LATENT_DIM = 32  # SM Table A.4: "The latent z is 32-dimensional and bounded by tanh."


def tracker_weights(checkpoint: dict) -> dict:
  """Inference uses the EMA policy; older checkpoints have only live weights."""
  return checkpoint["ema"] if checkpoint.get("ema") is not None else checkpoint["tracker"]


def mlp(
  inp: int, hidden: tuple[int, ...], out: int, act: type[nn.Module], layer_norm: bool = False
) -> nn.Sequential:
  layers: list[nn.Module] = []
  for h in hidden:
    layers.append(nn.Linear(inp, h))
    if layer_norm:
      layers.append(nn.LayerNorm(h))
    layers.append(act())
    inp = h
  layers.append(nn.Linear(inp, out))
  return nn.Sequential(*layers)


class Normalizer(nn.Module):
  """Fixed affine input normalization, fitted once from the initial replay fill."""

  def __init__(self, dim: int):
    super().__init__()
    self.register_buffer("mean", torch.zeros(dim))
    self.register_buffer("std", torch.ones(dim))

  @torch.no_grad()
  def fit(self, x: torch.Tensor, min_std: float = 1e-2) -> None:
    x = x.reshape(-1, x.shape[-1]).double()
    self.mean.copy_(x.mean(0).float())
    self.std.copy_(x.std(0).clamp_min(min_std).float())

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return (x - self.mean) / self.std


class Tracker(nn.Module):
  """SuperMimic motion encoder -> continuous tanh-bounded latent -> decoder.

  SM Table A.4: the motion encoder maps the K=10 future-reference features
  through an MLP (2048, 1024, 512, 256) to a ``latent_dim`` = 32 latent ``z``
  bounded by tanh; the shared decoder maps ``z`` and the last 10 observation
  frames through an MLP (2048, 1024, 512, 256) to the action. The paper adds
  no latent regularization for the motion-tracking interface, so none is used.

  ``joints`` (an ``observations.PolicyJoints``, not saved with the weights)
  names the controlled joints of a tracker without its fixed joints, whose
  action and observation widths are smaller; None means all 27 joints.
  Exports read it to size their interfaces."""

  def __init__(
    self,
    encoder_dim: int,
    history_dim: int,
    action_dim: int,
    joints=None,
    latent_dim: int = LATENT_DIM,
  ):
    super().__init__()
    self.joints = joints
    self.latent_dim = latent_dim
    widths = (2048, 1024, 512, 256)
    self.encoder_norm = Normalizer(encoder_dim)
    self.history_norm = Normalizer(history_dim)
    self.encoder = mlp(encoder_dim, widths, latent_dim, nn.ELU)
    self.decoder = mlp(history_dim + latent_dim, widths, action_dim, nn.ELU)
    with torch.no_grad():  # start near the default pose
      self.decoder[-1].weight.mul_(0.01)
      self.decoder[-1].bias.zero_()

  def encode(self, features: torch.Tensor) -> torch.Tensor:
    """Continuous latent ``z = tanh(enc(features))`` in (-1, 1)^latent_dim."""
    return torch.tanh(self.encoder(self.encoder_norm(features)))

  def decode(self, latent: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    return self.decoder(torch.cat((self.history_norm(history), latent), -1))

  def forward(self, features: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    return self.decode(self.encode(features), history)


def tracker_latent_dim(cfg: dict) -> int:
  """The saved run's continuous latent width. gpc-mjlab FSQ checkpoints have no
  ``latent_dim`` and a 16-wide quantized latent; this codebase cannot load them."""
  if "latent_dim" not in cfg:
    raise ValueError(
      "checkpoint config has no latent_dim: it is a gpc-mjlab FSQ tracker, not a "
      "continuous-latent tracker"
    )
  return int(cfg["latent_dim"])


def build_tracker_from_state(state: dict, device: str = "cpu") -> Tracker:
  """Reconstruct a saved Stage 1 ``Tracker`` (EMA weights when present).

  Stage 1b world-adapter checkpoints from super-adapter carry an ``adapter_type``
  and extra modules; they are not supported here."""
  from more_shoes.tasks.tracking.mdp import observations as O

  cfg = state["cfg"]
  if cfg.get("adapter_type"):
    raise ValueError(
      f"checkpoint is a Stage 1b {cfg['adapter_type']!r} world adapter; load it with "
      "DollhouseRobotics/super-adapter"
    )
  j = O.PolicyJoints.from_stage1(cfg, device)
  model = Tracker(
    j.encoder_dim, j.history_dim, j.num, joints=j, latent_dim=tracker_latent_dim(cfg)
  ).to(device)
  model.load_state_dict(tracker_weights(state))
  return model.eval()


@torch.no_grad()
def latent_stats(z: torch.Tensor, prefix: str = "latent/") -> dict[str, torch.Tensor]:
  """Usage and saturation of a batch of continuous latents (device tensors, no
  host reads, CUDA-graph safe). Replaces the FSQ code-usage metrics.

  ``effective_dims`` is the participation ratio of the batch covariance,
  (sum of eigenvalues)^2 / (sum of squared eigenvalues), computed from traces;
  it is ``latent_dim`` for isotropic use and 1 when one direction dominates."""
  z = z.float()
  std = z.std(0)
  zc = z - z.mean(0)
  c = zc.T @ zc / (z.shape[0] - 1)  # torch.cov synchronizes, which breaks CUDA-graph capture
  return {
    f"{prefix}abs_mean": z.abs().mean(),
    f"{prefix}saturation_fraction": (z.abs() > 0.99).float().mean(),
    f"{prefix}dim_std_mean": std.mean(),
    f"{prefix}dim_std_min": std.min(),
    f"{prefix}active_dims": (std > 0.05).float().sum(),
    f"{prefix}effective_dims": torch.diagonal(c).sum().square() / c.square().sum().clamp_min(1e-12),
  }


class WorldModel(nn.Module):
  """Deterministic velocity-delta dynamics with fixed normalization.

  ``dynamics`` maps normalized (local state, executed action, normalized
  context) to normalized velocity deltas. Full-state error normalization
  retains pose supervision after analytic integration; termination is analytic.
  """

  def __init__(
    self,
    local_dim: int,
    action_dim: int,
    context_dim: int,
    increment_dim: int,
    state_error_dim: int,
    widths: tuple[int, ...] = (2048, 2048, 2048),
  ):
    super().__init__()
    self.local_norm = Normalizer(local_dim)
    self.increment_norm = Normalizer(increment_dim)
    self.error_norm = Normalizer(state_error_dim)
    self.dynamics = mlp(
      local_dim + action_dim + context_dim,
      widths,
      increment_dim,
      nn.SiLU,
      layer_norm=True,
    )

  def increment(self, local: torch.Tensor, action: torch.Tensor, context: torch.Tensor):
    out = self.dynamics(torch.cat((self.local_norm(local), action, context), -1))
    return out * self.increment_norm.std + self.increment_norm.mean


class Critic(nn.Module):
  VALUE_SCALE = 100.0  # returns reach 5 / (1 - 0.99) = 500

  def __init__(self, dim: int):
    super().__init__()
    self.norm = Normalizer(dim)
    self.net = mlp(dim, (256, 128), 1, nn.ELU)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.VALUE_SCALE * self.net(self.norm(x))[..., 0]
