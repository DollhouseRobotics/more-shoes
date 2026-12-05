"""Stage 1b World Adapter: temporal history encoder and frozen-base decoder adapters.

Combines Any2Track's history-encoded dynamics latent (1D temporal ConvMLP
supervised by an autoregressive world-model proxy) with zero/identity-initialized
decoder adapters (AnyAdapter layer-wise residual, dynamics-conditioned SHOES
bounded FiLM + action linear adapter, low-rank multi-layer residual, and an
action-only residual control).

The base ``Tracker`` (encoder, continuous 32-D latent and decoder) stays
strictly frozen so clean nominal tracking is preserved and the base latent
keeps its meaning; only the decoder is modulated.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from super_adapter.rl.networks import Normalizer, Tracker, mlp, tracker_weights
from super_adapter.tasks.tracking.mdp import observations as O

ADAPTER_TYPES = ("anyadapter", "shoes_film", "shoes_film_obs", "lora", "action_residual")
BASE_DECODER_WIDTHS = (2048, 1024, 512, 256)


def _decoder_linears(decoder: nn.Sequential) -> list[nn.Linear]:
  return [m for m in decoder if isinstance(m, nn.Linear)]


def _zero_linear(layer: nn.Linear) -> nn.Linear:
  with torch.no_grad():
    layer.weight.zero_()
    if layer.bias is not None:
      layer.bias.zero_()
  return layer


class HistoryEncoder(nn.Module):
  """Temporal 1D ConvMLP encoding ``history_len`` frames of proprioception into ``e_t``."""

  def __init__(
    self,
    obs_dim: int,
    latent_dim: int = 128,
    history_len: int = 80,
    prev_action_slice: slice | None = None,
  ):
    super().__init__()
    self.obs_dim = obs_dim
    self.latent_dim = latent_dim
    self.history_len = history_len
    self.prev_action_slice = prev_action_slice
    self.obs_norm = Normalizer(obs_dim)
    if history_len >= 40:
      self.conv = nn.Sequential(
        nn.Conv1d(obs_dim, 64, kernel_size=9, stride=5),
        nn.SiLU(),
        nn.Conv1d(64, 64, kernel_size=6, stride=3),
        nn.SiLU(),
      )
    else:
      k1 = min(5, max(1, history_len))
      s1 = 2 if history_len >= 6 else 1
      k2 = min(3, max(1, (history_len - k1) // s1 + 1))
      self.conv = nn.Sequential(
        nn.Conv1d(obs_dim, 64, kernel_size=k1, stride=s1),
        nn.SiLU(),
        nn.Conv1d(64, 64, kernel_size=k2, stride=1),
        nn.SiLU(),
      )
    with torch.no_grad():
      dummy = torch.zeros(1, obs_dim, history_len)
      flat_dim = self.conv(dummy).reshape(1, -1).shape[-1]
    self.proj = nn.Sequential(nn.Linear(flat_dim, latent_dim), nn.LayerNorm(latent_dim))

  @torch.no_grad()
  def fit_norm(self, obs: torch.Tensor) -> None:
    self.obs_norm.fit(obs.reshape(-1, self.obs_dim))
    if self.prev_action_slice is not None:
      self.obs_norm.mean[self.prev_action_slice] = 0.0
      self.obs_norm.std[self.prev_action_slice] = 1.0

  def forward(self, history: torch.Tensor) -> torch.Tensor:
    if history.dim() == 2:
      history = history.reshape(history.shape[0], self.history_len, self.obs_dim)
    x = self.obs_norm(history).transpose(1, 2)  # (B, obs_dim, H)
    feat = self.conv(x).reshape(x.shape[0], -1)
    return self.proj(feat)


class AnyAdapter(nn.Module):
  """Any2Track zero-init layer-wise additive residual adapter over frozen decoder."""

  def __init__(self, widths: tuple[int, ...], action_dim: int, latent_dim: int):
    super().__init__()
    layers = [_zero_linear(nn.Linear(latent_dim, widths[0]))]
    for a, b in zip(widths[:-1], widths[1:], strict=True):
      layers.append(_zero_linear(nn.Linear(a, b)))
    layers.append(_zero_linear(nn.Linear(widths[-1], action_dim)))
    self.layers = nn.ModuleList(layers)

  def forward(
    self,
    base_decoder: nn.Sequential,
    x: torch.Tensor,
    e: torch.Tensor,
    obs_now: torch.Tensor,
    latent: torch.Tensor,
  ) -> torch.Tensor:
    del obs_now, latent
    base = _decoder_linears(base_decoder)
    h = F.elu(base[0](x) + self.layers[0](e))
    for b_lin, a_lin in zip(base[1:-1], self.layers[1:-1], strict=True):
      h = F.elu(b_lin(h) + a_lin(h))
    return base[-1](h) + self.layers[-1](h)


class DynamicShoesAdapter(nn.Module):
  """SHOES bounded FiLM + action linear adapter generalized to multi-domain e_t."""

  def __init__(
    self,
    widths: tuple[int, ...],
    action_dim: int,
    latent_dim: int,
    obs_dim: int = 0,
    alpha: float = 0.5,
    action_alpha: float = 0.5,
  ):
    super().__init__()
    self.widths = widths
    self.action_dim = action_dim
    self.obs_dim = obs_dim
    self.alpha = float(alpha)
    self.action_alpha = float(action_alpha)
    self.obs_norm = Normalizer(obs_dim) if obs_dim > 0 else None
    out_dim = 2 * sum(widths) + 2 * action_dim
    self.generator = mlp(latent_dim + obs_dim, (256, 256), out_dim, nn.SiLU)
    _zero_linear(self.generator[-1])

  def forward(
    self,
    base_decoder: nn.Sequential,
    x: torch.Tensor,
    e: torch.Tensor,
    obs_now: torch.Tensor,
    latent: torch.Tensor,
  ) -> torch.Tensor:
    del latent
    cond = e if self.obs_norm is None else torch.cat((e, self.obs_norm(obs_now)), -1)
    mod = self.generator(cond)
    base = _decoder_linears(base_decoder)
    offset = 0
    h = x
    for lin, w in zip(base[:-1], self.widths, strict=True):
      h = F.elu(lin(h))
      gamma = mod[:, offset : offset + w]
      beta = mod[:, offset + w : offset + 2 * w]
      offset += 2 * w
      h = (1.0 + self.alpha * torch.tanh(gamma)) * h + self.alpha * torch.tanh(beta)
    a_base = base[-1](h)
    a_scale = mod[:, offset : offset + self.action_dim]
    a_bias = mod[:, offset + self.action_dim : offset + 2 * self.action_dim]
    return (1.0 + self.action_alpha * torch.tanh(a_scale)) * a_base + a_bias


class LoRAAdapter(nn.Module):
  """Low-rank layer-wise residual adapter with direct e_t injection at every layer."""

  def __init__(self, widths: tuple[int, ...], action_dim: int, latent_dim: int, rank: int = 64):
    super().__init__()
    out_dims = (*widths, action_dim)
    self.e_proj = nn.ModuleList([_zero_linear(nn.Linear(latent_dim, d)) for d in out_dims])
    self.lora_a = nn.ModuleList([nn.Linear(w, rank, bias=False) for w in widths])
    self.lora_b = nn.ModuleList(
      [_zero_linear(nn.Linear(rank, d, bias=False)) for d in out_dims[1:]]
    )

  def forward(
    self,
    base_decoder: nn.Sequential,
    x: torch.Tensor,
    e: torch.Tensor,
    obs_now: torch.Tensor,
    latent: torch.Tensor,
  ) -> torch.Tensor:
    del obs_now, latent
    base = _decoder_linears(base_decoder)
    h = F.elu(base[0](x) + self.e_proj[0](e))
    for i, b_lin in enumerate(base[1:-1]):
      h = F.elu(b_lin(h) + self.lora_b[i](self.lora_a[i](h)) + self.e_proj[i + 1](e))
    return base[-1](h) + self.lora_b[-1](self.lora_a[-1](h)) + self.e_proj[-1](e)


class ActionResidualAdapter(nn.Module):
  """Action-space-only residual control baseline: a = base(x) + MLP(e_t, o_t, z)."""

  def __init__(self, action_dim: int, latent_dim: int, obs_dim: int, tracker_latent_dim: int):
    super().__init__()
    self.obs_norm = Normalizer(obs_dim)
    self.net = mlp(latent_dim + obs_dim + tracker_latent_dim, (256, 256), action_dim, nn.SiLU)
    _zero_linear(self.net[-1])

  def forward(
    self,
    base_decoder: nn.Sequential,
    x: torch.Tensor,
    e: torch.Tensor,
    obs_now: torch.Tensor,
    latent: torch.Tensor,
  ) -> torch.Tensor:
    a_base = base_decoder(x)
    delta = self.net(torch.cat((e, self.obs_norm(obs_now), latent), -1))
    return a_base + delta


def build_adapter(
  adapter_type: str,
  action_dim: int,
  latent_dim: int,
  obs_dim: int,
  rank: int = 64,
  alpha: float = 0.5,
  widths: tuple[int, ...] = BASE_DECODER_WIDTHS,
  tracker_latent_dim: int = 32,
) -> nn.Module:
  if adapter_type == "anyadapter":
    return AnyAdapter(widths, action_dim, latent_dim)
  if adapter_type == "shoes_film":
    return DynamicShoesAdapter(widths, action_dim, latent_dim, obs_dim=0, alpha=alpha)
  if adapter_type == "shoes_film_obs":
    return DynamicShoesAdapter(widths, action_dim, latent_dim, obs_dim=obs_dim, alpha=alpha)
  if adapter_type == "lora":
    return LoRAAdapter(widths, action_dim, latent_dim, rank=rank)
  if adapter_type == "action_residual":
    return ActionResidualAdapter(action_dim, latent_dim, obs_dim, tracker_latent_dim)
  raise ValueError(f"unknown adapter_type {adapter_type!r}; choose from {ADAPTER_TYPES}")


class AdaptedTracker(nn.Module):
  """Frozen Stage 1a Tracker paired with a trainable HistoryEncoder and Decoder Adapter.

  Drop-in replacement for ``Tracker`` across evaluation and ONNX export:
  ``encode`` runs the frozen Stage 1a encoder unchanged, while ``decode``
  runs the frozen decoder modulated by the online dynamics adapter.
  """

  def __init__(
    self,
    base: Tracker,
    adapter_type: str,
    history_len: int = 80,
    latent_dim: int = 128,
    rank: int = 64,
    alpha: float = 0.5,
  ):
    super().__init__()
    j = O.tracker_joints(base) if base.joints is None else base.joints
    self.base = base
    self.base.eval().requires_grad_(False)
    self.joints = base.joints
    self.obs_dim = j.obs_dim
    self.action_dim = j.num
    self.adapter_type = adapter_type
    self.history_len = history_len
    self.latent_dim = latent_dim
    self.rank = rank
    self.alpha = alpha
    self.history_encoder = HistoryEncoder(
      j.obs_dim, latent_dim=latent_dim, history_len=history_len, prev_action_slice=j.prev_action
    )
    self.adapter = build_adapter(
      adapter_type,
      action_dim=j.num,
      latent_dim=latent_dim,
      obs_dim=j.obs_dim,
      rank=rank,
      alpha=alpha,
      tracker_latent_dim=base.latent_dim,
    )

  def train(self, mode: bool = True) -> AdaptedTracker:
    super().train(mode)
    self.base.eval()
    return self

  def encode(self, features: torch.Tensor) -> torch.Tensor:
    return self.base.encode(features)

  def encode_history(self, long_history: torch.Tensor) -> torch.Tensor:
    return self.history_encoder(long_history)

  def _split_history(self, long_history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if long_history.dim() == 2:
      long_history = long_history.reshape(long_history.shape[0], self.history_len, self.obs_dim)
    short = long_history[:, -O.HISTORY :, :].reshape(long_history.shape[0], -1)
    obs_now = long_history[:, -1, :]
    return short, obs_now

  def decode(
    self,
    latent: torch.Tensor,
    long_history: torch.Tensor,
    e_t: torch.Tensor | None = None,
  ) -> torch.Tensor:
    short_hist, obs_now = self._split_history(long_history)
    e = self.history_encoder(long_history) if e_t is None else e_t
    x = torch.cat((self.base.history_norm(short_hist), latent), -1)
    return self.adapter(self.base.decoder, x, e, obs_now, latent)

  def decode_base(self, latent: torch.Tensor, long_history: torch.Tensor) -> torch.Tensor:
    short_hist, _ = self._split_history(long_history)
    return self.base.decode(latent, short_hist)

  def forward(self, features: torch.Tensor, long_history: torch.Tensor) -> torch.Tensor:
    return self.decode(self.encode(features), long_history)


def tracker_history_len(tracker: nn.Module) -> int:
  return int(getattr(tracker, "history_len", O.HISTORY))


def motion_latent_dim(tracker: nn.Module) -> int:
  """Width of the motion encoder's latent z (an ``AdaptedTracker``'s own
  ``latent_dim`` is its history-encoder dynamics latent e_t)."""
  base = getattr(tracker, "base", tracker)
  assert isinstance(base, Tracker), type(base)
  return base.latent_dim


def tracker_latent_dim(cfg: dict) -> int:
  """The saved run's continuous latent width. gpc-mjlab FSQ checkpoints have no
  ``latent_dim`` and a 16-wide quantized latent; this codebase cannot load them."""
  if "latent_dim" not in cfg:
    raise ValueError(
      "checkpoint config has no latent_dim: it is a gpc-mjlab FSQ tracker, not a "
      "super-adapter continuous-latent tracker"
    )
  return int(cfg["latent_dim"])


def build_tracker_from_state(state: dict, device: str = "cpu") -> Tracker | AdaptedTracker:
  """Reconstruct either a plain Stage 1 ``Tracker`` or a Stage 1b ``AdaptedTracker``."""
  cfg = state["cfg"]
  j = O.PolicyJoints.from_stage1(cfg, device)
  base = Tracker(
    j.encoder_dim, j.history_dim, j.num, joints=j, latent_dim=tracker_latent_dim(cfg)
  ).to(device)
  adapter_type = cfg.get("adapter_type", "")
  if adapter_type:
    model: Tracker | AdaptedTracker = AdaptedTracker(
      base,
      adapter_type=adapter_type,
      history_len=int(cfg.get("adapter_history", 80)),
      latent_dim=int(cfg.get("adapter_latent_dim", 128)),
      rank=int(cfg.get("adapter_rank", 64)),
      alpha=float(cfg.get("adapter_alpha", 0.5)),
    ).to(device)
  else:
    model = base
  model.load_state_dict(tracker_weights(state))
  return model.eval()
