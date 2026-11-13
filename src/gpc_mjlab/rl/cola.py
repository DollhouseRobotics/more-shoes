"""CoLA: task-conditioned DoRA adapters on the frozen Stage 2 code prior.

The FiLM task input is the 4-D joystick command for steering, or another
task's ``task_dim`` observation (Safe-Fall). Joystick RLFT follows the G1 gpc
steering implementation (spec "Joystick RLFT"): every layer of the frozen
prior's causal transformer gets a DoRA residual whose rank-space activations
are FiLM-modulated by the task input,
``layer(x) + m * normalize(scale * (FiLM(x A, c)) B)`` (upstream ProtoMotions
``TransformerLayerWithDoRA``, reimplemented here). ``m`` starts
at zero, so the adapted policy is exactly the base prior at initialization
and the first update learns ``m``.

The prior's observation encoder, token embedding, positions, head and
observation statistics, and the frozen Stage 1.5 decoder, never change.
Tokens are drawn from the full-support temperature-1 categorical (not the
Stage 2 top-p nucleus), so PPO likelihood ratios are exact. Each draw inverts
the vocabulary-order CDF with an explicit uniform, so the Miniverse
controller owns the randomness and the export reproduces training draws.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from gpc_mjlab.rl import prior as P
from gpc_mjlab.rl.networks import FSQ_HALF_LEVELS, Tracker

COMMAND_DIM = 4  # local commanded velocity (x, y) and commanded facing (cos, sin)


class DoRA(nn.Module):
  def __init__(self, d_model: int, c_dim: int, rank: int, alpha: float):
    super().__init__()
    self.A = nn.Parameter(torch.randn(d_model, rank) / math.sqrt(d_model))
    self.B = nn.Parameter(torch.randn(rank, d_model) * 1e-4)
    self.m = nn.Parameter(torch.zeros(1, d_model))  # exact base equivalence at start
    self.scaling = alpha / rank
    self.gamma = nn.Linear(c_dim, rank)
    self.beta = nn.Linear(c_dim, rank)
    nn.init.zeros_(self.gamma.weight)
    nn.init.ones_(self.gamma.bias)
    nn.init.zeros_(self.beta.weight)
    nn.init.zeros_(self.beta.bias)

  def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    xa = (x @ self.A) * self.gamma(c)[:, None] + self.beta(c)[:, None]
    out = self.scaling * (xa @ self.B)
    return self.m * (out / (out.norm(dim=-1, keepdim=True) + 1e-6))


def categorical_draw(logits: torch.Tensor, uniform: torch.Tensor) -> torch.Tensor:
  """Full-support temperature-1 draw by inverting the vocabulary-order CDF."""
  probs = torch.softmax(logits.float(), -1)
  cdf = torch.cumsum(probs, -1)
  pos = (cdf <= uniform.float()[..., None] * cdf[..., -1:]).sum(-1)
  return pos.clamp(max=probs.shape[-1] - 1)


def categorical_statistics(logits, tokens, base_logits):
  """Per-token selected log-probabilities and prefix-summed entropy and
  KL(adapted || base). Conditionals are exact; the sum of conditional KLs at
  prefixes drawn from the adapted policy is an unbiased estimate of the
  sequence KL (G1 gpc ``categorical_statistics``)."""
  lp = logits.float().log_softmax(-1)
  base_lp = base_logits.detach().float().log_softmax(-1)
  p = lp.exp()
  selected = lp.gather(-1, tokens[..., None]).squeeze(-1)
  entropy = -(p * lp).sum(-1).sum(-1)
  kl = (p * (lp - base_lp)).sum(-1).sum(-1)
  return selected, entropy, kl


class ColaPolicy(nn.Module):
  """Frozen prior + frozen decoder + trainable command adapters."""

  def __init__(
    self,
    prior: P.CodePrior,
    tracker: Tracker,
    action_clip: float,
    rank: int = 32,
    alpha: float = 64.0,
    task_dim: int = COMMAND_DIM,
  ):
    super().__init__()
    self.prior = prior.eval().requires_grad_(False)
    self.tracker = tracker.eval().requires_grad_(False)
    self.action_clip = action_clip
    d = prior.head.in_features
    self.adapters = nn.ModuleList(
      DoRA(d, task_dim, rank, alpha) for _ in self.prior.transformer.layers
    )

  def train(self, mode: bool = True):
    super().train(mode)
    self.prior.eval()  # no dropout; statistics fixed
    self.tracker.eval()
    return self

  def adapter_parameters(self) -> list[nn.Parameter]:
    return list(self.adapters.parameters())

  @staticmethod
  def _block(layer: nn.TransformerEncoderLayer, x: torch.Tensor, past=None):
    """Post-LN ``TransformerEncoderLayer`` (eval) on new positions ``x`` (B, L, d)
    after ``past`` cached (keys, values), with causal attention.

    Same math as the PyTorch layer, but attention over at most four positions
    is a plain matmul/softmax: PyTorch's fused FP32 attention kernels spent
    over half of the rollout GPU time on these tiny sequences.
    """
    sa = layer.self_attn
    B, L, d = x.shape
    h = sa.num_heads
    q, k, v = F.linear(x, sa.in_proj_weight, sa.in_proj_bias).chunk(3, -1)
    if past is not None:
      k, v = torch.cat((past[0], k), 1), torch.cat((past[1], v), 1)
    S = k.shape[1]

    def heads(t):
      return t.reshape(B, t.shape[1], h, d // h).transpose(1, 2)

    scores = heads(q) @ heads(k).transpose(-1, -2) * (d // h) ** -0.5
    if L > 1:
      causal = torch.ones(L, S, dtype=torch.bool, device=x.device).tril(S - L)
      scores = scores.masked_fill(~causal, float("-inf"))
    a = (scores.softmax(-1) @ heads(v)).transpose(1, 2).reshape(B, L, d)
    y = layer.norm1(x + sa.out_proj(a))
    return layer.norm2(y + layer.linear2(layer.activation(layer.linear1(y)))), (k, v)

  def _hidden(self, seq: torch.Tensor, command: torch.Tensor, base: bool) -> torch.Tensor:
    x = seq
    for layer, adapter in zip(self.prior.transformer.layers, self.adapters, strict=True):
      y, _ = self._block(layer, x)
      x = y if base else y + adapter(x, command)
    return x

  def _sequence(self, obs: torch.Tensor, tokens: torch.Tensor, n: int) -> torch.Tensor:
    pr = self.prior
    ctx = pr.obs_encoder(pr.obs_norm(obs))[:, None]
    if n > 1:
      emb = pr.token_embed.weight.t()[tokens[:, : n - 1]] + pr.token_embed.bias
      ctx = torch.cat((ctx, emb), 1)
    return ctx + pr.pos[:, :n]

  def logits(
    self, obs: torch.Tensor, command: torch.Tensor, tokens: torch.Tensor, base: bool = False
  ) -> torch.Tensor:
    """Teacher-forced causal logits (B, 4, V); position k sees tokens[:, :k]."""
    seq = self._sequence(obs, tokens, P.NUM_TOKENS)
    return self.prior.head(self._hidden(seq, command, base))

  def sample(self, obs: torch.Tensor, command: torch.Tensor, uniform: torch.Tensor, base=False):
    """Draw the 4 tokens of one step with a key/value cache. Returns (tokens,
    logits (B, 4, V) at the sampled prefix), equal to the teacher-forced
    ``logits`` up to floating-point summation order."""
    pr = self.prior
    layers = list(pr.transformer.layers)
    cache: list = [None] * len(layers)
    x = pr.obs_encoder(pr.obs_norm(obs))[:, None]
    toks, out = [], []
    for k in range(P.NUM_TOKENS):  # unrolled; exports to ONNX
      if k:
        x = (pr.token_embed.weight.t()[toks[-1]] + pr.token_embed.bias)[:, None]
      x = x + pr.pos[:, k : k + 1]
      for i, (layer, adapter) in enumerate(zip(layers, self.adapters, strict=True)):
        y, cache[i] = self._block(layer, x, cache[i])
        x = y if base else y + adapter(x, command)
      lg = pr.head(x[:, 0])
      toks.append(categorical_draw(lg, uniform[:, k]))
      out.append(lg)
    return torch.stack(toks, 1), torch.stack(out, 1)

  def decode(self, tokens: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    """Normalized executed action from the frozen decoder."""
    codes = P.tokens_to_codes(tokens)
    action = self.tracker.decode(codes / FSQ_HALF_LEVELS, history)
    return action.clamp(-self.action_clip, self.action_clip)
