"""FIFO replay of real simulator transitions, ``capacity`` steps per env.

Each slot stores one policy step of every env: the pre-action physical state,
the noisy actor observation actually seen, the executed action, the next
physical state, realized context, motion clip/frame and boundary labels.
``episode`` identifies a contiguous segment: it changes at every reset and at
every collection gap (resume), so neither model windows nor reconstructed
observation histories cross a boundary. ``ep_step`` counts steps within the
segment and reconstructs the reset padding of the decoder history exactly.

The fill level is mirrored on the device (``count_t``) and sampling bounds are
computed from it, so sampling never reads the host and can be replayed from a
CUDA graph while the buffer keeps filling.
"""

from __future__ import annotations

import torch

from gpc_mjlab.tasks.tracking.mdp import observations as O

FIELDS = {
  "state": 67,
  "next_state": 67,
  "obs": O.OBS_DIM,
  "action": 27,
  "context": 113,  # physics context; wider with the shoe parameters
}
INDEX_FIELDS = ("clip", "frame", "episode", "ep_step")
FLAG_FIELDS = ("failure", "clip_end", "timeout")


class Replay:
  def __init__(
    self,
    capacity: int,
    num_envs: int,
    device: str,
    context_dim: int = 113,
    action_dim: int = 27,
    obs_dim: int = O.OBS_DIM,
  ):
    """``action_dim`` and ``obs_dim`` are the policy widths (smaller without fixed joints)."""
    self.capacity, self.num_envs, self.device = capacity, num_envs, device
    dims = FIELDS | {"context": context_dim, "action": action_dim, "obs": obs_dim}
    self.data = {k: torch.zeros(capacity, num_envs, d, device=device) for k, d in dims.items()}
    for k in INDEX_FIELDS:
      self.data[k] = torch.zeros(capacity, num_envs, dtype=torch.int32, device=device)
    for k in FLAG_FIELDS:
      self.data[k] = torch.zeros(capacity, num_envs, dtype=torch.bool, device=device)
    self.count = 0  # vector steps written in total
    self.count_t = torch.zeros((), dtype=torch.long, device=device)

  def add(self, **values: torch.Tensor) -> None:
    slot = self.count % self.capacity
    for k, v in values.items():
      self.data[k][slot] = v
    self.count += 1
    self.count_t.fill_(self.count)

  def _uniform(self, lo: torch.Tensor, hi: torch.Tensor, n: int) -> torch.Tensor:
    """``n`` integers uniform on [lo, hi) with device-side bounds."""
    u = torch.rand(n, device=self.device, dtype=torch.float64)
    return torch.minimum(lo + (u * (hi - lo).double()).long(), hi - 1)

  @property
  def size(self) -> int:
    return min(self.count, self.capacity)

  def _oldest(self) -> int:
    return max(0, self.count - self.capacity)

  def _gather(self, field: str, t: torch.Tensor, env: torch.Tensor) -> torch.Tensor:
    return self.data[field][t % self.capacity, env]

  def sample_windows(self, batch: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Absolute start steps and envs of ``length``-step windows inside one segment."""
    lo, hi = self._oldest(), self.count - length  # inclusive start range
    if hi < lo:
      raise RuntimeError("replay holds no full window")
    out_t, out_e, have = [], [], 0
    while have < batch:
      n = 2 * (batch - have) + 64
      t = torch.randint(lo, hi + 1, (n,), device=self.device)
      e = torch.randint(0, self.num_envs, (n,), device=self.device)
      ok = self._gather("episode", t, e) == self._gather("episode", t + length - 1, e)
      out_t.append(t[ok])
      out_e.append(e[ok])
      have += int(ok.sum())
    return torch.cat(out_t)[:batch], torch.cat(out_e)[:batch]

  def sample_windows_fixed(
    self, batch: int, length: int
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``sample_windows`` without host reads: draws 2 x batch + 64 uniform
    candidates and keeps the first ``batch`` that stay inside one segment
    (a stable sort, so the kept windows are uniform over valid windows).
    Returns starts, envs and a validity mask; a window is invalid only in the
    vanishing case of fewer valid candidates than ``batch``, and callers must
    give it zero weight."""
    n = 2 * batch + 64
    lo = (self.count_t - self.capacity).clamp_min(0)
    t = self._uniform(lo, self.count_t - length + 1, n)
    e = torch.randint(0, self.num_envs, (n,), device=self.device)
    ok = self._gather("episode", t, e) == self._gather("episode", t + length - 1, e)
    idx = torch.sort((~ok).to(torch.uint8), stable=True).indices[:batch]
    return t[idx], e[idx], ok[idx]

  def window(
    self, t: torch.Tensor, env: torch.Tensor, length: int, fields=None
  ) -> dict[str, torch.Tensor]:
    steps = t[:, None] + torch.arange(length, device=self.device)
    e = env[:, None].expand_as(steps)
    return {k: self._gather(k, steps, e) for k in (fields or self.data)}

  def sample_windows_with_history(
    self, batch: int, history: int, length: int
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample ``length``-step windows inside one segment plus their reset-padded
    ``history``-step observation history ending at each window start ``t``."""
    n = 2 * batch + 64
    lo = (self.count_t - self.capacity).clamp_min(0) + history - 1
    t = self._uniform(lo, self.count_t - length + 1, n)
    e = torch.randint(0, self.num_envs, (n,), device=self.device)
    ok = self._gather("episode", t, e) == self._gather("episode", t + length - 1, e)
    idx = torch.sort((~ok).to(torch.uint8), stable=True).indices[:batch]
    t, e, ok = t[idx], e[idx], ok[idx]
    back = torch.arange(history - 1, -1, -1, device=self.device)  # oldest first
    ep_step = self._gather("ep_step", t, e).long()
    offset = torch.minimum(back[None], ep_step[:, None])
    hist = self._gather("obs", t[:, None] - offset, e[:, None].expand_as(offset))
    return t, e, ok, hist

  def applied_actions(
    self, t: torch.Tensor, env: torch.Tensor, length: int, delay: torch.Tensor
  ) -> torch.Tensor:
    """Reconstruct executed delayed actions over a ``length``-step window."""
    j = torch.arange(length, device=self.device)[None]
    ep0 = self._gather("ep_step", t, env).long()[:, None]
    d = delay.long()[:, None]
    valid = ep0 + j >= d
    src_t = (t[:, None] + j - d).clamp_min(0)
    acts = self._gather("action", src_t, env[:, None].expand_as(src_t))
    return acts * valid[..., None].to(acts.dtype)

  def sample_starts(
    self, batch: int, history: int, action_delay_max: int = 0
  ) -> dict[str, torch.Tensor]:
    """Imagination start states with their reconstructed actor histories."""
    need = max(history - 1, action_delay_max)
    lo = (self.count_t - self.capacity).clamp_min(0) + need
    t = self._uniform(lo, self.count_t, batch)
    e = torch.randint(0, self.num_envs, (batch,), device=self.device)
    out = {k: self._gather(k, t, e) for k in ("state", "context", "clip", "frame")}
    back = torch.arange(history - 1, -1, -1, device=self.device)  # oldest first
    ep_step = self._gather("ep_step", t, e).long()
    offset = torch.minimum(back[None], ep_step[:, None])
    out["history"] = self._gather("obs", t[:, None] - offset, e[:, None].expand_as(offset))
    if action_delay_max > 0:
      # Queue slots before step 0: [a_{t-1}, a_{t-2}, ..., a_{t-delay_max}, 0]
      k = torch.arange(1, action_delay_max + 2, device=self.device)[None]
      valid = ep_step[:, None] >= k
      src_t = (t[:, None] - k).clamp_min(0)
      q = self._gather("action", src_t, e[:, None].expand_as(src_t))
      out["action_queue"] = q * valid[..., None].to(q.dtype)
    return out

  def state_dict(self) -> dict:
    n = self.size
    if self.count <= self.capacity:
      data = {k: v[:n].cpu() for k, v in self.data.items()}
    else:  # rotate on CPU so saving never duplicates the multi-GB buffer in VRAM
      s = self.count % self.capacity
      data = {k: torch.cat((v[s:].cpu(), v[:s].cpu())) for k, v in self.data.items()}
    return {"count": self.count, "capacity": self.capacity, "data": data}

  def load_state_dict(self, state: dict) -> None:
    assert state["capacity"] == self.capacity
    data = state["data"]
    n = next(iter(data.values())).shape[0]
    self.count = state["count"]
    self.count_t.fill_(self.count)
    s = self.count % self.capacity if self.count > self.capacity else 0
    # Slot of the oldest stored step is ``s``; restore positions modulo capacity.
    idx = (torch.arange(n, device=self.device) + s) % self.capacity
    for k, v in data.items():
      self.data[k][idx] = v.to(self.device)
