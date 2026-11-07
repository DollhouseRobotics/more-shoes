"""Stage 2 side processes: the expert collector, the evaluator and export workers.

The frozen teacher makes collection independent of the prior being trained,
so collection runs ahead of optimization without changing what is learned.
Each rank owns rollout buffers on its GPU, shared with its collector process
by CUDA IPC; a buffer holds exactly one 64-step rollout of ``num_envs``
environments. Buffers are consumed in the order they were filled, each
exactly once, and returned to the collector only after the optimization pass
that read them has finished.

With ``env_groups`` G > 1 the collector simulates G x ``num_envs``
environments in one MJLab environment and fills G buffers per 64 steps, one
per contiguous block of ``num_envs`` environments, consumed as G successive
iterations. Every iteration still trains on 64 consecutive steps of
``num_envs`` continuing episodes; consecutive iterations then come from
different episode groups instead of continuing the same episodes.

Collector and evaluator processes never enable TF32: the teacher, the
simulator-side torch code, evaluation and export run in FP32.
"""

from __future__ import annotations

import ctypes
import os
import queue
import signal
import sys
from pathlib import Path

import torch
import torch.multiprocessing as mp

from gpc_mjlab.tasks.tracking.rl.stage2_cfg import Stage2Cfg

CTX = mp.get_context("spawn")


def _fp32_only(device: str, threads: int | None = None) -> None:
  """Child-process setup: exit with the parent (Linux), FP32 only, thread budget."""
  if sys.platform.startswith("linux"):
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
  torch.backends.cuda.matmul.allow_tf32 = False
  torch.backends.cudnn.allow_tf32 = False
  if threads:
    torch.set_num_threads(threads)
  if device.startswith("cuda"):
    torch.cuda.set_device(device)


def collector_main(cfg_dict, motions, teacher, device, seed, bufs, free_q, full_q, init):
  from gpc_mjlab.tasks.tracking.rl.stage2 import Collector

  _fp32_only(device, threads=2)
  cfg = Stage2Cfg.from_dict(cfg_dict)
  n, groups = cfg.num_envs, cfg.env_groups
  torch.manual_seed(seed)
  c = Collector(cfg, Path(motions), Path(teacher), device, n * groups)
  if init is not None:
    c.load_state_dict(init)
  else:
    c.env.reset()
  T = cfg.rollout_steps
  if groups > 1:  # contiguous staging, then one copy per group buffer
    staging = (
      torch.empty(T, n * groups, *bufs[0][0].shape[2:], device=device),
      torch.empty(T, n * groups, *bufs[0][1].shape[2:], dtype=torch.long, device=device),
      torch.empty(T, n * groups, *bufs[0][2].shape[2:], device=device),
    )
  full_q.put(("ready", None, None))
  while True:
    slots = [free_q.get() for _ in range(groups)]
    if any(s is None for s in slots):
      break
    if groups == 1:
      result = c.collect(*bufs[slots[0]])
    else:
      result = c.collect(*staging)
      for g, slot in enumerate(slots):
        for dst, src in zip(bufs[slot], staging, strict=True):
          dst.copy_(src[:, g * n : (g + 1) * n])
    if device.startswith("cuda"):
      torch.cuda.synchronize(device)
    state = c.state_dict()
    for g, slot in enumerate(slots):
      # Diagnostics of the whole collection travel with its first buffer.
      part = result if g == 0 else {"means": {}, "lists": {}}
      full_q.put(("rollout", slot, part | {"state": state if g == groups - 1 else None}))


class AsyncCollection:
  """One rank's collector process and rollout buffers."""

  def __init__(self, trainer, motions: Path, teacher: Path, init_state: dict | None):
    cfg, self.device = trainer.cfg, trainer.device
    groups = cfg.env_groups
    self.bufs = [trainer.rollout_buffers(shared=True) for _ in range(cfg.prefetch * groups)]
    self.full_q, self.free_q = CTX.Queue(), CTX.Queue()
    seed = cfg.seed + 1000 + 100 * trainer.rank
    self.proc = CTX.Process(
      target=collector_main,
      args=(
        cfg.to_dict(),
        str(motions),
        str(teacher),
        self.device,
        seed,
        self.bufs,
        self.free_q,
        self.full_q,
        init_state,
      ),
      daemon=True,
    )
    self.proc.start()
    kind, *_ = self._get()
    assert kind == "ready"
    for slot in range(len(self.bufs)):
      self.free_q.put(slot)
    self.state: dict = init_state or {}

  def _get(self, timeout: float = 600.0):
    while True:
      try:
        return self.full_q.get(timeout=timeout)
      except queue.Empty:
        if not self.proc.is_alive():
          raise RuntimeError("collector process exited") from None

  def next(self):
    """Block for the next rollout in fill order: (slot, buffers, diagnostics, transitions)."""
    _, slot, result = self._get()
    state = result.pop("state")
    if state is not None:
      self.state = state
    obs = self.bufs[slot][0]
    return slot, self.bufs[slot], result, obs.shape[0] * obs.shape[1]

  def done(self, slot: int) -> None:
    """Return a consumed buffer once every kernel reading it has finished."""
    if self.device.startswith("cuda"):
      torch.cuda.synchronize(self.device)
    self.free_q.put(slot)

  def close(self) -> None:
    for _ in range(64):
      self.free_q.put(None)
    self.proc.join(timeout=30)
    if self.proc.is_alive():
      self.proc.terminate()


def evaluator_main(cfg_dict, motions, teacher, device, in_q, out_q):
  """Evaluate prior weight snapshots in a separate process and environment."""
  from gpc_mjlab.tasks.tracking.rl.stage2 import Stage2Trainer

  _fp32_only(device, threads=4)
  cfg = Stage2Cfg.from_dict(cfg_dict)
  cfg.compile_prior = False  # evaluation never trains
  t = Stage2Trainer(cfg, Path(motions), Path(teacher), device, collect=False)
  out_q.put(("ready", None))
  while (msg := in_q.get()) is not None:
    iteration, prior_state, quality = msg
    t.prior.load_state_dict(prior_state)
    t.iteration = iteration
    metrics, before, after = t.evaluate(quality)
    out_q.put(("eval", (iteration, metrics, before, after)))


class AsyncEvaluator:
  def __init__(self, cfg: Stage2Cfg, motions: Path, teacher: Path, device: str):
    self.in_q, self.out_q = CTX.Queue(), CTX.Queue()
    self.proc = CTX.Process(
      target=evaluator_main,
      args=(cfg.to_dict(), str(motions), str(teacher), device, self.in_q, self.out_q),
      daemon=True,
    )
    self.proc.start()
    kind, _ = self.out_q.get(timeout=1800)
    assert kind == "ready"
    self.outstanding = 0

  def submit(self, iteration: int, prior: torch.nn.Module, quality: bool = False) -> None:
    state = {k: v.detach().cpu().clone() for k, v in prior.state_dict().items()}
    self.in_q.put((iteration, state, quality))
    self.outstanding += 1

  def poll(self, block: bool = False):
    """Finished evaluations: list of (iteration, metrics, before, after)."""
    out = []
    while self.outstanding:
      try:
        kind, value = self.out_q.get(block=block, timeout=3600 if block else None)
      except queue.Empty:
        break
      if not self.proc.is_alive() and kind != "eval":
        raise RuntimeError("evaluator process exited")
      out.append(value)
      self.outstanding -= 1
    if self.outstanding and not self.proc.is_alive():
      raise RuntimeError("evaluator process exited")
    return out

  def close(self) -> None:
    self.in_q.put(None)
    self.proc.join(timeout=60)


def export_worker_init(threads: int) -> None:
  _fp32_only("cpu", threads=threads)
  os.environ.setdefault("OMP_NUM_THREADS", str(threads))
