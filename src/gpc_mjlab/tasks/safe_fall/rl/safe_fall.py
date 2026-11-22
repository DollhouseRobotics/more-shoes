"""Safe-Fall CoLA RLFT: the shared categorical PPO on the frozen Stage 2 prior.

Robo-GPC A.4: the adapters see the five-frame task input, the frozen prior
sees proprioception, and the rollout reward is the Table 4 reward minus 0.05
times KL(adapted || unconditioned prior). Collection, GAE, PPO, checkpoints
and resume are ``ColaTrainer``'s. This module adds the start sources, the
impact-weight ramp and the paper's push evaluation (Section 4.4): from
sampled pre-fall joystick-rollout states, no push or a 0.6 or 1.0 m/s push
forward, backward, left or right, then the controller is switched on. The
frozen prior and the damping baseline are evaluated with the same seeds at
iteration 0.
"""

from __future__ import annotations

from pathlib import Path

import torch

from gpc_mjlab.rl import prior as P
from gpc_mjlab.tasks.safe_fall import mdp as M
from gpc_mjlab.tasks.safe_fall.rl.safe_fall_cfg import SafeFallCfg
from gpc_mjlab.tasks.safe_fall.rl.safe_fall_env import PRIVILEGED_DIM, SafeFallEnv
from gpc_mjlab.tasks.steering.rl.cola import ColaTrainer
from gpc_mjlab.tasks.tracking.mdp.motion_library import POLICY_HZ, MotionLibrary
from gpc_mjlab.tasks.tracking.rl.stage2 import code_stats


def push_conditions(magnitudes) -> list[tuple[str, float, float]]:
  """(label, forward, left) m/s: no push, then each direction and magnitude."""
  out = [("stand", 0.0, 0.0)]
  for name, fx, fy in (("fwd", 1, 0), ("back", -1, 0), ("left", 0, 1), ("right", 0, -1)):
    out += [(f"{name}_{m:g}", fx * m, fy * m) for m in magnitudes]
  return out


def load_bank(path: Path) -> dict:
  bank = torch.load(path, map_location="cpu", weights_only=False)
  if bank.get("kind") != "safe-fall-joystick-starts":
    raise ValueError(f"{path} is not a joystick start bank")
  return bank


def eval_starts(cfg: SafeFallCfg, bank: dict) -> tuple[torch.Tensor, torch.Tensor]:
  """Fixed evaluation starts (eval_envs, 67) and their condition indices:
  pre-fall (standing or moving) bank states at heading zero, each paired
  across every push condition."""
  conditions = push_conditions(cfg.eval_push_mps)
  per = cfg.eval_envs // len(conditions)
  if per * len(conditions) != cfg.eval_envs:
    raise ValueError("eval_envs must be a multiple of the push conditions")
  labels = bank["labels"]
  pool = torch.nonzero(labels != M.LABELS.index("disturbed")).squeeze(-1)
  gen = torch.Generator().manual_seed(cfg.eval_seed)
  pick = pool[torch.randperm(len(pool), generator=gen)[:per]]
  states = bank["states"][pick]
  base = M.rotate_start(states, -M.heading(states))
  cond = torch.arange(cfg.eval_envs) // per
  forward = torch.tensor([conditions[c][1] for c in cond])
  left = torch.tensor([conditions[c][2] for c in cond])
  return M.push(base.repeat(len(conditions), 1), forward, left), cond


class SafeFallTrainer(ColaTrainer):
  task_dim = M.TASK_DIM
  privileged_dim = PRIVILEGED_DIM
  # Push evaluation: per-trial peaks (metric -> info key, scale), means over
  # the final ``eval_lying_s`` (metric -> info key) and the settled metrics
  # also reported per push condition.
  peak_metrics = {
    "floor_force_kn": ("task/peak_floor_force_n", 1e-3),
    "body_force_kn": ("task/peak_body_force_n", 1e-3),
    "torso_force_kn": ("task/peak_torso_force_n", 1e-3),
    "wrist_force_kn": ("task/peak_wrist_force_n", 1e-3),
  }
  settled_metrics = {
    "lying_rate": "task/lying",
    "torso_height_m": "task/torso_height_m",
    "pelvis_speed_mps": "task/pelvis_speed_mps",
  }
  push_settled = ("lying_rate",)

  def __init__(
    self,
    cfg: SafeFallCfg,
    prior_path: Path,
    motions: Path,
    starts: Path,
    device: str,
    evaluate: bool = True,
  ):
    self.library = MotionLibrary(motions, device)
    self.bank = load_bank(starts)
    self.bank_states = self.bank["states"].to(device)
    self.device = device
    self.conditions = push_conditions(cfg.eval_push_mps)
    starts_eval, self.eval_condition = eval_starts(cfg, self.bank)
    self.eval_assignment = starts_eval.to(device)
    super().__init__(cfg, prior_path, device, evaluate)

  def make_env(self, num_envs: int, seed: int, evaluation: bool) -> SafeFallEnv:
    return SafeFallEnv(
      self.cfg, num_envs, self.device, seed, self.library, self.bank_states, self.joints
    )

  def start(self) -> None:
    super().start()
    self.env.stagger()

  def load_resumable(self, state: dict) -> None:
    super().load_resumable(state)  # restores the start RNG, then resets every env
    self.env.stagger()

  def train_iteration(self) -> None:
    progress = self.iteration / max(self.cfg.impact_ramp_iterations, 1)
    self.env.impact_progress = progress
    body, torso, wrist = M.impact_weights(self.cfg, progress)
    self._record(
      {"reward_weights/body_impact": body, "reward_weights/torso_impact": torso}
      | {"reward_weights/wrist_impact": wrist}
      | {"starts/joystick_fraction": self.env.starts.source.float().mean()}
    )
    super().train_iteration()

  def policy_state(self) -> dict:
    return super().policy_state() | {"stage": "rlft-safe-fall", "task_dim": M.TASK_DIM}

  # --- evaluation ------------------------------------------------------------
  def _set_damping(self, env: SafeFallEnv) -> None:
    """G1 damping mode: zero position gain, keep each actuator's (randomized)
    damping. Overwritten by the next reset's physics randomization."""
    m, c = env.env.sim.model, env.ctrl[None]
    e = torch.arange(env.num_envs, device=self.device)[:, None]
    m.actuator_gainprm[e, c, 0] = 0.0
    m.actuator_biasprm[e, c, 1] = 0.0

  @torch.no_grad()
  def _push_eval(self, prefix: str, mode: str) -> dict[str, float]:
    cfg, env = self.cfg, self.eval_env
    devices = [torch.device(self.device)] if self.device.startswith("cuda") else []
    with torch.random.fork_rng(devices=devices):
      torch.manual_seed(cfg.eval_seed)
      gen = torch.Generator(device=self.device).manual_seed(cfg.eval_seed + 2)
      env.impact_progress = 1.0  # always scored with the final impact weights
      env.starts.assignment = self.eval_assignment
      try:
        env.reset()
      finally:
        env.starts.assignment = None
      if mode == "damping":
        self._set_damping(env)
      n = env.num_envs
      alive = torch.ones(n, dtype=torch.bool, device=self.device)
      peak = {k: torch.zeros(n, device=self.device) for k in self.peak_metrics}
      tail = round(cfg.eval_lying_s * POLICY_HZ)
      settled = {k: torch.zeros(n, device=self.device) for k in self.settled_metrics}
      totals: dict[str, torch.Tensor] = {}
      toks = []
      for step in range(cfg.eval_steps):
        inp = env.inputs()
        if mode == "damping":
          action = torch.zeros(n, env.joints.num, device=self.device)
          kl = entropy = torch.zeros(n, device=self.device)
        else:
          action, tokens, _, entropy, kl = self.act(inp, gen, base=mode == "base")
          toks.append(tokens[alive])
        out = env.step(action)
        reward = self.step_reward(out)
        info, w = out["info"], alive.float()
        for k, (key, scale) in self.peak_metrics.items():
          peak[k] = torch.maximum(peak[k], info[key] * scale * w)
        if step >= cfg.eval_steps - tail:
          for k, key in self.settled_metrics.items():
            settled[k] += info[key] * w / tail
        values = info | {"reward/task": reward, "policy/kl_base_sum": kl}
        values["policy/entropy_sum"] = entropy
        for k, v in values.items():
          totals[k] = totals.get(k, 0.0) + (v * w).sum()
        totals["_w"] = totals.get("_w", 0.0) + w.sum()
        alive &= ~out["terminated"]
    wsum = totals.pop("_w")
    metrics = {f"{prefix}/{k}": float(v / wsum) for k, v in totals.items()}
    metrics |= {f"{prefix}/peak_{k}": float(v.mean()) for k, v in peak.items()}
    metrics |= {f"{prefix}/settled_{k}": float(v.mean()) for k, v in settled.items()}
    metrics[f"{prefix}/survival_rate"] = float(alive.float().mean())
    cond = self.eval_condition.to(self.device)
    for i, (label, _, _) in enumerate(self.conditions):
      sel = cond == i
      metrics[f"{prefix}_push/{label}_peak_floor_force_kn"] = float(
        peak["floor_force_kn"][sel].mean()
      )
      for k in self.push_settled:
        metrics[f"{prefix}_push/{label}_settled_{k}"] = float(settled[k][sel].mean())
    if toks:
      t = torch.cat(toks)
      metrics |= code_stats(P.tokens_to_codes(t), t, f"{prefix}_codes")
    return metrics

  @torch.no_grad()
  def evaluate(self, base: bool = False) -> tuple[dict[str, float], dict, dict]:
    """Seeded push evaluation in the separate environment; ``base`` also
    scores damping mode. The training environment, RNG streams and
    parameters are fingerprinted around it."""
    before = self.fingerprint()
    if base:
      metrics = self._push_eval("eval_base", "base") | self._push_eval("eval_damping", "damping")
    else:
      metrics = self._push_eval("eval", "adapted")
    after = self.fingerprint()
    p = "eval_base" if base else "eval"
    metrics[f"{p}/training_state_preserved"] = float(before == after)
    metrics[f"{p}/frozen_unchanged"] = float(self.frozen_digest() == self.frozen_at_start)
    return metrics, before, after
