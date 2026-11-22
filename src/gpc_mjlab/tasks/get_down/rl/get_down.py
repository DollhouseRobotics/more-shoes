"""Get-down CoLA RLFT: Safe-Fall training with an AMP style reward.

The environment, starts, impact ramp, push evaluation, collection, PPO and
native state are ``SafeFallTrainer``'s. This module adds the AMP
discriminator (``rl.amp``) on the reference clips' consecutive-frame
transitions: its style reward, ``amp_weight * max(0, 1 - 0.25 (D - 1)^2)``,
is added to every step's task reward with the discriminator of the
collecting iteration. After each PPO update the rollout's policy transitions
enter a replay buffer of recent ones, and the discriminator trains on draws
from that buffer against reference transitions.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from gpc_mjlab.rl.amp import AmpDiscriminator
from gpc_mjlab.tasks.get_down import mdp as GD
from gpc_mjlab.tasks.get_down.rl.get_down_cfg import GetDownCfg
from gpc_mjlab.tasks.get_down.rl.get_down_env import GetDownEnv
from gpc_mjlab.tasks.safe_fall.rl.safe_fall import SafeFallTrainer
from gpc_mjlab.tasks.tracking.mdp.motion_library import MotionLibrary
from gpc_mjlab.tasks.tracking.rl.stage2 import tensor_digest


class GetDownTrainer(SafeFallTrainer):
  peak_metrics = SafeFallTrainer.peak_metrics | {
    "pelvis_down_speed_mps": ("task/pelvis_down_speed_mps", 1.0)
  }
  settled_metrics = SafeFallTrainer.settled_metrics | {
    "on_back_rate": "task/on_back",
    "pelvis_height_m": "real/pelvis_height_m",
  }
  push_settled = ("lying_rate", "on_back_rate")

  def __init__(
    self,
    cfg: GetDownCfg,
    prior_path: Path,
    motions: Path,
    starts: Path,
    device: str,
    evaluate: bool = True,
  ):
    super().__init__(cfg, prior_path, motions, starts, device, evaluate)
    reference = MotionLibrary(motions, device, clip_names=list(cfg.reference_clips))
    self.reference_info = {
      "clips": [
        {k: c[k] for k in ("name", "dataset", "frames", "offset")} for c in reference.clips
      ],
      "tail_s": cfg.reference_tail_s,
    }
    self.expert, ends = GD.reference_transitions(
      reference, cfg.reference_tail_s, self.env.amp_kin, cfg
    )
    self.reference_info |= {
      "end_s": ends,
      "transitions": len(self.expert),
      "digest": tensor_digest([self.expert]),
    }
    self.disc = AmpDiscriminator(GD.AMP_DIM, tuple(cfg.disc_hidden)).to(device)
    self.disc.norm.update(self.expert)
    self.disc_opt = torch.optim.AdamW(
      self.disc.parameters(), lr=cfg.disc_lr, weight_decay=cfg.disc_weight_decay
    )
    self.disc_gen = torch.Generator(device=device).manual_seed(cfg.seed + 5)
    self.disc_steps = 0
    # Ring buffer of recent policy transitions; the discriminator draws its
    # policy samples from it rather than from the latest rollout alone.
    self.replay = torch.zeros(cfg.disc_replay, GD.AMP_DIM, device=device)
    self.replay_count = self.replay_next = 0
    self.amp_rows: list[torch.Tensor] | None = None

  def make_env(self, num_envs: int, seed: int, evaluation: bool) -> GetDownEnv:
    return GetDownEnv(
      self.cfg, num_envs, self.device, seed, self.library, self.bank_states, self.joints
    )

  def step_reward(self, out: dict) -> torch.Tensor:
    style = self.cfg.amp_weight * self.disc.style_reward(out["amp"])
    if self.amp_rows is not None:
      self.amp_rows.append(out["amp"])
    out["info"]["reward/amp_style"] = style
    return out["reward"] + style

  def collect(self) -> dict[str, torch.Tensor]:
    self.amp_rows = []
    try:
      batch = super().collect()
      batch["amp"] = torch.cat(self.amp_rows)
    finally:
      self.amp_rows = None
    return batch

  def optimize(self, batch: dict[str, torch.Tensor]) -> None:
    super().optimize(batch)
    self.update_discriminator(batch["amp"])

  def _expert_batch(self, n: int) -> torch.Tensor:
    ids = torch.randint(0, len(self.expert), (n,), device=self.device, generator=self.disc_gen)
    return self.expert[ids]

  def _store(self, policy: torch.Tensor) -> None:
    n, size = len(policy), len(self.replay)
    ids = (torch.arange(n, device=self.device) + self.replay_next) % size
    self.replay[ids] = policy
    self.replay_next = (self.replay_next + n) % size
    self.replay_count = min(self.replay_count + n, size)

  def update_discriminator(self, policy: torch.Tensor) -> None:
    cfg, disc = self.cfg, self.disc
    disc.norm.update(torch.cat((policy, self._expert_batch(len(policy)))))
    self._store(policy)
    rows = []
    disc.train()
    for _ in range(cfg.disc_epochs):
      for _ in range(-(-len(policy) // cfg.disc_minibatch)):
        ids = torch.randint(
          0, self.replay_count, (cfg.disc_minibatch,), device=self.device, generator=self.disc_gen
        )
        loss, stats = disc.loss(
          self.replay[ids],
          self._expert_batch(cfg.disc_minibatch),
          cfg.disc_grad_penalty,
          cfg.disc_logit_reg,
        )
        self.disc_opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(disc.parameters(), cfg.gradient_clip)
        self.disc_opt.step()
        self.disc_steps += 1
        rows.append(stats | {"disc/loss": loss.detach(), "disc/grad_norm": gn.detach()})
    disc.eval()
    for k in rows[0]:
      self._record({k: torch.stack([r[k] for r in rows]).float().mean()})
    with torch.no_grad():
      expert_reward = disc.style_reward(self._expert_batch(cfg.disc_minibatch)).mean()
    self._record({"disc/expert_style_reward": expert_reward})

  def pop_stats(self) -> dict[str, float]:
    out = super().pop_stats()
    out["progress/disc_steps"] = float(self.disc_steps)
    return out

  # --- evaluation and native state -------------------------------------------
  def fingerprint(self) -> dict[str, str]:
    out = super().fingerprint()
    out["discriminator"] = tensor_digest(self.disc.state_dict().values())
    out["disc_gen"] = tensor_digest([self.disc_gen.get_state()])
    out["replay"] = tensor_digest([self.replay[: self.replay_count]])
    out["replay_pointers"] = f"{self.replay_count}/{self.replay_next}"
    return out

  def policy_state(self) -> dict:
    return super().policy_state() | {"stage": "rlft-get-down", "reference": self.reference_info}

  def resumable_state(self) -> dict:
    return super().resumable_state() | {
      "discriminator": self.disc.state_dict(),
      "disc_opt": self.disc_opt.state_dict(),
      "disc_gen": self.disc_gen.get_state(),
      "disc_steps": self.disc_steps,
      "replay": self.replay[: self.replay_count].cpu(),
      "replay_next": self.replay_next,
    }

  def load_resumable(self, state: dict) -> None:
    if state["reference"]["digest"] != self.reference_info["digest"]:
      raise ValueError("resume state was trained on different reference transitions")
    self.disc.load_state_dict(state["discriminator"])
    self.disc_opt.load_state_dict(state["disc_opt"])
    self.disc_gen.set_state(state["disc_gen"].cpu())
    self.disc_steps = state["disc_steps"]
    replay = state["replay"]
    self.replay_count, self.replay_next = len(replay), state["replay_next"]
    self.replay[: self.replay_count] = replay.to(self.device)
    super().load_resumable(state)
