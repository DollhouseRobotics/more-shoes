"""CoLA RLFT configuration.

``RlftCfg`` holds the adapter, PPO and run settings shared by every CoLA task;
``ColaCfg`` adds joystick steering. Values marked Source are the G1 gpc
steering settings (``SteeringConfig``, single-GPU recipe) adopted by the
owner's decision (spec "Joystick RLFT"); values marked Choice are ours,
recorded in docs/rlft-implementation.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class RlftCfg:
  # --- Source: adapter and PPO ---------------------------------------------
  rank: int = 32
  alpha: float = 64.0
  kl_beta: float = 0.1
  num_envs: int = 4096
  rollout_steps: int = 32
  minibatch_size: int = 4096
  mini_epochs: int = 2
  gamma: float = 0.99
  gae_lambda: float = 0.95
  clip_ratio: float = 0.2
  entropy_coefficient: float = 0.0
  actor_lr: float = 1e-4
  critic_lr: float = 1e-4
  gradient_clip: float = 25.0
  target_update_kl: float = 0.02  # actor updates stop after a minibatch above 1.5x
  critic_width: int = 1024
  critic_layers: int = 4
  target_transitions: int = 500_000_000  # source budget; --iterations is the run budget
  eval_interval: int = 100
  eval_envs: int = 128
  eval_steps: int = 400
  # --- Choices --------------------------------------------------------------
  action_clip: float = 5.0  # the frozen decoder's Stage 1 clip
  checkpoint_interval: int = 100  # resume state + exported, published policy
  numbered_interval: int = 500  # retained native policy files
  seed: int = 1729
  eval_seed: int = 99173
  flush_seconds: float = 20.0
  tf32: bool = True  # transformer matmuls in rollout and PPO alike; decoder/sim FP32
  export_workers: int = 1  # one export (~1 CPU min) per checkpoint interval

  def validate(self) -> None:
    if (self.num_envs * self.rollout_steps) % self.minibatch_size:
      raise ValueError("rollout must split into whole PPO minibatches")

  @classmethod
  def from_dict(cls, d: dict):
    return cls(**d)

  def to_dict(self) -> dict:
    return asdict(self)


@dataclass
class ColaCfg(RlftCfg):
  # --- Source: commands ---------------------------------------------------
  speed_min: float = 0.2
  speed_max: float = 1.5
  stop_probability: float = 0.1
  command_min_steps: int = 100
  command_max_steps: int = 250
  facing_change_probability: float = 0.5
  # --- Source: reward -------------------------------------------------------
  facing_width: float = 1.0
  direction_width: float = 1.0
  speed_sigma: float = 0.5
  near_zero_speed: float = 0.1
  facing_weight: float = 1.0
  direction_weight: float = 1.0
  speed_weight: float = 1.0
  action_rate_weight: float = -0.1
  joint_limit_weight: float = -10.0
  contact_weight: float = -0.1
  contact_threshold_n: float = 1.0
  # --- Source: episodes -----------------------------------------------------
  episode_steps: int = 1000  # 20 s
  fallen_height: float = 0.45  # pelvis height
  fallen_uprightness: float = 0.6
  fallen_grace_steps: int = 150
  joint_limit_terminate_rad: float = 1.0  # beyond the physical range
  reset_joint_noise: float = 0.02
