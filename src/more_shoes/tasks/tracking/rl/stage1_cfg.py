"""Stage 1 tracker-training configuration.

Values marked SM are SuperMimic Table A.5 / spec settings; values marked
Choice are engineering choices recorded in docs/stage1-implementation.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

# Stage 1b world-adapter fields that super-adapter stored in every config.json;
# tracker runs from there are loaded without them (Stage1Cfg.from_stored).
LEGACY_ADAPTER_FIELDS = (
  "adapter_type",
  "base_checkpoint",
  "adapter_history",
  "adapter_latent_dim",
  "adapter_rank",
  "adapter_alpha",
  "adapter_lr",
  "wm_mode",
  "detach_adapter_latent",
  "id_model_window",
  "id_model_batches",
  "id_model_batch_size",
  "id_model_widths",
)
TUPLE_FIELDS = ("actor_betas", "example_clips", "reference_offsets", "fixed_joints")


@dataclass
class Stage1Cfg:
  # --- Specification (SM Table A.5 and accepted decisions) ---
  num_envs: int = 4096  # per GPU
  replay_capacity: int = 1000  # steps per env, FIFO
  initial_fill_steps: int = 64  # collection-only vector steps, no model-only warm-up
  model_window: int = 8
  model_batches: int = 10
  model_batch_size: int = 2048
  actor_batch: int = 4096
  horizon: int = 32
  critic_epochs: int = 5
  critic_minibatches: int = 4
  action_noise_std: float = 0.1
  utd: float = 0.4  # iterations per vector step -> 2 and 3 steps alternately
  lr: float = 4e-4  # CQ base rate; actor initially uses 4x this rate
  lr_floor_ratio: float = 0.03
  lr_decay_iterations: int = 250_000
  actor_betas: tuple[float, float] = (0.9, 0.95)
  grad_clip_norm: float = 1.0
  actor_grad_clip_value: float = 0.1
  gamma: float = 0.99
  lam: float = 0.95
  max_iterations: int = 320_000
  episode_seconds: float = 10.0
  # --- Policy representation (SM Table A.4; replaces gpc-mjlab's 16x7 FSQ) ---
  # Continuous motion-encoder latent z = tanh(enc(g)), 32-D in SuperMimic. No
  # quantization and no latent regularization (SM specifies none for motion
  # tracking). The spec's "Policy representation" section records the sources.
  latent_dim: int = 32
  # --- Engineering choices ---
  action_clip: float = 5.0  # normalized units, collection and imagination alike
  value_horizon_frames: int = 500  # critic clip-remaining feature saturation
  sampler_alpha: float = 0.25
  eval_interval: int = 500  # iterations (250 before the 2026-11-07 throughput work)
  eval_envs: int = 512  # half held-out validation clips, half training clips
  eval_steps: int = 500
  eval_manifest: str = ""  # optional locked list of {name, start_frame}
  eval_nominal: bool = False  # paired clean/nominal suite, in addition to randomized
  checkpoint_interval: int = 1000  # policy checkpoints, each published to Miniverse
  resume_interval: int = 1000  # native resumable state, overwritten in place (was 250)
  log_interval: int = 10
  flush_seconds: float = 20.0  # unused since miniverse-sdk 0.9; stored configs still name it
  compile: bool = True  # torch.compile the imagined step (CPU smoke runs may disable)
  # Replay each model update and each actor+critic update from one CUDA graph
  # (needs compile and CUDA; same calculation without per-kernel host launches).
  cuda_graphs: bool = True
  bf16: bool = True  # bf16 autocast for the decoder and dynamics MLPs inside training updates
  export_workers: int = 2  # background checkpoint export/check processes; 0 exports inline
  seed: int = 1
  eval_seed: int = 12345
  example_clips: tuple[str, ...] = field(default_factory=tuple)  # Miniverse switcher
  # --- Shoe and dynamics randomization (our adaptation; docs/stage1-spec.md) ---
  shoe_probability: float = 0.0  # training resets wearing random shoes (events.py)
  shoe_context: bool = False  # append shoe parameters to world-model and critic context
  shoe_solref: bool = False  # randomize foot contact time constant [0.02, 0.08] s on shod resets
  # Per-key [lo, hi] overrides of shoes.RANGES for training shoes, e.g. {"toe_m": [-0.045, 0.04]}.
  # Negative toe_m shortens the flat sole ahead of the ankle (rocker / toe-spring proxy).
  # Context normalization keeps shoes.RANGES bounds, so overridden values extrapolate.
  shoe_ranges: dict = field(default_factory=dict)
  # Profile shoes (shoes.profile_segments): rocker apex/toe spring, heel bevel and a soft
  # sole sampled from shoes.PROFILE_RANGES; four more shoe context entries. shoe_ranges
  # then overrides PROFILE_RANGES.
  shoe_profile: bool = False
  actuator_friction: bool = False  # randomize joint dof_frictionloss and dof_damping [0.5, 2.0]x
  action_delay_max: int = 0  # per-episode uniform action latency in [0, action_delay_max] ticks
  push_interval_s: float = 0.0  # mean seconds between random XY pelvis velocity kicks (0 = off)
  push_vel_max: float = 0.0  # max XY pelvis push velocity m/s
  nominal_physics: bool = False  # clean-sim training without dynamics randomization
  sensor_noise: bool = True  # disable for noiseless clean-sim ablation
  reset_perturbation: bool = True
  lift_encoder_ref: bool = False  # lift encoder reference Z by shoe ankle_raise_m (ablation Z1/Z2)
  # --- Durable Hugging Face resume uploads (saving-training-artifacts) ---
  hf_repo: str = ""  # private model repo, e.g. dollhouserobotics/more-shoes (not created)
  hf_branch: str = ""  # run/<run-id> branch (auto-derived from run_dir name if empty)
  # Fine-tune start: a resumable state without replay. Context-input weights it
  # lacks start at zero, normalizers are kept and replay refills by collection.
  init_from: str = ""
  # Joints removed from the learned models (owner, 2026-11-21: the 25-DoF
  # policy leaves out head_pan_joint and head_tilt_joint; O.PolicyJoints). The
  # policy interface has only the controlled joints; its actions expand to 27
  # PD targets with fixed joints at the default pose. The corpus must be
  # prepared with the same joints zeroed (--zero-joints).
  fixed_joints: tuple[str, ...] = ()
  # --- Accepted CQ recipe (owner, 2026-11-18) ---
  reference_offsets: tuple[int, ...] = tuple(range(0, 46, 5))
  reward_scale: float = 0.02
  reward_anchor: int = 0  # pelvis; encoder alignment stays torso
  contact_weight: float = 0.25  # imagination only, before reward_scale
  policy_ema_decay: float = 0.995
  actor_lr_multiplier: float = 4.0
  actor_lr_trigger: float = 0.75
  actor_lr_decay_steps: int = 300
  actor_lr_decay_by: int = 1400
  recent_failure_share: float = 0.30
  probe_share: float = 0.15
  probe_start: int = 1000
  probe_every: int = 125
  # --- Push recovery (our adaptation; spec "Push-recovery episodes", mdp/push.py) ---
  # The slide-only recipe (2026-12-04). 0 disables push episodes; the world
  # model, critic and replay then keep their CQ widths.
  push_share: float = 0.2  # final share of training resets that are push episodes
  push_share_start: float = 0.05
  push_share_ramp: int = 3000  # iterations from push_share_start to push_share
  push_force_min: float = 50.0
  push_force_start: float = 100.0  # initial curriculum maximum, N
  push_force_max: float = 250.0
  push_force_step: float = 25.0
  push_success_gate: float = 0.8
  push_curriculum_episodes: int = 200  # push endings near the top force per decision
  push_window_steps: int = 75  # re-anchoring continues 1.5 s after the push ends
  push_slide_weight: float = 1.2  # push episodes, before reward_scale (tracking max 5/step)
  push_track_slide_weight: float = 0.5  # normal tracking episodes

  def steps_for_iteration(self, iteration: int) -> int:
    return int((iteration + 1) / self.utd + 1e-9) - int(iteration / self.utd + 1e-9)

  def lr_at(self, iteration: int, base: float | None = None) -> float:
    import math

    base = self.lr if base is None else base
    floor = self.lr_floor_ratio * base
    x = min(iteration, self.lr_decay_iterations) / self.lr_decay_iterations
    return floor + (base - floor) * 0.5 * (1 + math.cos(math.pi * x))

  def push_weights(self):
    from more_shoes.tasks.tracking.mdp.push import PushWeights

    return PushWeights(
      window_steps=self.push_window_steps,
      slide_push=self.push_slide_weight,
      slide_track=self.push_track_slide_weight,
    )

  def to_dict(self) -> dict:
    return asdict(self)

  @classmethod
  def from_stored(cls, stored: dict) -> Stage1Cfg:
    """A run directory's ``config.json``. Runs from before push episodes trained
    without them. Tracker configs written by super-adapter carry the removed
    Stage 1b fields, which are dropped; a world-adapter config is refused."""
    stored = dict(stored)
    stored.setdefault("push_share", 0.0)
    if stored.get("adapter_type"):
      raise ValueError(
        f"config is a Stage 1b {stored['adapter_type']!r} world-adapter run; "
        "use DollhouseRobotics/super-adapter"
      )
    for key in LEGACY_ADAPTER_FIELDS:
      stored.pop(key, None)
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(stored) - known)
    if unknown:
      raise ValueError(f"unknown Stage1Cfg fields {unknown}")
    for key in TUPLE_FIELDS:
      if key in stored:
        stored[key] = tuple(stored[key])
    return cls(**stored)
