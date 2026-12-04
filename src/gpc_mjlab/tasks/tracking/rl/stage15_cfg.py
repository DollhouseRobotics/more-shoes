"""Stage 1.5 acquisition/consolidation configuration.

Extends ``Stage1Cfg``: every Stage 1 loop setting (environments, replay, model
and actor batches, horizon, critic fitting, action noise, UTD, clipping,
discount, evaluation and checkpoint cadence) keeps its Stage 1 meaning and
default. Fields below are Stage 1.5 additions. ER marks Extreme-RGMT settings
selected by the specification; Choice marks engineering choices recorded in
docs/stage15-implementation.md; Required marks uncalibrated scientific
settings without a default, which a run must set explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass

from gpc_mjlab.tasks.tracking.rl.stage1_cfg import Stage1Cfg

# Stage 1 fields that define the tracker, critic or reward contract. They must
# equal the initializing Stage 1 checkpoint's values.
CONTRACT_FIELDS = (
  "action_clip",
  "value_horizon_frames",
  "gamma",
  "lam",
  "episode_seconds",
  "reference_offsets",
  "reward_scale",
  "reward_anchor",
  "contact_weight",
)


@dataclass
class Stage15Cfg(Stage1Cfg):
  # --- Specification (ER Stage II organization, spec Stage 1.5) ---
  acquisition_fraction: float = 0.8  # real envs on challenging clips; rest consolidate
  push_share: float = 0.0  # no push episodes in Stage 1.5 (Stage 1 default 0.2)
  # --- Required, uncalibrated: lambda_con in L_acq + lambda_con L_con ---
  consolidation_weight: float | None = None
  # --- Engineering choices ---
  consolidation_batch: int = 1024  # mastered replay histories per actor update
  refinement_lr: float | None = None  # None: continue Stage 1's cosine schedule
  reset_optimizers: bool = False  # False: carry Stage 1 Adam moments
  eval_clips_per_group: int = 64  # per (split, role) group, one rollout each
  examples_per_role: int = 4  # Miniverse switcher references per role

  def __post_init__(self) -> None:
    if not 0.0 < self.acquisition_fraction < 1.0:
      raise ValueError("acquisition_fraction must lie strictly between 0 and 1")

  def role_envs(self) -> tuple[int, int]:
    """(acquisition, consolidation) real environments.

    Acquisition receives ``floor(fraction * num_envs + 1/2)`` (round half up),
    clamped so each role keeps at least one environment: 4096 -> 3277 / 819.
    """
    n_acq = int(self.acquisition_fraction * self.num_envs + 0.5)
    n_acq = min(max(n_acq, 1), self.num_envs - 1)
    if self.num_envs < 2:
      raise ValueError("Stage 1.5 needs at least one environment per role")
    return n_acq, self.num_envs - n_acq

  def require_scientific_settings(self) -> None:
    if self.consolidation_weight is None:
      raise ValueError(
        "consolidation_weight is required: no calibrated value exists yet. "
        "Set it explicitly (--set consolidation_weight=<value>) and record why."
      )
    if self.consolidation_weight < 0:
      raise ValueError("consolidation_weight must be non-negative")
