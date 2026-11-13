"""Get-down CoLA RLFT configuration (owner request 2026-11-09).

A Safe-Fall CoLA variant: the same starts, task input, episodes, KL weight,
PPO, impact terms and regularizers (``SafeFallCfg``), with the Table 4
posture terms replaced by an AMP style reward against a smooth reference
clip of getting down onto the back and a pelvis-height reward. Our choices,
recorded in docs/get-down-implementation.md.
"""

from __future__ import annotations

from dataclasses import dataclass

from gpc_mjlab.tasks.safe_fall.rl.safe_fall_cfg import SafeFallCfg

# bones-floor "spread_out_R_001" takes (stand, squat, sit, roll onto the back, lie spread
# out) in the prepared corpus that get down smoothly: A432 (1.36 m/s peak downward pelvis
# speed) and A431_M (tips back with the legs kicking up) are left out.
REFERENCE_CLIPS = (
  "spread_out_R_001__A428_M",
  "spread_out_R_001__A429",
  "spread_out_R_001__A429_M",
  "spread_out_R_001__A430",
  "spread_out_R_001__A430_M",
)


@dataclass
class GetDownCfg(SafeFallCfg):
  # --- Safe-Fall posture terms off; impacts, action rate, joint limits kept --
  horizontal_weight: float = 0.0
  low_weight: float = 0.0
  precision_weight: float = 0.0
  stillness_weight: float = 0.0
  arms_weight: float = 0.0
  # --- Pelvis height ----------------------------------------------------------
  pelvis_weight: float = 0.5
  pelvis_low: float = 0.10  # reference lying pelvis height (m)
  pelvis_stand: float = 0.78  # frozen-prior standing pelvis height (m)
  # --- AMP style reward ---------------------------------------------------------
  amp_weight: float = 1.0
  reference_clips: tuple[str, ...] = REFERENCE_CLIPS
  reference_tail_s: float = 1.5  # dropped before each clip leaves lying on its back
  disc_hidden: tuple[int, ...] = (1024, 512)
  disc_lr: float = 1e-4
  disc_weight_decay: float = 1e-4
  disc_minibatch: int = 4096
  disc_epochs: int = 1
  disc_grad_penalty: float = 10.0  # AMP paper value
  disc_logit_reg: float = 0.05
  disc_replay: int = 1_048_576  # recent policy transitions (8 rollouts) the discriminator samples
  # --- Episodes and evaluation -------------------------------------------------
  episode_steps: int = 400  # 8 s: the reference takes about 3 s to lie down
  eval_steps: int = 400
