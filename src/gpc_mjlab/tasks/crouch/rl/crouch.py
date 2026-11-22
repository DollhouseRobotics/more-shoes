"""Crouch CoLA RLFT: the shared categorical PPO on the frozen Stage 2 prior.

Collection, GAE, PPO, KL regularization, evaluation with preservation
fingerprints and native state are ``ColaTrainer``'s. This module supplies the
crouch environment, its widths and the end-of-evaluation metrics: success is
being alive, not fallen and within ``success_height_error`` of both height
targets after 8 s from the standing reset. Heading change and planar drift
from the reset pose measure the stay-in-place terms.
"""

from __future__ import annotations

import math

import torch

from gpc_mjlab.tasks.crouch.rl.crouch_env import PRIVILEGED_DIM, TASK_DIM, CrouchEnv
from gpc_mjlab.tasks.steering.rl.cola import ColaTrainer


class CrouchTrainer(ColaTrainer):
  task_dim = TASK_DIM
  privileged_dim = PRIVILEGED_DIM

  def make_env(self, num_envs: int, seed: int, evaluation: bool) -> CrouchEnv:
    return CrouchEnv(self.cfg, num_envs, self.device, seed, self.joints)

  def final_metrics(self, alive: torch.Tensor, info: dict) -> dict[str, float]:
    tol = self.cfg.success_height_error
    pelvis, torso = info["task/pelvis_error_m"], info["task/torso_error_m"]
    success = alive & (info["task/fallen"] == 0) & (pelvis < tol) & (torso < tol)
    alive_f = alive.float()
    n = alive_f.sum().clamp_min(1)
    return {
      "success_rate": float(success.float().mean()),
      "final_pelvis_height_m": float((info["task/pelvis_height_m"] * alive_f).sum() / n),
      "final_torso_height_m": float((info["task/torso_height_m"] * alive_f).sum() / n),
      "final_pelvis_error_m": float((pelvis * alive_f).sum() / n),
      "final_torso_error_m": float((torso * alive_f).sum() / n),
      "final_heading_change_deg": math.degrees(
        float((info["task/heading_change_rad"] * alive_f).sum() / n)
      ),
      "final_drift_m": float((info["task/drift_m"] * alive_f).sum() / n),
    }
