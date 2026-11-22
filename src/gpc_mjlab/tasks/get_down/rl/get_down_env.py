"""Get-down collection: the Safe-Fall environment with the pelvis-height
reward added and the AMP transition of every step.

The Safe-Fall reward is evaluated with ``GetDownCfg``, whose posture weights
are zero, so it contributes the impact, action-rate and joint-limit terms.
``step`` also returns ``amp``, the (pre-step, post-step) AMP frames of the
same episode; the discriminator and its style reward belong to the trainer.
"""

from __future__ import annotations

import torch

from gpc_mjlab.rl.cuda_graph import CudaGraphed
from gpc_mjlab.tasks.get_down import mdp as GD
from gpc_mjlab.tasks.safe_fall.rl.safe_fall_env import SafeFallEnv


class GetDownEnv(SafeFallEnv):
  def __init__(self, cfg, num_envs, device, seed, library, bank, joints=None):
    super().__init__(cfg, num_envs, device, seed, library, bank, joints)
    self.amp_kin = GD.build_amp_kinematics(device)
    self.batch_amp_kin = CudaGraphed(self.amp_kin)  # full-batch step calls
    self.amp_prev = torch.zeros(num_envs, GD.AMP_FRAME_DIM, device=device)

  def reset(self, ids: torch.Tensor | None = None) -> None:
    if ids is None:
      ids = torch.arange(self.num_envs, device=self.device)
    super().reset(ids)
    if len(ids):
      s = self.state()[ids]
      self.amp_prev[ids] = GD.amp_frame(self.amp_kin(s, velocities=False), s)

  def step(self, action: torch.Tensor) -> dict:
    out = super().step(action)
    s = self.state()
    body = self.batch_amp_kin(s, velocities=False)
    frame = GD.amp_frame(body, s)
    # A diverged env (terminated) keeps its last finite frame.
    frame = torch.where(torch.isfinite(frame).all(-1, keepdim=True), frame, self.amp_prev)
    out["amp"] = torch.cat((self.amp_prev, frame), -1)
    self.amp_prev = frame
    info = out["info"]
    up = GD.chest_up(body)
    pelvis = GD.pelvis_height_reward(info["real/pelvis_height_m"], up, self.cfg)
    info["task/chest_up"] = up
    out["reward"] = out["reward"] + pelvis
    info["reward/pelvis_height"] = pelvis
    info["task/on_back"] = GD.torso_on_back(body, self.cfg).float()
    info["task/pelvis_down_speed_mps"] = (-s[:, 9]).clamp_min(0).nan_to_num()
    return out

  def fingerprint_tensors(self) -> dict[str, torch.Tensor]:
    return super().fingerprint_tensors() | {"amp_prev": self.amp_prev}
