"""Motion command and SuperMimic return-based reset sampler."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from mjlab.managers import CommandTerm, CommandTermCfg

from gpc_mjlab.tasks.tracking.mdp import kinematics as K
from gpc_mjlab.tasks.tracking.mdp.motion_library import MotionLibrary

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv


class ReturnSampler:
  """SuperMimic Appendix D.1 bin sampler.

  Engineering choices (unpublished in SM): a bin estimate is the normalized
  discounted return of episodes that started in it, divided by the largest
  return attainable over that episode's available horizon; estimates start at
  0 (unvisited bins count as hardest) and update by EMA with rate ``alpha``.
  The historical component accumulates the current-difficulty probabilities
  over updates.
  """

  def __init__(
    self,
    num_bins: int,
    device: str,
    alpha: float = 0.25,
    temperature: float = 25.0,
    mix: tuple[float, float, float] = (0.5, 0.4, 0.1),
  ):
    self.estimate = torch.zeros(num_bins, device=device)
    self.visits = torch.zeros(num_bins, device=device)
    self.history = torch.zeros(num_bins, device=device)
    self.alpha, self.temperature, self.mix = alpha, temperature, mix
    self.device = device

  def current(self) -> torch.Tensor:
    return torch.softmax(-self.temperature * self.estimate, 0)

  def accumulate_history(self) -> None:
    self.history += self.current()

  def sample(self, n: int) -> torch.Tensor:
    u = torch.rand(n, device=self.device)
    uniform = torch.randint(0, self.estimate.numel(), (n,), device=self.device)
    hard = torch.multinomial(self.current(), n, replacement=True)
    hist_p = self.history if self.history.sum() > 0 else torch.ones_like(self.history)
    hist = torch.multinomial(hist_p / hist_p.sum(), n, replacement=True)
    a, b, _ = self.mix
    return torch.where(u < a, uniform, torch.where(u < a + b, hard, hist))

  def update(self, bins: torch.Tensor, normalized_return: torch.Tensor) -> None:
    if bins.numel() == 0:
      return
    total = torch.zeros_like(self.estimate).index_add_(0, bins, normalized_return)
    count = torch.zeros_like(self.estimate).index_add_(0, bins, torch.ones_like(normalized_return))
    hit = count > 0
    mean = total[hit] / count[hit]
    self.estimate[hit] = torch.where(
      self.visits[hit] > 0, (1 - self.alpha) * self.estimate[hit] + self.alpha * mean, mean
    )
    self.visits += count

  def state_dict(self) -> dict:
    return dict(estimate=self.estimate, visits=self.visits, history=self.history)

  def load_state_dict(self, state: dict) -> None:
    for k, v in state.items():
      getattr(self, k).copy_(v)


@dataclass(kw_only=True)
class MotionCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  pose_range: dict[str, tuple[float, float]] = field(default_factory=dict)
  velocity_range: dict[str, tuple[float, float]] = field(default_factory=dict)
  joint_position_range: tuple[float, float] = (0.0, 0.0)
  resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

  def build(self, env: ManagerBasedRlEnv) -> MotionCommand:
    return MotionCommand(self, env)


class MotionCommand(CommandTerm):
  """Owns per-env clip, frame clock and episode start bin.

  The library, sampler and action-order joint map are attached after
  environment construction (``attach``). On reset the term samples a start
  from the sampler (or an explicit assignment), writes the perturbed
  reference state and leaves the frame at the sampled start; per-step updates
  advance the frame by one. Clip completion and timeouts are decided by the
  trainer, which never lets a frame pass the clip end.
  """

  cfg: MotionCommandCfg

  def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    self.clip = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.frame = torch.zeros_like(self.clip)
    self.start_bin = torch.full_like(self.clip, -1)
    self.start_frame = torch.zeros_like(self.clip)
    self.library: MotionLibrary | None = None
    self.sampler: ReturnSampler | None = None
    self.assignment: tuple[torch.Tensor, torch.Tensor] | None = None
    self.action_to_tree: torch.Tensor | None = None
    self.start_lift: torch.Tensor | None = None  # per-env shoe ankle raise (events.py)

  def attach(
    self, library: MotionLibrary, sampler: ReturnSampler | None, action_to_tree: torch.Tensor
  ) -> None:
    self.library, self.sampler, self.action_to_tree = library, sampler, action_to_tree

  @property
  def command(self) -> torch.Tensor:
    return self.frame[:, None].float()

  def _update_metrics(self) -> None:
    pass

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    if env_ids is None:
      self.frame += 1

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if self.library is None:
      return  # startup reset before the library is attached
    lib = self.library
    n = len(env_ids)
    if self.assignment is not None:
      clip, frame = self.assignment[0][env_ids], self.assignment[1][env_ids]
      bins = torch.full_like(clip, -1)
    else:
      assert self.sampler is not None
      bins = self.sampler.sample(n)
      clip, frame = lib.sample_start(bins)
    self.clip[env_ids], self.frame[env_ids] = clip, frame
    self.start_bin[env_ids], self.start_frame[env_ids] = bins, frame
    ref = lib.state(clip, frame)
    if self.start_lift is not None:  # physics events, shoes included, ran before this
      ref[:, 2] += self.start_lift[env_ids]
    write_start_state(
      self.robot,
      self._env.scene.env_origins,
      env_ids,
      ref,
      self.cfg.pose_range,
      self.cfg.velocity_range,
      self.cfg.joint_position_range,
      self.action_to_tree,
    )


def write_start_state(
  robot: Entity,
  env_origins: torch.Tensor,
  env_ids: torch.Tensor,
  ref: torch.Tensor,
  pose_range: dict[str, tuple[float, float]],
  velocity_range: dict[str, tuple[float, float]],
  joint_position_range: tuple[float, float],
  action_to_tree: torch.Tensor,
) -> None:
  """Write env-local generalized states ``ref`` (N, 67), perturbed by uniform
  root pose, root velocity (world linear, world angular) and joint offsets,
  with joints clamped to their limits."""
  n, device = len(env_ids), ref.device

  def ranges(spec, keys):
    r = torch.tensor([spec.get(k, (0.0, 0.0)) for k in keys], device=device)
    return r[:, 0] + torch.rand(n, len(keys), device=device) * (r[:, 1] - r[:, 0])

  keys = ("x", "y", "z", "roll", "pitch", "yaw")
  dp = ranges(pose_range, keys)
  dv = ranges(velocity_range, keys)
  pos = ref[:, 0:3] + dp[:, :3] + env_origins[env_ids]
  roll, pitch, yaw = dp[:, 3], dp[:, 4], dp[:, 5]
  delta = K.quat_mul(
    K.quat_from_rotvec(torch.stack((torch.zeros_like(yaw),) * 2 + (yaw,), -1)),
    K.quat_mul(
      K.quat_from_rotvec(
        torch.stack((torch.zeros_like(pitch), pitch, torch.zeros_like(pitch)), -1)
      ),
      K.quat_from_rotvec(torch.stack((roll, torch.zeros_like(roll), torch.zeros_like(roll)), -1)),
    ),
  )
  quat = K.normalize(K.quat_mul(delta, ref[:, 3:7]))
  lin = ref[:, 7:10] + dv[:, :3]
  ang_w = K.quat_rotate(ref[:, 3:7], ref[:, 10:13]) + dv[:, 3:]
  joint = ref[:, 13:40] + torch.empty_like(ref[:, 13:40]).uniform_(*joint_position_range)
  limits = robot.data.joint_pos_limits[env_ids][:, action_to_tree]
  joint = torch.clamp(joint, limits[..., 0], limits[..., 1])
  q_tree = torch.empty_like(joint)
  v_tree = torch.empty_like(joint)
  q_tree[:, action_to_tree] = joint
  v_tree[:, action_to_tree] = ref[:, 40:67]
  robot.write_joint_state_to_sim(q_tree, v_tree, env_ids=env_ids)
  robot.write_root_state_to_sim(torch.cat((pos, quat, lin, ang_w), -1), env_ids=env_ids)
  robot.reset(env_ids=env_ids)


RESET_POSE_RANGE = {
  "x": (-0.05, 0.05),
  "y": (-0.05, 0.05),
  "z": (-0.01, 0.01),
  "roll": (-0.1, 0.1),
  "pitch": (-0.1, 0.1),
  "yaw": (-0.2, 0.2),
}
RESET_VELOCITY_RANGE = {
  "x": (-0.5, 0.5),
  "y": (-0.5, 0.5),
  "z": (-0.2, 0.2),
  "roll": (-0.52, 0.52),
  "pitch": (-0.52, 0.52),
  "yaw": (-0.78, 0.78),
}


def max_discounted_return(
  steps: torch.Tensor, gamma: float, max_reward: float = 5.0
) -> torch.Tensor:
  return max_reward * (1 - gamma ** steps.float()) / (1 - gamma)
