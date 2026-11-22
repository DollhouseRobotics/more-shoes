"""MJLab crouch collection: the joystick steering environment without commands.

Same scene, standing reset with uniform yaw, Stage 1 sensing/history and
physical randomization, regularizers, fallen-grace termination and 20 s
timeout as ``SteeringEnv``. The adapter's task input is a constant 1 (there
is no user command); the reward pulls the pelvis and torso heights to their
crouch targets and penalizes turning and planar motion. Training and
evaluation use separate instances.
"""

from __future__ import annotations

import torch
from mjlab.utils.nan_guard import NanGuard

from gpc_mjlab.rl.cuda_graph import CudaGraphed
from gpc_mjlab.tasks.crouch import mdp as C
from gpc_mjlab.tasks.crouch.rl.crouch_cfg import CrouchCfg
from gpc_mjlab.tasks.steering import mdp as M
from gpc_mjlab.tasks.steering.rl.cola_env import SteeringEnv
from gpc_mjlab.tasks.tracking.mdp import observations as O
from gpc_mjlab.tasks.tracking.mdp.kinematics import quat_rotate
from gpc_mjlab.tasks.tracking.mdp.motion_library import POLICY_HZ

TASK_DIM = 1  # constant task input
# Local planar and vertical velocity, pelvis and torso heights, fallen fraction, episode clock.
PRIVILEGED_DIM = 7


class CrouchEnv(SteeringEnv):
  def __init__(
    self,
    cfg: CrouchCfg,
    num_envs: int,
    device: str,
    seed: int,
    joints: O.PolicyJoints | None = None,
  ):
    super().__init__(cfg, num_envs, device, seed, joints=joints)
    self.commands = None  # no commands
    self.gen = torch.Generator(device=device).manual_seed(seed)  # unused; native-state contract
    self.torso_height = CudaGraphed(C.TorsoHeight().to(device))  # full-batch calls only
    self.task = torch.ones(num_envs, TASK_DIM, device=device)
    # Heading and planar position at reset, for the heading-change and drift metrics.
    self.start_yaw = torch.zeros(num_envs, device=device)
    self.start_xy = torch.zeros(num_envs, 2, device=device)

  @property
  def rng(self) -> torch.Generator:
    return self.gen

  def reset(self, ids: torch.Tensor | None = None) -> None:
    if ids is None:
      ids = torch.arange(self.num_envs, device=self.device)
    if len(ids) == 0:
      return
    self.env.reset(env_ids=ids)
    s = self.state()[ids]
    zero = torch.zeros(len(ids), self.joints.num, device=self.device)
    self.history[ids] = self._frame(s, zero, ids)[:, None].expand(-1, O.HISTORY, -1)
    self.prev_action[ids] = 0.0
    self.ep_len[ids] = 0
    self.ep_return[ids] = 0.0
    self.fallen_steps[ids] = 0
    self.episode[ids] = torch.arange(len(ids), device=self.device) + self.next_episode_id
    self.next_episode_id += len(ids)
    self.start_yaw[ids] = M.yaw_wxyz(s[:, 3:7])
    self.start_xy[ids] = s[:, 0:2]

  def inputs(self) -> dict[str, torch.Tensor]:
    s = self.state()
    yaw = M.yaw_wxyz(s[:, 3:7])
    privileged = torch.cat(
      (
        M.rotate_xy(s[:, 7:9], -yaw),
        s[:, 9:10],
        s[:, 2:3],
        self.torso_height(s)[:, None],
        self.fallen_steps[:, None] / self.cfg.fallen_grace_steps,
        self.ep_len[:, None] / self.cfg.episode_steps,
      ),
      -1,
    )
    return dict(
      obs=self.history[:, -1],
      history=self.history.reshape(self.num_envs, -1),
      command=self.task,
      clean=self._frame(s, self.prev_action, noisy=False),
      privileged=privileged,
    )

  def step(self, action: torch.Tensor) -> dict:
    cfg = self.cfg
    s = self.state()
    tree_action = torch.empty_like(action)
    tree_action[:, self.a2t] = action
    self.env.step(tree_action)
    s_next = self.state()
    diverged = NanGuard.detect_nans(self.env.sim.data) | ~torch.isfinite(s_next).all(-1)
    if diverged.any():
      print(f"[sim] non-finite state in {int(diverged.sum())} env(s)", flush=True)
      s_next = torch.where(diverged[:, None], s, s_next)
    q = s_next[:, 13:40]
    pelvis = s_next[:, 2]
    torso = self.torso_height(s_next)
    force = self.contact.data.force.norm(dim=-1)
    contacts = (force > cfg.contact_threshold_n).float().sum(-1)
    rate = (action - self.prev_action) * self.joints.select(self.scale)  # target change (rad)
    # qvel's free-joint angular velocity is in the pelvis frame; its linear velocity is world.
    yaw_rate = quat_rotate(s_next[:, 3:7], s_next[:, 10:13])[:, 2]
    planar = s_next[:, 7:9]
    reward, terms = C.crouch_reward(
      pelvis, torso, rate, q, self.soft_lo, self.soft_hi, contacts, yaw_rate, planar, cfg
    )
    turn = M.yaw_wxyz(s_next[:, 3:7]) - self.start_yaw
    turn = torch.atan2(turn.sin(), turn.cos())
    fallen = (pelvis < cfg.fallen_height) | (
      M.uprightness_wxyz(s_next[:, 3:7]) < cfg.fallen_uprightness
    )
    self.fallen_steps = torch.where(fallen, self.fallen_steps + 1, 0)
    lim = cfg.joint_limit_terminate_rad
    beyond = ((q < self.hard_lo - lim) | (q > self.hard_hi + lim)).any(-1)
    terminated = (self.fallen_steps >= cfg.fallen_grace_steps) | beyond | diverged
    self.ep_len += 1
    self.ep_return += reward
    timeout = self.ep_len >= cfg.episode_steps
    done = terminated | timeout
    act_force = self.env.sim.data.actuator_force[:, self.ctrl]
    limit = self.env.sim.model.actuator_forcerange[:, self.ctrl, 1]
    if limit.dim() == 1:
      limit = limit[None]
    info = {f"reward/{k}": v for k, v in terms.items()} | {
      "task/pelvis_height_m": pelvis,
      "task/torso_height_m": torso,
      "task/pelvis_error_m": (pelvis - cfg.pelvis_target).abs(),
      "task/torso_error_m": (torso - cfg.torso_target).abs(),
      "task/fallen": fallen.float(),
      "task/terminated": terminated.float(),
      "task/nonfoot_contacts": contacts,
      "task/target_rate_rad_per_s": rate.norm(dim=-1) * POLICY_HZ,
      "task/planar_speed_mps": planar.norm(dim=-1),
      "task/yaw_rate_radps": yaw_rate.abs(),
      "task/heading_change_rad": turn.abs(),
      "task/drift_m": (s_next[:, 0:2] - self.start_xy).norm(dim=-1),
      "real/actuator_saturation": (act_force.abs() >= 0.99 * limit).float().mean(-1),
      "real/action_abs_mean": action.abs().mean(-1),
    }
    self.history = torch.cat((self.history[:, 1:], self._frame(s_next, action)[:, None]), 1)
    self.prev_action = action.clone()
    nefc = self.env.sim.data.nefc
    return dict(
      reward=reward,
      terminated=terminated,
      timeout=timeout & ~terminated,
      done=done,
      info=info,
      max_nefc=nefc.max(),
      nefc_overflow=(nefc >= self.njmax).float().mean(),
    )

  def fingerprint_tensors(self) -> dict[str, torch.Tensor]:
    sim = self.env.sim
    return {
      "qpos": sim.data.qpos,
      "qvel": sim.data.qvel,
      "ctrl": sim.data.ctrl,
      "dr_fields": torch.cat(
        [getattr(sim.model, f).reshape(self.num_envs, -1) for f in self.phys.model_fields[:8]], -1
      ),
      "context": self.phys.context,
      "history": self.history,
      "prev_action": self.prev_action,
      "start_pose": torch.cat((self.start_yaw[:, None], self.start_xy), -1),
      "env_rng": self.gen.get_state(),
      "counters": torch.stack(
        (
          self.ep_len.float(),
          self.ep_return,
          self.fallen_steps.float(),
          self.episode.float(),
        )
      ),
      "mjlab_episode_length": self.env.episode_length_buf,
    }
