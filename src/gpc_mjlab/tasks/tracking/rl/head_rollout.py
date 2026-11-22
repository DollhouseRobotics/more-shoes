"""Closed-loop 25-DoF tracker rollouts in native MuJoCo with the neck fixed or
driven by the head model.

Like ``contact_quality.rollout`` (training embodiment and ground plane,
nominal physics, clean observations, no stop at a SuperMimic failure), with
the 25-DoF interface: the tracker's encoder sees the reference with both neck
channels zeroed, it sees the robot state with the neck at zero and at rest,
as in training, its 25 actions expand to the 27 targets with the neck at zero,
and the robot starts from the reference state with the neck at zero. With a
``HeadGraph`` the neck actuator targets come from the head model, which reads
the measured body state and, in the code variants, the tracker's FSQ codes of
the same step; otherwise they stay zero.
"""

from __future__ import annotations

import copy

import mujoco
import numpy as np
import torch

from gpc_mjlab.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from gpc_mjlab.rl import head as H
from gpc_mjlab.rl.networks import Tracker
from gpc_mjlab.tasks.tracking.mdp import kinematics as K
from gpc_mjlab.tasks.tracking.mdp import observations as O
from gpc_mjlab.tasks.tracking.mdp import rewards as R
from gpc_mjlab.tasks.tracking.mdp.motion_library import MotionLibrary
from gpc_mjlab.tasks.tracking.rl.head_data import zero_head
from gpc_mjlab.tasks.tracking.tracking_env_cfg import DECIMATION


@torch.no_grad()
def rollout(
  model: mujoco.MjModel,
  lib: MotionLibrary,
  windows: list[tuple[str, int, int]],
  tracker: Tracker,
  kin_torso: K.Kinematics,
  action_clip: float,
  reference_offsets: tuple[int, ...],
  head: H.HeadGraph | None = None,
) -> list[dict]:
  """Per (clip, start, steps) window: robot states and intact reference states
  for frames start..start+steps, the tracker codes and neck targets of each
  step, and the first SuperMimic failure step (-1 if none)."""
  names = G1.ACTION_JOINT_NAMES
  jq = [int(model.jnt_qposadr[model.joint(n).id]) for n in names]
  jv = [int(model.jnt_dofadr[model.joint(n).id]) for n in names]
  act = [model.actuator(f"{n}_actuator").id for n in names]
  default_q = torch.tensor([G1.DEFAULT_JOINT_POS[n] for n in names])
  scale = torch.tensor([G1.ACTION_SCALE[n] for n in names])
  tracker = copy.deepcopy(tracker).cpu().eval()
  j = tracker.joints = O.tracker_joints(tracker)
  index = {c["name"]: i for i, c in enumerate(lib.clips)}
  n = len(windows)
  clip = torch.tensor([index[w[0]] for w in windows])
  start = torch.tensor([w[1] for w in windows])
  steps = [w[2] for w in windows]
  datas = [mujoco.MjData(model) for _ in range(n)]
  for d, r in zip(datas, zero_head(lib.state(clip, start).float()), strict=True):
    d.qpos[0:7], d.qvel[0:6] = r[0:7].numpy(), r[7:13].numpy()
    d.qpos[jq], d.qvel[jv] = r[13:40].numpy(), r[40:67].numpy()
    mujoco.mj_forward(model, d)

  def state() -> torch.Tensor:
    s = [np.concatenate((d.qpos[0:7], d.qvel[0:6], d.qpos[jq], d.qvel[jv])) for d in datas]
    return torch.from_numpy(np.stack(s).astype(np.float32))

  T = max(steps)
  robot = [state()]
  codes_out, neck_out = [], []
  failed_at = torch.full((n,), -1)
  prev, hist = torch.zeros(n, j.num), None
  offs = torch.tensor(O.validate_reference_offsets(reference_offsets))
  if head is not None:
    head_past = torch.zeros(n, (head.span - 1) * H.FRAME_DIM)
    head_filter = torch.cat((robot[0][:, 38:40], robot[0][:, 38:40]), -1)
  for i in range(T):
    s = robot[-1]
    seen = zero_head(s)
    obs = O.actor_observation(seen, prev, torch.zeros(n, len(names)), default_q, j)
    hist = obs.repeat(1, O.HISTORY) if hist is None else torch.cat((hist[:, j.obs_dim :], obs), -1)
    f = start + i
    ref_now = zero_head(lib.state(clip, f).float())
    fut = zero_head(lib.state(clip[:, None], f[:, None] + offs).float())
    latent, codes, _ = tracker.encode(O.encoder_features(kin_torso, seen, ref_now, fut, j))
    a = tracker.decode(latent, hist).clamp(-action_clip, action_clip)
    target = default_q + scale * j.expand(a)
    if head is not None:
      reset = torch.full((n, 1), float(i == 0))
      extra = (codes.float(),) if head.model.codes else ()
      neck, _, buffer, head_filter = head(s, head_past, *extra, head_filter, reset)
      head_past = buffer[:, H.FRAME_DIM :]
      target[:, H.HEAD] = neck
    codes_out.append(codes.to(torch.int8))
    neck_out.append(target[:, H.HEAD].clone())
    for w, d in enumerate(datas):
      if i < steps[w]:
        d.ctrl[act] = target[w].numpy()
        for _ in range(DECIMATION):
          mujoco.mj_step(model, d)
    s1 = state()
    robot.append(s1)
    live = torch.tensor([i < st for st in steps])
    fail = R.physical_failure(s1, lib.state(clip, f + 1).float())[0] & live & (failed_at < 0)
    failed_at = torch.where(fail, torch.full_like(failed_at, i + 1), failed_at)
    prev = a
  states = torch.stack(robot, 1).numpy()
  codes_all = torch.stack(codes_out, 1).numpy()
  neck_all = torch.stack(neck_out, 1).numpy()
  out = []
  for w, (name, s0, st) in enumerate(windows):
    frames = torch.arange(s0, s0 + st + 1)
    ref = lib.state(torch.full_like(frames, index[name]), frames).float().numpy()
    out.append(
      dict(
        clip=name,
        start=s0,
        steps=st,
        failed_at_step=int(failed_at[w]),
        robot=states[w, : st + 1],
        ref=ref,
        codes=codes_all[w, :st],
        neck=neck_all[w, :st],
      )
    )
  return out
