"""Extended standing-in-shoes and sim-to-real stress evaluation in native MuJoCo.

Measures both Stage 1 (plain Tracker) and Stage 1b (AdaptedTracker) policies
with zero state-estimation observations across:
  - Normal standing pose stability (clean & noisy sensor noise) under bare,
    named sneakers, held-out high-drop/thick-sole shoes, soft contact (solref),
    action latency (1-2 ticks), +5 kg payload, and compound real-sneaker stress.
  - Seeded tracking windows under bare, sneakers, held-out shoes, mid-episode
    external pushes, and compound stress, including adaptation transient curves.
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch

from super_adapter.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from super_adapter.asset_zoo.robots.dollhouse_g1.shoes import (
  Shoe,
  apply_shoe,
  profile_gauntlet_shoes,
)
from super_adapter.rl.adapter import tracker_history_len
from super_adapter.tasks.tracking.mdp import jitter as J
from super_adapter.tasks.tracking.mdp import observations as O
from super_adapter.tasks.tracking.mdp import rewards as R
from super_adapter.tasks.tracking.mdp.motion_library import POLICY_HZ, MotionLibrary
from super_adapter.tasks.tracking.tracking_env_cfg import DECIMATION


@dataclass(frozen=True)
class StressCondition:
  name: str
  shoe: Shoe = dataclasses.field(default_factory=Shoe)
  action_delay: int = 0
  payload_kg: float = 0.0
  push_step: int = -1
  push_vel_xy: tuple[float, float] = (0.0, 0.0)
  friction_scale: float = 1.0
  gain_scale: float = 1.0


def default_stress_conditions() -> list[StressCondition]:
  """Curated standing + tracking stress suite targeting real sneaker deployment."""
  light = Shoe("light_sneaker", 0.015, 0.004, 0.015, 0.005, 0.005, 0.25, 0.9, 0.025)
  running = Shoe("running_sneaker", 0.030, 0.010, 0.025, 0.010, 0.010, 0.35, 1.0, 0.030)
  chunky = Shoe("chunky_sneaker", 0.040, 0.012, 0.040, 0.020, 0.015, 0.60, 1.1, 0.040)
  drop12 = Shoe("drop_12mm", drop_m=0.012)
  drop16 = Shoe("drop_16mm", drop_m=0.016)
  sole50 = Shoe("sole_50mm", sole_m=0.050)
  soft06 = Shoe("solref_0.06s", solref_timeconst=0.06)
  soft10 = Shoe("solref_0.10s", solref_timeconst=0.10)
  compound_shoe = Shoe("compound_shoe", 0.035, 0.012, 0.030, 0.015, 0.012, 0.45, 0.85, 0.060)
  # Shortened-forefoot (rocker / toe-spring proxy) sneakers. ``rocker_t20_d16`` matches the
  # g1-2 sneaker logs of 2026-12-04 in native sim (steady ankle target/torque and stepping
  # bursts); see docs/world-adapter-shoe-ablations.md.
  rocker_t20_d16 = Shoe("rocker_t20_d16", 0.030, 0.016, -0.020, 0.010, 0.010, 0.40, 1.0, 0.030)
  rocker_t20_d10 = Shoe("rocker_t20_d10", 0.030, 0.010, -0.020, 0.010, 0.010, 0.40, 1.0, 0.030)
  rocker_t45_d10 = Shoe("rocker_t45_d10", 0.030, 0.010, -0.045, 0.010, 0.010, 0.40, 1.0, 0.030)
  return [
    StressCondition("bare"),
    StressCondition("light_sneaker", shoe=light),
    StressCondition("running_sneaker", shoe=running),
    StressCondition("chunky_sneaker", shoe=chunky),
    StressCondition("drop_12mm", shoe=drop12),
    StressCondition("drop_16mm_ood", shoe=drop16),
    StressCondition("sole_50mm_ood", shoe=sole50),
    StressCondition("solref_0.06s", shoe=soft06),
    StressCondition("solref_0.10s_ood", shoe=soft10),
    StressCondition("delay_1tick", shoe=running, action_delay=1),
    StressCondition("delay_2tick_ood", shoe=running, action_delay=2),
    StressCondition("payload_5kg", shoe=running, payload_kg=5.0),
    StressCondition(
      "compound_sneaker",
      shoe=compound_shoe,
      action_delay=1,
      payload_kg=3.0,
      gain_scale=0.88,
      friction_scale=1.3,
    ),
    StressCondition(
      "push_0.6ms_sneaker",
      shoe=running,
      push_step=100,
      push_vel_xy=(0.6, 0.0),
    ),
    StressCondition("rocker_t20_d10_delay1", shoe=rocker_t20_d10, action_delay=1),
    StressCondition("rocker_t20_d16_delay1_hw", shoe=rocker_t20_d16, action_delay=1),
    StressCondition("rocker_t45_d10_delay1_ood", shoe=rocker_t45_d10, action_delay=1),
    # Profile shoes (rocker, toe spring, heel bevel, soft sole), 1-tick delay as on g1-2.
    *(
      StressCondition(f"profile_{s.name}_delay1", shoe=s, action_delay=1)
      for s in profile_gauntlet_shoes()
    ),
  ]


def compile_stress_model(robot_xml: Path, cond: StressCondition) -> mujoco.MjModel:
  spec = mujoco.MjSpec.from_file(str(robot_xml))
  local = (robot_xml.parent / spec.meshdir).resolve()
  complete = all((local / m.file).is_file() for m in spec.meshes)
  spec.meshdir = str(local if complete else G1.mjcf_path().parent / "assets")
  apply_shoe(spec, cond.shoe)
  if cond.payload_kg != 0.0:
    torso = spec.body("torso_link")
    m0 = float(torso.mass)
    torso.mass = m0 + cond.payload_kg
    torso.inertia = np.asarray(torso.inertia, dtype=np.float64) * ((m0 + cond.payload_kg) / m0)
  spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.0, 0.0, 0.05])
  model = spec.compile()
  if cond.gain_scale != 1.0:
    model.actuator_gainprm[:, 0] *= cond.gain_scale
    model.actuator_biasprm[:, 1] *= cond.gain_scale
    model.actuator_biasprm[:, 2] *= cond.gain_scale
  if cond.friction_scale != 1.0:
    model.dof_frictionloss[6:] *= cond.friction_scale
    model.dof_damping[6:] *= cond.friction_scale
  return model


@torch.no_grad()
def standing_stress(
  robot_xml: Path,
  poses: list[dict],
  tracker,
  kin_torso,
  action_clip: float,
  cond: StressCondition,
  noisy: bool = True,
  seconds: float = 10.0,
  seed: int = 0,
  lift_encoder_ref: bool = False,
) -> dict:
  """Hold quiet upright poses under ``cond`` and measure falls, drift, and jitter."""
  model = compile_stress_model(robot_xml, cond)
  data = mujoco.MjData(model)
  names = G1.ACTION_JOINT_NAMES
  jq = [int(model.jnt_qposadr[model.joint(n).id]) for n in names]
  jv = [int(model.jnt_dofadr[model.joint(n).id]) for n in names]
  feet = [model.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
  default_q = torch.tensor([G1.DEFAULT_JOINT_POS[n] for n in names])
  scale = torch.tensor([G1.ACTION_SCALE[n] for n in names])
  j = O.tracker_joints(tracker)
  hlen = tracker_history_len(tracker)
  noise_scale = O.noise_scale("cpu", j)
  gen = torch.Generator().manual_seed(seed)
  tracker = copy.deepcopy(tracker).cpu().eval()
  kin_torso = copy.deepcopy(kin_torso).cpu()
  steps = round(seconds * POLICY_HZ)
  targets = torch.zeros(steps, len(poses), len(names))
  alive = torch.zeros(steps, len(poses), dtype=torch.bool)
  rows = []
  raise_z = cond.shoe.ankle_raise_m

  def state() -> torch.Tensor:
    s = np.concatenate((data.qpos[0:7], data.qvel[0:6], data.qpos[jq], data.qvel[jv]))
    return torch.from_numpy(s.astype(np.float32))[None]

  for p, pose in enumerate(poses):
    q = np.asarray(pose["qpos"], np.float64)
    ref = torch.zeros(1, 67)
    ref[0, 0:7] = torch.from_numpy(q[0:7]).float()
    ref[0, 13:40] = torch.from_numpy(q[7:34]).float()
    ref_enc = ref.clone()
    if lift_encoder_ref:
      ref_enc[0, 2] += raise_z
    ref_fail = ref.clone()
    ref_fail[0, 2] += raise_z
    future_enc = ref_enc[:, None].expand(1, O.FUTURE, 67)
    mujoco.mj_resetData(model, data)
    data.qpos[0:7], data.qpos[jq] = q[0:7], q[7:34]
    data.qpos[2] += raise_z
    mujoco.mj_forward(model, data)
    feet0 = data.xpos[feet, :2].copy()
    prev, hist, errs, fell = torch.zeros(1, j.num), None, [], -1
    queue = [torch.zeros(1, j.num) for _ in range(cond.action_delay + 1)]
    for i in range(steps):
      s = state()
      obs = O.actor_observation(s, prev, torch.zeros(1, len(names)), default_q, j)
      if noisy:
        obs = obs + (2.0 * torch.rand(obs.shape, generator=gen) - 1.0) * noise_scale
      hist = obs.repeat(1, hlen) if hist is None else torch.cat((hist[:, j.obs_dim :], obs), -1)
      a = tracker(O.encoder_features(kin_torso, s, ref_enc, future_enc, j), hist)
      a = a.clamp(-action_clip, action_clip)
      queue = [a, *queue[:-1]]
      applied = queue[cond.action_delay]
      targets[i, p] = default_q + scale * j.expand(applied)[0]
      alive[i, p] = True
      if cond.push_step == i:
        data.qvel[0] += cond.push_vel_xy[0]
        data.qvel[1] += cond.push_vel_xy[1]
      data.ctrl[:] = targets[i, p].numpy()
      for _ in range(DECIMATION):
        mujoco.mj_step(model, data)
      s1 = state()
      if i >= J.SETTLE_STEPS:
        errs.append(float((s1[0, 13:40] - ref[0, 13:40]).square().mean().sqrt()))
      prev = a
      if bool(R.physical_failure(s1, ref_fail)[0]):
        fell = i + 1
        break
    rows.append(
      dict(
        clip=pose["clip"],
        fell_at_step=fell,
        pelvis_xy_drift_m=float(np.linalg.norm(data.qpos[0:2] - q[0:2])),
        foot_xy_displacement_m=float(np.linalg.norm(data.xpos[feet, :2] - feet0, axis=1).max()),
        joint_pos_rmse_rad=float(np.mean(errs)) if errs else None,
      )
    )
  live = alive[1:] & alive[:-1]
  live[: J.SETTLE_STEPS] = False
  sums = J.target_rate_sums(targets, live, POLICY_HZ)
  rates = J.target_rate_metrics(sums, names, "")
  return dict(
    condition=cond.name,
    noisy=noisy,
    fall_fraction=float(np.mean([r["fell_at_step"] >= 0 for r in rows])),
    pelvis_xy_drift_m=float(np.mean([r["pelvis_xy_drift_m"] for r in rows])),
    pelvis_xy_drift_max_m=float(np.max([r["pelvis_xy_drift_m"] for r in rows])),
    foot_xy_displacement_max_m=float(np.max([r["foot_xy_displacement_m"] for r in rows])),
    target_rate_fast_rms_rad_s=float(rates.get("target_rate_fast_rms_rad_s", 0.0)),
    poses=rows,
  )


@torch.no_grad()
def tracking_stress(
  robot_xml: Path,
  lib: MotionLibrary,
  windows: list[tuple[str, int, int]],
  tracker,
  kin,
  kin_torso,
  action_clip: float,
  cond: StressCondition,
  reference_offsets: tuple[int, ...] = O.DEFAULT_REFERENCE_OFFSETS,
  lift_encoder_ref: bool = False,
) -> dict:
  """Track ``windows`` under ``cond`` and record reward, errors, and adaptation transient."""
  model = compile_stress_model(robot_xml, cond)
  names = G1.ACTION_JOINT_NAMES
  jq = [int(model.jnt_qposadr[model.joint(n).id]) for n in names]
  jv = [int(model.jnt_dofadr[model.joint(n).id]) for n in names]
  act = [model.actuator(f"{n}_actuator").id for n in names]
  soft = model.jnt_range[[model.joint(n).id for n in names]]
  mid, half = soft.mean(1), 0.45 * (soft[:, 1] - soft[:, 0])
  soft_lo, soft_hi = torch.tensor(mid - half).float(), torch.tensor(mid + half).float()
  default_q = torch.tensor([G1.DEFAULT_JOINT_POS[n] for n in names])
  scale = torch.tensor([G1.ACTION_SCALE[n] for n in names])
  j = O.tracker_joints(tracker)
  hlen = tracker_history_len(tracker)
  tracker = copy.deepcopy(tracker).cpu().eval()
  index = {c["name"]: i for i, c in enumerate(lib.clips)}
  n = len(windows)
  clip = torch.tensor([index[w[0]] for w in windows])
  start = torch.tensor([w[1] for w in windows])
  steps = torch.tensor([w[2] for w in windows])
  raise_z = cond.shoe.ankle_raise_m
  datas = [mujoco.MjData(model) for _ in range(n)]

  def raised(s: torch.Tensor) -> torch.Tensor:
    out = s.clone()
    out[..., 2] += raise_z
    return out

  ref0 = raised(lib.state(clip, start).float())
  for d, r in zip(datas, ref0, strict=True):
    d.qpos[0:7], d.qvel[0:6] = r[0:7].numpy(), r[7:13].numpy()
    d.qpos[jq], d.qvel[jv] = r[13:40].numpy(), r[40:67].numpy()
    mujoco.mj_forward(model, d)

  def state() -> torch.Tensor:
    s = [np.concatenate((d.qpos[0:7], d.qvel[0:6], d.qpos[jq], d.qvel[jv])) for d in datas]
    return torch.from_numpy(np.stack(s).astype(np.float32))

  T = int(steps.max())
  alive = torch.ones(n, dtype=torch.bool)
  failed_at = torch.full((n,), -1)
  live_steps = torch.zeros(n)
  sum_rew = torch.zeros(n)
  sum_err = torch.zeros(n)
  err_by_step = np.zeros(T, dtype=np.float64)
  cnt_by_step = np.zeros(T, dtype=np.float64)
  latent_delta_by_step = np.zeros(T, dtype=np.float64)
  prev_e = None
  prev, hist = torch.zeros(n, j.num), None
  queue = [torch.zeros(n, j.num) for _ in range(cond.action_delay + 1)]
  offs = torch.tensor(O.validate_reference_offsets(reference_offsets))
  has_phi = hasattr(tracker, "encode_history")
  for i in range(T):
    live = alive & (i < steps)
    if not live.any():
      break
    s = state()
    obs = O.actor_observation(s, prev, torch.zeros(n, len(names)), default_q, j)
    hist = obs.repeat(1, hlen) if hist is None else torch.cat((hist[:, j.obs_dim :], obs), -1)
    f = start + i
    ref_now = lib.state(clip, f).float()
    fut = lib.state(clip[:, None], f[:, None] + offs).float()
    if lift_encoder_ref:
      ref_now, fut = raised(ref_now), raised(fut)
    if has_phi:
      e_now = tracker.encode_history(hist)
      if prev_e is not None:
        latent_delta_by_step[i] = float((e_now - prev_e).norm(dim=-1)[live].mean())
      prev_e = e_now
    a = tracker(O.encoder_features(kin_torso, s, ref_now, fut, j), hist).clamp(
      -action_clip, action_clip
    )
    queue = [a, *queue[:-1]]
    applied = queue[cond.action_delay]
    target = default_q + scale * j.expand(applied)
    for w_idx in torch.nonzero(live)[:, 0].tolist():
      d = datas[w_idx]
      if cond.push_step == i:
        d.qvel[0] += cond.push_vel_xy[0]
        d.qvel[1] += cond.push_vel_xy[1]
      d.ctrl[act] = target[w_idx].numpy()
      for _ in range(DECIMATION):
        mujoco.mj_step(model, d)
    s1 = state()
    ref1 = raised(lib.state(clip, f + 1).float())
    terms = R.tracking_reward(kin(s1), kin(ref1), a, prev, s1[:, 13:40], soft_lo, soft_hi)
    m = live.float()
    sum_rew += terms["total"] * m
    sum_err += terms["err_body_pos_m"] * m
    err_by_step[i] = float(terms["err_body_pos_m"][live].mean())
    cnt_by_step[i] = float(live.sum())
    live_steps += m
    fail = R.physical_failure(s1, ref1)[0] & live
    failed_at = torch.where(fail, torch.full_like(failed_at, i + 1), failed_at)
    alive &= ~fail
    prev = a
  k = live_steps.clamp_min(1)
  # Bin transient curve into 0.2 s (10-step) windows over first 4 s.
  bins = []
  for b0 in range(0, min(T, 200), 10):
    sl = slice(b0, min(b0 + 10, T))
    ok = cnt_by_step[sl] > 0
    if ok.any():
      bins.append(
        dict(
          t_s=round(b0 / POLICY_HZ, 2),
          body_err_mm=float(1000.0 * err_by_step[sl][ok].mean()),
          latent_delta=float(latent_delta_by_step[sl][ok].mean()),
        )
      )
  return dict(
    condition=cond.name,
    windows=n,
    success_rate=float((failed_at < 0).float().mean()),
    normalized_reward=float((sum_rew / k).mean() / R.MAX_REWARD),
    err_body_pos_mm=float(1000.0 * (sum_err / k).mean()),
    transient=bins,
  )
