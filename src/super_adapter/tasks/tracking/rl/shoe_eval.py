"""Zero-shot evaluation of a Stage 1 tracker wearing parametric shoes.

Native MuJoCo on the run's exported embodiment (the export closed-loop check
shows the training-code tracker equals the published ONNX controller there),
with the training ground plane and nominal physics: no randomization except
the shoe. For every shoe the same seeded reference windows are tracked from
the reference start state, raised by the shoe's ankle raise, with clean
observations and the training-code inference path.

The tracker sees the unchanged reference, as it would on hardware. Rewards
and the SuperMimic failure check use the reference raised by the shoe's ankle
raise, so a sole does not count as a tracking error by itself; the reward
against the unraised reference is reported as well.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from super_adapter.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from super_adapter.asset_zoo.robots.dollhouse_g1.shoes import Shoe, apply_shoe
from super_adapter.rl.adapter import build_tracker_from_state, tracker_history_len
from super_adapter.rl.networks import Tracker
from super_adapter.tasks.tracking.mdp import jitter as J
from super_adapter.tasks.tracking.mdp import kinematics as K
from super_adapter.tasks.tracking.mdp import observations as O
from super_adapter.tasks.tracking.mdp import rewards as R
from super_adapter.tasks.tracking.mdp.motion_library import POLICY_HZ, MotionLibrary
from super_adapter.tasks.tracking.tracking_env_cfg import DECIMATION


def shoe_xml(robot_xml: Path, shoe: Shoe, out: Path) -> Path:
  """Write the embodiment fitted with ``shoe``. Meshes resolve from the
  embodiment's ``assets`` directory when it holds all of them, else from the
  pinned robot package (visual only: density 0, no contact)."""
  spec = mujoco.MjSpec.from_file(str(robot_xml))
  local = (robot_xml.parent / spec.meshdir).resolve()
  complete = all((local / m.file).is_file() for m in spec.meshes)
  spec.meshdir = str(local if complete else G1.mjcf_path().parent / "assets")
  apply_shoe(spec, shoe)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(spec.to_xml())
  return out


def evaluation_windows(
  lib_dir: Path, per_category: int, seconds: float, seed: int
) -> list[tuple[str, int, int]]:
  """Seeded (clip, start frame, steps): ``per_category`` clips per category,
  one uniformly placed window of up to ``seconds`` each."""
  clips = json.loads((Path(lib_dir) / "clips.json").read_text())
  rng = np.random.default_rng(seed)
  steps = round(seconds * POLICY_HZ)
  out = []
  for cat in sorted({c["category"] for c in clips}):
    names = sorted(c["name"] for c in clips if c["category"] == cat and c["frames"] > POLICY_HZ)
    frames = {c["name"]: c["frames"] for c in clips}
    for name in rng.choice(names, min(per_category, len(names)), replace=False):
      last = frames[name] - 1
      start = int(rng.integers(0, max(last - steps, 0) + 1))
      out.append((str(name), start, min(steps, last - start)))
  return out


@torch.no_grad()
def track_windows(
  xml: Path,
  shoe: Shoe,
  lib: MotionLibrary,
  windows: list[tuple[str, int, int]],
  tracker: Tracker,
  kin: K.Kinematics,
  kin_torso: K.Kinematics,
  action_clip: float,
  reference_offsets: tuple[int, ...] = O.DEFAULT_REFERENCE_OFFSETS,
) -> list[dict]:
  spec = mujoco.MjSpec.from_file(str(xml))
  spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.0, 0.0, 0.05])
  model = spec.compile()
  names = G1.ACTION_JOINT_NAMES
  jq = [int(model.jnt_qposadr[model.joint(n).id]) for n in names]
  jv = [int(model.jnt_dofadr[model.joint(n).id]) for n in names]
  act = [model.actuator(f"{n}_actuator").id for n in names]
  force_lim = model.actuator_forcerange[act, 1]
  soft = model.jnt_range[[model.joint(n).id for n in names]]
  mid, half = soft.mean(1), 0.45 * (soft[:, 1] - soft[:, 0])
  soft_lo, soft_hi = torch.tensor(mid - half).float(), torch.tensor(mid + half).float()
  default_q = torch.tensor([G1.DEFAULT_JOINT_POS[n] for n in names])
  scale = torch.tensor([G1.ACTION_SCALE[n] for n in names])
  j = O.tracker_joints(tracker)
  tracker = copy.deepcopy(tracker).cpu().eval()
  index = {c["name"]: i for i, c in enumerate(lib.clips)}
  n = len(windows)
  clip = torch.tensor([index[w[0]] for w in windows])
  start = torch.tensor([w[1] for w in windows])
  steps = torch.tensor([w[2] for w in windows])
  raise_z = shoe.ankle_raise_m
  datas = [mujoco.MjData(model) for _ in range(n)]

  def raised(s: torch.Tensor) -> torch.Tensor:
    s = s.clone()
    s[..., 2] += raise_z
    return s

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
  keys = (
    "total",
    "raw_total",
    "err_body_pos_m",
    "err_body_ori_rad",
    "err_anchor_pos_m",
    "joint_rmse_rad",
    "action_clip",
    "torque_saturation",
  )
  sums = {k: torch.zeros(n) for k in keys}
  targets = torch.zeros(T, n, len(names))
  valid = torch.zeros(T, n, dtype=torch.bool)
  prev, hist = torch.zeros(n, j.num), None
  hlen = tracker_history_len(tracker)
  offs = torch.tensor(O.validate_reference_offsets(reference_offsets))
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
    a = tracker(O.encoder_features(kin_torso, s, ref_now, fut, j), hist).clamp(
      -action_clip, action_clip
    )
    targets[i], valid[i] = default_q + scale * j.expand(a), live
    sat = torch.zeros(n)
    for w in torch.nonzero(live)[:, 0].tolist():
      d = datas[w]
      d.ctrl[act] = targets[i, w].numpy()
      hits = 0
      for _ in range(DECIMATION):
        mujoco.mj_step(model, d)
        hits += int((np.abs(d.actuator_force[act]) >= 0.999 * force_lim).sum())
      sat[w] = hits / (DECIMATION * len(names))
    s1 = state()
    ref1 = lib.state(clip, f + 1).float()
    body = kin(s1)
    terms = R.tracking_reward(body, kin(raised(ref1)), a, prev, s1[:, 13:40], soft_lo, soft_hi)
    raw = R.tracking_reward(body, kin(ref1), a, prev, s1[:, 13:40], soft_lo, soft_hi)["total"]
    m = live.float()
    vals = dict(
      total=terms["total"],
      raw_total=raw,
      err_body_pos_m=terms["err_body_pos_m"],
      err_body_ori_rad=terms["err_body_ori_rad"],
      err_anchor_pos_m=terms["err_anchor_pos_m"],
      joint_rmse_rad=(s1[:, 13:40] - ref1[:, 13:40]).square().mean(-1).sqrt(),
      action_clip=(a.abs() >= action_clip).float().mean(-1),
      torque_saturation=sat,
    )
    for k in keys:
      sums[k] += vals[k] * m
    live_steps += m
    fail = R.physical_failure(s1, raised(ref1))[0] & live
    failed_at = torch.where(fail, torch.full_like(failed_at, i + 1), failed_at)
    alive &= ~fail
    prev = a
  pairs = valid[1:] & valid[:-1]
  pairs[: J.SETTLE_STEPS] = False
  rates = J.target_rate_sums(targets, pairs, POLICY_HZ)
  out = []
  for w, (name, s0, st) in enumerate(windows):
    k = max(float(live_steps[w]), 1.0)
    row = dict(clip=name, start=s0, steps=st, failed_at_step=int(failed_at[w]))
    row |= {f"mean_{key}": float(sums[key][w] / k) for key in keys}
    row |= J.target_rate_metrics({key: v[w : w + 1] for key, v in rates.items()}, names, "")
    out.append(row)
  return out


_WORKER: dict = {}
CHUNK = 16


def _init_worker(
  motions: Path,
  windows: list,
  tracker_state: dict,
  action_clip: float,
  reference_offsets: tuple[int, ...],
  controlled_joints: tuple[str, ...] = G1.ACTION_JOINT_NAMES,
  cfg_dict: dict | None = None,
) -> None:
  from super_adapter.tasks.tracking.rl.stage1 import build_kinematics

  torch.set_num_threads(1)
  cfg_stub = (
    cfg_dict
    if cfg_dict is not None
    else {"fixed_joints": [n for n in G1.ACTION_JOINT_NAMES if n not in controlled_joints]}
  )
  tracker = build_tracker_from_state({"cfg": cfg_stub, "tracker": tracker_state}, device="cpu")
  kin, kin_torso = build_kinematics("cpu")
  names = sorted({w[0] for w in windows})
  lib = MotionLibrary(motions, "cpu", clip_names=names)
  _WORKER.update(
    tracker=tracker.eval(),
    kin=kin,
    kin_torso=kin_torso,
    lib=lib,
    windows=windows,
    action_clip=action_clip,
    reference_offsets=reference_offsets,
    categories={c["name"]: c["category"] for c in lib.clips},
  )


def _evaluate_one(shoe: Shoe, robot_xml: Path, out_dir: Path, poses: list[dict]) -> dict:
  """Result for one shoe, saved under ``out_dir/shoes``; an existing result
  for the same shoe is reused, so an interrupted evaluation resumes."""
  from super_adapter.tasks.tracking.rl.standing import standing_check

  saved = out_dir / "shoes" / f"{shoe.name}.json"
  if saved.exists():
    result = json.loads(saved.read_text())
    if result["shoe"] == dataclasses.asdict(shoe):
      return result
  w = _WORKER
  if not w:
    raise RuntimeError("worker not initialized")
  xml = shoe_xml(robot_xml, shoe, out_dir / "embodiments" / f"{shoe.name}.xml")
  rows = []
  for i in range(0, len(w["windows"]), CHUNK):  # each MjData holds a 15 MB arena
    rows += track_windows(
      xml,
      shoe,
      w["lib"],
      w["windows"][i : i + CHUNK],
      w["tracker"],
      w["kin"],
      w["kin_torso"],
      w["action_clip"],
      w["reference_offsets"],
    )
  standing = {
    ("noisy" if noisy else "clean"): standing_check(
      xml,
      poses,
      w["tracker"],
      w["kin_torso"],
      w["action_clip"],
      noisy,
      start_raise_m=shoe.ankle_raise_m,
    )
    for noisy in (False, True)
  }
  result = dict(
    shoe=dataclasses.asdict(shoe),
    ankle_raise_m=shoe.ankle_raise_m,
    summary=summarize(rows, w["categories"]),
    standing={k: v["metrics"] for k, v in standing.items()},
    standing_poses={k: v["poses"] for k, v in standing.items()},
    windows=rows,
  )
  saved.parent.mkdir(parents=True, exist_ok=True)
  saved.write_text(json.dumps(result))
  return result


def evaluate_shoes(
  shoes: list[Shoe],
  robot_xml: Path,
  out_dir: Path,
  motions: Path,
  windows: list,
  tracker_state: dict,
  action_clip: float,
  poses: list[dict],
  workers: int,
  reference_offsets: tuple[int, ...] = O.DEFAULT_REFERENCE_OFFSETS,
  controlled_joints: tuple[str, ...] = G1.ACTION_JOINT_NAMES,
  cfg_dict: dict | None = None,
) -> list[dict]:
  """One result per shoe, in order, from ``workers`` processes (in this
  process when ``workers`` is 1; each worker needs about 1.5 GB).
  ``controlled_joints`` is the tracker's policy interface (``PolicyJoints``)."""
  import multiprocessing
  from concurrent.futures import ProcessPoolExecutor

  def report(shoe: Shoe, result: dict) -> dict:
    a = result["summary"]["all"]
    drift = result["standing"]["clean"]["standing_clean/pelvis_xy_drift_m"]
    print(
      f"{shoe.name:>16}: success {a['success_rate']:.3f} reward {a['normalized_reward']:.3f}"
      f" body {1000 * a['err_body_pos_m']:.1f} mm standing drift {drift:.3f} m",
      flush=True,
    )
    return result

  if workers <= 1:
    _init_worker(
      motions, windows, tracker_state, action_clip, reference_offsets, controlled_joints, cfg_dict
    )
    return [report(s, _evaluate_one(s, robot_xml, out_dir, poses)) for s in shoes]
  with ProcessPoolExecutor(
    workers,
    mp_context=multiprocessing.get_context("spawn"),
    initializer=_init_worker,
    initargs=(
      motions,
      windows,
      tracker_state,
      action_clip,
      reference_offsets,
      controlled_joints,
      cfg_dict,
    ),
  ) as pool:
    futures = [pool.submit(_evaluate_one, s, robot_xml, out_dir, poses) for s in shoes]
    return [report(s, f.result()) for s, f in zip(shoes, futures, strict=True)]


def summarize(rows: list[dict], categories: dict[str, str]) -> dict:
  def reduce(rs: list[dict]) -> dict:
    out = dict(
      windows=len(rs),
      success_rate=float(np.mean([r["failed_at_step"] < 0 for r in rs])),
      normalized_reward=float(np.mean([r["mean_total"] for r in rs]) / R.MAX_REWARD),
      normalized_reward_unraised_reference=float(
        np.mean([r["mean_raw_total"] for r in rs]) / R.MAX_REWARD
      ),
    )
    for key in (
      "err_body_pos_m",
      "err_body_ori_rad",
      "err_anchor_pos_m",
      "joint_rmse_rad",
      "action_clip",
      "torque_saturation",
    ):
      out[key] = float(np.mean([r[f"mean_{key}"] for r in rs]))
    rates = [r["target_rate_fast_rms_rad_s"] for r in rs if "target_rate_fast_rms_rad_s" in r]
    out["target_rate_fast_rms_rad_s"] = float(np.mean(rates)) if rates else None
    return out

  by_cat = {}
  for r in rows:
    by_cat.setdefault(categories[r["clip"]], []).append(r)
  return dict(all=reduce(rows), **{c: reduce(rs) for c, rs in sorted(by_cat.items())})
