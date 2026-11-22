"""Evaluate head models and baselines; collect simulator rollout data.

  score        full held-out scores of head checkpoints on a reference or
               rollout dataset (raw and filtered R² / MAE per type, jerk)
  baselines    held-out predictability of the head from the reference body:
               constant train median, linear regression on the current body
               frame, and linear regression on 1 s of history with and without
               the FSQ codes (the MLP rows come from the trained runs' eval.json)
  collect      roll the 25-DoF tracker (neck fixed) over a hash-selected share
               of the training groups and every held-out group in native
               MuJoCo, and write (robot body frame, reference head, tracker
               codes) as a rollout dataset for ``gpc-train-head --rollout``
  closed-loop  the same held-out windows with the neck fixed and with it driven
               by a head checkpoint: contact-aware quality on the body (neck
               zeroed in robot and reference, so only the body is scored), the
               SuperMimic check, and closed-loop head R² / MAE / jerk
  render       overlay videos of closed-loop windows: robot with the predicted
               head (grey) beside the reference with its own head (blue), and a
               pan/tilt timeline of reference, target and measured head

Examples:
  gpc-evaluate-head baselines --data data/head/dataset.pt --out runs/head-eval
  gpc-evaluate-head closed-loop --data data/head/dataset.pt --motions data/motions-head \\
    --tracker tracker.pt --head runs/head-mlp-codes/head_0100000.pt --out runs/head-cl
  MUJOCO_GL=egl gpc-evaluate-head render --out runs/head-cl --keys 'clip:0' ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from gpc_mjlab.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from gpc_mjlab.rl import head as H
from gpc_mjlab.tasks.tracking.mdp.motion_library import POLICY_HZ, split_of
from gpc_mjlab.tasks.tracking.rl.head_data import TYPES, HeadData, motion_type

CHUNK = 16


def _default_q() -> torch.Tensor:
  return torch.tensor([G1.DEFAULT_JOINT_POS[n] for n in G1.ACTION_JOINT_NAMES])


# --- baselines -------------------------------------------------------------------------


@torch.no_grad()
def linear_fit(x_of, train: torch.Tensor, y: torch.Tensor, ridge: float = 1e-3) -> torch.Tensor:
  """Ridge least squares on standardized features with a bias, fitted in float64."""
  xtx, xty, n = None, None, 0
  for r in train.split(1 << 17):
    x = torch.cat((x_of(r), torch.ones(len(r), 1, device=r.device)), -1).double()
    xtx = x.T @ x if xtx is None else xtx + x.T @ x
    xty = x.T @ y[r].double() if xty is None else xty + x.T @ y[r].double()
    n += len(r)
  eye = torch.eye(len(xtx), device=xtx.device, dtype=xtx.dtype) * ridge * n
  eye[-1, -1] = 0
  return torch.linalg.solve(xtx + eye, xty)


def baselines(args) -> None:
  from gpc_mjlab.tasks.tracking.rl.head_train import scores

  data = HeadData(args.data, "cuda" if torch.cuda.is_available() else "cpu")
  val, y = data.val_rows, data.target
  kind = data.row_kind[val]
  mean, std = data.frames[data.train_rows].mean(0), data.frames[data.train_rows].std(0) + 1e-3
  hist = lambda r: ((data.history(r, 10, 5) - mean) / std).flatten(1)  # noqa: E731
  feats = {
    "linear_current": lambda r: (data.frames[r] - mean) / std,
    "linear_history_1s": hist,
    "linear_history_1s_codes": lambda r: torch.cat((hist(r), data.codes[r].float() / 3), -1),
  }
  out = {"constant_median": {}}
  median = y[data.train_rows].median(0).values
  out["constant_median"] = scores(median.expand(len(val), 2), y[val], kind, "val/raw")
  for name, f in feats.items():
    w = linear_fit(f, data.train_rows, y)
    pred = torch.cat(
      [
        (torch.cat((f(r), torch.ones(len(r), 1, device=r.device)), -1).double() @ w)
        for r in val.split(1 << 17)
      ]
    ).float()
    out[name] = scores(pred, y[val], kind, "val/raw")
    print(name, {k: round(v, 3) for k, v in out[name].items() if "/all/" in k}, flush=True)
  counts = {t: int((kind == i).sum()) for i, t in enumerate(TYPES)}
  args.out.mkdir(parents=True, exist_ok=True)
  report = dict(dataset=data.meta, val_frames_per_type=counts, baselines=out)
  (args.out / "predictability.json").write_text(json.dumps(report, indent=2))


def score(args) -> None:
  """Full held-out scores of head checkpoints on a reference or rollout dataset."""
  from gpc_mjlab.tasks.tracking.rl.head_train import HeadCfg, evaluate

  device = "cuda" if torch.cuda.is_available() else "cpu"
  data = HeadData(args.data, device)
  out = {}
  for path in args.head:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = HeadCfg(**ck["cfg"])
    model = H.HeadModel(cfg.frames, cfg.codes, cfg.arch, cfg.width).to(device)
    model.load_state_dict(ck["model"])
    out[str(path)] = evaluate(model, data, cfg, "val", full=True)
    print(path, {k: round(v, 3) for k, v in out[str(path)].items() if "/all/r2" in k}, flush=True)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(dict(dataset=data.meta, scores=out), indent=2))


# --- rollouts --------------------------------------------------------------------------

_W: dict = {}


def _init(motions: str, tracker_path: str, head_state: dict | None, xml: str):
  from gpc_mjlab.scripts.evaluate_contact_quality import floor_model
  from gpc_mjlab.tasks.tracking.rl import contact_quality as CQ
  from gpc_mjlab.tasks.tracking.rl.head_data import load_tracker
  from gpc_mjlab.tasks.tracking.rl.stage1 import build_kinematics

  torch.set_num_threads(1)
  tracker, _, cfg = load_tracker(Path(tracker_path), "cpu")
  kin, kin_torso = build_kinematics("cpu")
  model = floor_model(Path(xml))
  head = None
  if head_state is not None:
    c = head_state["cfg"]
    m = H.HeadModel(c["frames"], c["codes"], c["arch"], c["width"])
    m.load_state_dict(head_state["model"])
    head = H.HeadGraph(m, c["stride"], _default_q())
  _W.update(
    tracker=tracker,
    kin=kin,
    kin_torso=kin_torso,
    motions=Path(motions),
    model=model,
    geometry=CQ.Geometry(model),
    action_clip=cfg["action_clip"],
    offsets=tuple(cfg["reference_offsets"]),
    head=head,
  )


def _rollout(chunk: list) -> list[dict]:
  from gpc_mjlab.tasks.tracking.mdp.motion_library import MotionLibrary
  from gpc_mjlab.tasks.tracking.rl.head_rollout import rollout

  w = _W
  # Each chunk loads only its own clips: a worker holding a large clip set
  # would exhaust host memory across dozens of workers.
  lib = MotionLibrary(w["motions"], "cpu", clip_names=sorted({c for c, _, _ in chunk}))
  args = (w["model"], lib, chunk, w["tracker"], w["kin_torso"], w["action_clip"])
  return rollout(*args, w["offsets"], w["head"])


def _collect(chunk: list) -> list[dict]:
  rows = []
  for r in _rollout(chunk):
    n = r["steps"] if r["failed_at_step"] < 0 else max(r["failed_at_step"] - 1, 0)
    if n < POLICY_HZ:
      continue
    robot = torch.from_numpy(r["robot"][:n])
    rows.append(
      dict(
        name=f"{r['clip']}:{r['start']}",
        clip=r["clip"],
        frames=H.body_frame(robot, _default_q()).numpy(),
        target=r["ref"][:n, 13 + 25 : 13 + 27],
        codes=r["codes"][:n],
        failed=r["failed_at_step"] >= 0,
      )
    )
  return rows


def _closed_loop(chunk: list, states_dir: str) -> list[dict]:
  from gpc_mjlab.tasks.tracking.rl import contact_quality as CQ
  from gpc_mjlab.tasks.tracking.rl.head_data import zero_head

  w = _W
  rows = []
  for r in _rollout(chunk):
    robot, ref = r["robot"], r["ref"]
    body = lambda s: zero_head(torch.from_numpy(s)).numpy()  # noqa: E731
    q = CQ.quality(w["kin"], w["geometry"], body(robot), body(ref))
    key = f"{r['clip']}:{r['start']}"
    np.savez_compressed(
      Path(states_dir) / f"{key.replace(':', '__')}.npz", robot=robot, ref=ref, neck=r["neck"]
    )
    keep = ("track", "contact", "quality", "quality_pass", "mean_aligned_body_err_m")
    rows.append(
      dict(key=key, clip=r["clip"], start=r["start"], steps=r["steps"])
      | dict(failed_at_step=r["failed_at_step"], naive_success=r["failed_at_step"] < 0)
      | {k: q[k] for k in keep}
      | dict(
        body_joint_rmse_rad=float(np.sqrt(np.mean((robot[:, 13:38] - ref[:, 13:38]) ** 2))),
        neck_target=r["neck"].tolist(),
        neck_measured=robot[1:, 38:40].tolist(),
        neck_reference=ref[:-1, 38:40].tolist(),
      )
    )
  return rows


def _pool(init: tuple, fn, chunks: list, *extra):
  if not chunks:
    return
  pool = ProcessPoolExecutor(
    min(len(chunks), 40, max(1, multiprocessing.cpu_count() - 4)),
    mp_context=multiprocessing.get_context("spawn"),
    initializer=_init,
    initargs=init,
  )
  futures = [pool.submit(fn, c, *extra) for c in chunks]
  for k, fut in enumerate(futures):
    yield fut.result()
    if (k + 1) % 20 == 0 or k + 1 == len(futures):
      print(f"chunk {k + 1}/{len(futures)}", flush=True)
  pool.shutdown()


def windows(clips: list[dict], seconds: float) -> list[tuple[str, int, int]]:
  steps = round(seconds * POLICY_HZ)
  out = []
  for c in clips:
    last = c["frames"] - 1
    for s in range(0, last, steps):
      if min(steps, last - s) >= POLICY_HZ:
        out.append((c["name"], s, min(steps, last - s)))
  return out


def collect(args) -> None:
  from gpc_mjlab.scripts.evaluate_contact_quality import embodiment

  meta = json.loads((args.data.parent / "dataset.json").read_text())
  clips = json.loads((args.motions / "clips.json").read_text())
  share = lambda g: int(hashlib.sha256(f"rollout/{g}".encode()).hexdigest()[:8], 16) % 100  # noqa: E731
  chosen = [
    c
    for c in clips
    if split_of(c["group"], meta["val_percent"]) == "val" or share(c["group"]) < args.train_percent
  ]
  todo = windows(chosen, args.seconds)
  print(f"{len(chosen)} clips, {len(todo)} windows", flush=True)
  xml = embodiment(args.out)
  init = (str(args.motions), str(args.tracker), None, str(xml))
  by_clip = {c["name"]: c for c in clips}
  rows = [
    r
    for res in _pool(init, _collect, [todo[i : i + CHUNK] for i in range(0, len(todo), CHUNK)])
    for r in res
  ]
  lengths = torch.tensor([len(r["frames"]) for r in rows])
  split = [split_of(by_clip[r["clip"]]["group"], meta["val_percent"]) == "val" for r in rows]
  info = dict(
    source="native MuJoCo rollouts of the 25-DoF Stage 1 tracker, neck fixed, clean observations",
    tracker=str(args.tracker),
    tracker_sha256=meta["tracker_sha256"],
    corpus=meta["corpus"],
    split_rule=meta["split_rule"],
    val_percent=meta["val_percent"],
    train_selection=f"sha256('rollout/'+group)[:8] mod 100 < {args.train_percent}",
    window_seconds=args.seconds,
    windows=len(todo),
    kept_windows=len(rows),
    failed_windows=sum(r["failed"] for r in rows),
    truncation="windows end one step before a SuperMimic failure; kept if >= 1 s",
    rows=int(lengths.sum()),
    val_windows=sum(split),
    codes_rule="tracker codes on the robot state during the rollout",
    frame_layout=meta["frame_layout"],
  )
  args.out.mkdir(parents=True, exist_ok=True)
  torch.save(
    dict(
      frames=torch.from_numpy(np.concatenate([r["frames"] for r in rows])).float(),
      target=torch.from_numpy(np.concatenate([r["target"] for r in rows])).float(),
      codes=torch.from_numpy(np.concatenate([r["codes"] for r in rows])),
      lengths=lengths,
      offsets=torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(0)[:-1])),
      split=torch.tensor(split),
      names=[r["name"] for r in rows],
      categories=[by_clip[r["clip"]]["category"] for r in rows],
      meta=info,
    ),
    args.out / "dataset.pt",
  )
  (args.out / "dataset.json").write_text(json.dumps(info, indent=2))
  print(json.dumps(info, indent=2))


def closed_loop(args) -> None:
  from gpc_mjlab.scripts.evaluate_contact_quality import embodiment

  meta = json.loads((args.data.parent / "dataset.json").read_text())
  clips = [
    c
    for c in json.loads((args.motions / "clips.json").read_text())
    if split_of(c["group"], meta["val_percent"]) == "val"
  ]
  per_type: dict[str, list] = {}
  for c in sorted(clips, key=lambda c: hashlib.sha256(c["name"].encode()).hexdigest()):
    per_type.setdefault(motion_type(c["category"]), []).append(c)
  todo = []
  for t in TYPES:
    todo += windows(per_type.get(t, []), args.seconds)[: args.windows_per_type]
  # Named held-out clips to render (summaries count them in their type too).
  todo += [
    w
    for w in windows([c for c in clips if c["name"] in args.include], args.seconds)
    if w not in todo
  ]
  xml = embodiment(args.out)
  chunks = [todo[i : i + CHUNK] for i in range(0, len(todo), CHUNK)]
  by_clip = {c["name"]: c for c in clips}
  modes = [("fixed", None), *((Path(h).parent.name, h) for h in args.head)]
  if not args.summary_only:
    for mode, ckpt in modes:
      state = torch.load(ckpt, map_location="cpu", weights_only=False) if ckpt else None
      out = args.out / mode
      (out / "states").mkdir(parents=True, exist_ok=True)
      init = (str(args.motions), str(args.tracker), state, str(xml))
      rows = [r for res in _pool(init, _closed_loop, chunks, str(out / "states")) for r in res]
      with (out / "windows.jsonl").open("w") as f:
        for r in rows:
          f.write(json.dumps(r) + "\n")
  summary = {}
  for mode, ckpt in modes:
    lines = (args.out / mode / "windows.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    summary[mode] = dict(checkpoint=str(ckpt) if ckpt else None) | summarize(rows, by_clip)
    print(mode, json.dumps(summary[mode]["all"]), flush=True)
  (args.out / "summary.json").write_text(
    json.dumps(
      dict(windows=len(todo), seconds=args.seconds, head_warmup_s=WARMUP_S, modes=summary), indent=2
    )
  )


WARMUP_S = 1.0  # head scores skip each window's first second: history and filter start at rest


def summarize(rows: list[dict], by_clip: dict) -> dict:
  """Body quality over whole windows; head scores after the warm-up second."""
  out = {}
  w0 = round(WARMUP_S * POLICY_HZ)
  for t in ("all", *TYPES):
    sel = [r for r in rows if t == "all" or motion_type(by_clip[r["clip"]]["category"]) == t]
    if not sel:
      continue
    tgt = np.concatenate([np.asarray(r["neck_target"])[w0:] for r in sel])
    ref = np.concatenate([np.asarray(r["neck_reference"])[w0:] for r in sel])
    meas = np.concatenate([np.asarray(r["neck_measured"])[w0:] for r in sel])
    r2 = lambda p, ref=ref: 1 - ((p - ref) ** 2).sum(0) / ((ref - ref.mean(0)) ** 2).sum(0)  # noqa: E731
    jerk = [np.diff(np.asarray(r["neck_target"])[w0:], 3, axis=0) * POLICY_HZ**3 for r in sel]
    rjerk = [np.diff(np.asarray(r["neck_reference"])[w0:], 3, axis=0) * POLICY_HZ**3 for r in sel]
    out[t] = dict(
      windows=len(sel),
      quality_pass_rate=float(np.mean([r["quality_pass"] for r in sel])),
      mean_quality=float(np.mean([r["quality"] for r in sel])),
      mean_track=float(np.mean([r["track"] for r in sel])),
      mean_contact=float(np.mean([r["contact"] for r in sel])),
      naive_success_rate=float(np.mean([r["naive_success"] for r in sel])),
      body_joint_rmse_rad=float(np.mean([r["body_joint_rmse_rad"] for r in sel])),
      head_target_r2=r2(tgt).tolist(),
      head_measured_r2=r2(meas).tolist(),
      head_target_mae_rad=np.abs(tgt - ref).mean(0).tolist(),
      head_target_jerk_rms=np.sqrt(np.mean(np.concatenate(jerk) ** 2, 0)).tolist(),
      head_reference_jerk_rms=np.sqrt(np.mean(np.concatenate(rjerk) ** 2, 0)).tolist(),
    )
  return out


# --- renders ---------------------------------------------------------------------------


def render(args) -> None:
  import imageio.v2 as imageio
  import mujoco
  from PIL import Image, ImageDraw, ImageFont

  from gpc_mjlab.scripts.evaluate_contact_quality import GHOST_RGBA, ROBOT_RGBA, floor_model
  from gpc_mjlab.tasks.tracking.mdp import kinematics as K
  from gpc_mjlab.tasks.tracking.rl import contact_quality as CQ

  base = args.out
  model = floor_model(base / "embodiment" / "robot.xml")
  model.vis.global_.offwidth, model.vis.global_.offheight = args.width, args.height
  model.vis.headlight.ambient[:] = 0.45
  model.vis.headlight.diffuse[:] = 0.6
  model.geom_rgba[model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE] = (0.62, 0.64, 0.68, 1.0)
  geometry = CQ.Geometry(model)
  renderer = mujoco.Renderer(model, args.height, args.width)
  d_robot, d_ref = mujoco.MjData(model), mujoco.MjData(model)
  opt, pert, cam = mujoco.MjvOption(), mujoco.MjvPerturb(), mujoco.MjvCamera()
  font, small = ImageFont.load_default(size=22), ImageFont.load_default(size=16)
  mode_dir = base / args.mode
  rows = {
    json.loads(line)["key"]: json.loads(line)
    for line in (mode_dir / "windows.jsonl").read_text().splitlines()
  }
  args.video_dir.mkdir(parents=True, exist_ok=True)
  W, Hh = args.width, args.height
  plot_h, x0, lo, hi = 170, 70, -1.0, 1.0
  for key in args.keys:
    row = rows[key]
    z = np.load(mode_dir / "states" / f"{key.replace(':', '__')}.npz")
    robot, ref, neck = z["robot"], z["ref"], z["neck"]
    yaw0 = K.yaw_matrix_from(K.quat_to_matrix(torch.tensor(ref[0, 3:7])))[..., 0].numpy()
    side = np.array([-yaw0[1], yaw0[0], 0.0])
    side /= np.linalg.norm(side) + 1e-9
    offset = args.ghost_offset * side
    azimuth = float(np.degrees(np.arctan2(yaw0[1], yaw0[0]))) + 160.0
    lookat, frames = None, []
    T = len(neck)

    def px(i: int, T: int = T) -> float:
      return x0 + (W - x0 - 12) * i / max(T - 1, 1)

    def py(v: float, k: int) -> float:  # two stacked lanes: pan (k=0), tilt (k=1)
      top = Hh - plot_h + 8 + k * (plot_h // 2)
      return top + (plot_h // 2 - 16) * (hi - np.clip(v, lo, hi)) / (hi - lo)

    for t in range(0, T, args.every):
      geometry.set_state(robot[t], d_robot)
      g = ref[t].copy()
      g[0:2] = robot[t, 0:2] + offset[:2]
      geometry.set_state(g, d_ref)
      mid = robot[t, 0:3] + 0.5 * offset
      lookat = mid if lookat is None else 0.9 * lookat + 0.1 * mid
      cam.lookat[:] = (lookat[0], lookat[1], max(0.3, lookat[2] * 0.9))
      cam.distance, cam.elevation, cam.azimuth = 3.2, -12.0, azimuth
      renderer.update_scene(d_robot, cam)
      scene = renderer.scene
      for i in range(scene.ngeom):
        if scene.geoms[i].category == mujoco.mjtCatBit.mjCAT_DYNAMIC:
          scene.geoms[i].rgba[:] = ROBOT_RGBA
          scene.geoms[i].matid = -1
      n0 = scene.ngeom
      mujoco.mjv_addGeoms(model, d_ref, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
      for i in range(n0, scene.ngeom):
        scene.geoms[i].rgba[:] = GHOST_RGBA
        scene.geoms[i].matid = -1
      image = Image.fromarray(renderer.render())
      draw = ImageDraw.Draw(image)
      draw.rectangle((0, 0, W, 64), fill=(0, 0, 0))
      draw.text(
        (12, 6),
        f"{row['clip']}  [{row['start'] / POLICY_HZ:.0f} s +]  t={t / POLICY_HZ:4.1f} s"
        f"   head: {args.mode}",
        fill="white",
        font=font,
      )
      draw.text(
        (12, 38),
        f"grey: robot, neck driven by the head model   blue: reference with its own head   "
        f"body quality {row['quality']:.2f} ({'PASS' if row['quality_pass'] else 'FAIL'})",
        fill=(255, 220, 120),
        font=small,
      )
      draw.rectangle((0, Hh - plot_h, W, Hh), fill=(0, 0, 0))
      series = (
        (ref[:T, 38:40], (90, 150, 255)),
        (neck, (255, 90, 90)),
        (robot[1:, 38:40], (200, 200, 200)),
      )
      for k, label in enumerate(("pan", "tilt")):
        draw.text((8, py(0.0, k) - 9), label, fill="white", font=small)
        draw.line((x0, py(0.0, k), W - 12, py(0.0, k)), fill=(70, 70, 70))
        for values, col in series:
          pts = [(px(i), py(values[i, k], k)) for i in range(0, T, 2)]
          draw.line(pts, fill=col, width=2)
      draw.text(
        (x0, Hh - plot_h - 20),
        "blue: reference head   red: head-model target   grey: measured head   (+-1 rad)",
        fill=(230, 230, 230),
        font=small,
      )
      draw.line((px(t), Hh - plot_h, px(t), Hh), fill=(255, 255, 0), width=1)
      frames.append(np.asarray(image))
    out = args.video_dir / f"{args.mode}__{key.replace(':', '__')}.mp4"
    imageio.mimwrite(out, frames, fps=POLICY_HZ // args.every, codec="libx264", quality=7)
    Image.fromarray(frames[len(frames) // 2]).save(out.with_suffix(".png"))
    print(out, flush=True)


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  sub = p.add_subparsers(dest="command", required=True)
  b = sub.add_parser("baselines")
  b.add_argument("--data", type=Path, required=True)
  b.add_argument("--out", type=Path, required=True)
  sc = sub.add_parser("score")
  sc.add_argument("--data", type=Path, required=True, help="reference or rollout dataset.pt")
  sc.add_argument("--head", nargs="+", required=True, help="head checkpoints")
  sc.add_argument("--out", type=Path, required=True, help="output JSON")
  for name in ("collect", "closed-loop"):
    s = sub.add_parser(name)
    s.add_argument("--data", type=Path, required=True, help="reference dataset.pt (split rule)")
    s.add_argument("--motions", type=Path, required=True)
    s.add_argument("--tracker", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--seconds", type=float, default=10.0)
  sub.choices["collect"].add_argument("--train-percent", type=int, default=20)
  sub.choices["closed-loop"].add_argument("--head", nargs="*", default=[], help="head checkpoints")
  sub.choices["closed-loop"].add_argument("--windows-per-type", type=int, default=96)
  sub.choices["closed-loop"].add_argument(
    "--summary-only", action="store_true", help="recompute summary.json from windows.jsonl"
  )
  sub.choices["closed-loop"].add_argument(
    "--include", nargs="*", default=[], help="also roll out these held-out clips"
  )
  r = sub.add_parser("render")
  r.add_argument("--out", type=Path, required=True, help="closed-loop output directory")
  r.add_argument("--mode", required=True, help="closed-loop mode (run directory name)")
  r.add_argument("--keys", nargs="+", required=True)
  r.add_argument("--video-dir", type=Path, required=True)
  r.add_argument("--width", type=int, default=960)
  r.add_argument("--height", type=int, default=720)
  r.add_argument("--every", type=int, default=2)
  r.add_argument("--ghost-offset", type=float, default=1.0)
  args = p.parse_args()
  {
    "baselines": baselines,
    "score": score,
    "collect": collect,
    "closed-loop": closed_loop,
    "render": render,
  }[args.command](args)


if __name__ == "__main__":
  main()
