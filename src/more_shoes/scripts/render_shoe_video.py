"""Render color rollout videos of Stage 1 trackers in a stress-evaluation shoe.

Simulates one or two tracker checkpoints in a ``stress_eval`` condition (shoe,
payload, action delay, push) from a quiet standing pose or along one reference
clip, and writes them side by side with drift and fall status. Keeps the
Dollhouse G1's MJCF materials and adds studio lighting, a checkered floor and a
colored box on each foot. The boxes only outline the shoe's sole, toe and heel
extent; physics uses the shoe's real capsules (``shoes.apply_shoe``).

Example:
  MUJOCO_GL=egl ms-render-shoe-video --motions data/motions --out runs/video/stand.mp4 \\
    --checkpoints runs/a/checkpoints/policy_0010000.pt runs/b/checkpoints/policy_0010000.pt \\
    --labels barefoot shoe-dr --condition running_sneaker --mode standing
"""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from more_shoes.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from more_shoes.asset_zoo.robots.dollhouse_g1 import shoes as SH
from more_shoes.rl.networks import build_tracker_from_state
from more_shoes.tasks.tracking.mdp import observations as O
from more_shoes.tasks.tracking.mdp import rewards as R
from more_shoes.tasks.tracking.mdp.motion_library import POLICY_HZ, MotionLibrary
from more_shoes.tasks.tracking.rl import export as E
from more_shoes.tasks.tracking.rl import standing as S
from more_shoes.tasks.tracking.rl import stress_eval as ST
from more_shoes.tasks.tracking.rl.stage1 import build_kinematics
from more_shoes.tasks.tracking.tracking_env_cfg import DECIMATION

SHOE_COLORS = {
  "bare": (0.25, 0.25, 0.28, 1.0),
  "light_sneaker": (0.18, 0.72, 0.65, 1.0),
  "running_sneaker": (0.95, 0.36, 0.16, 1.0),
  "chunky_sneaker": (0.16, 0.48, 0.96, 1.0),
  "drop_12mm": (0.90, 0.20, 0.32, 1.0),
  "drop_16mm_ood": (0.85, 0.12, 0.48, 1.0),
  "compound_sneaker": (0.96, 0.62, 0.10, 1.0),
}


def build_colored_scene_model(robot_xml: Path, cond: ST.StressCondition) -> mujoco.MjModel:
  """Compile robot + shoe with studio sky, checkered floor, and colored visual shoe boxes."""
  spec = mujoco.MjSpec.from_file(str(robot_xml))
  local = (robot_xml.parent / spec.meshdir).resolve()
  complete = all((local / m.file).is_file() for m in spec.meshes)
  spec.meshdir = str(local if complete else G1.mjcf_path().parent / "assets")
  SH.apply_shoe(spec, cond.shoe)
  if cond.payload_kg != 0.0:
    torso = spec.body("torso_link")
    m0 = float(torso.mass)
    torso.mass = m0 + cond.payload_kg
    torso.inertia = np.asarray(torso.inertia, dtype=np.float64) * ((m0 + cond.payload_kg) / m0)
  # Add vivid colored visual sneakers onto both feet when shod.
  shoe = cond.shoe
  if shoe.sole_m > 0 or shoe.drop_m > 0 or shoe.mass_kg > 0 or shoe.toe_m > 0:
    rgba = SHOE_COLORS.get(cond.name, (0.95, 0.38, 0.14, 1.0))
    r = 0.01
    x0, x1 = SH.BARE_X_REAR - shoe.heel_m - r, SH.BARE_X_FRONT + shoe.toe_m + r
    hy = SH.BARE_HALF_WIDTH + r + 0.5 * shoe.width_m
    z_sole_bot = SH.BARE_SOLE_Z - (shoe.sole_m + 0.5 * shoe.drop_m)
    z_sole_top = SH.BARE_SOLE_Z + 0.008
    z_up_top = SH.BARE_SOLE_Z + 0.052
    for foot_name in SH.FEET:
      body = spec.body(foot_name)
      # Bright white midsole + colored upper sneaker look.
      sole = body.add_geom()
      sole.type = mujoco.mjtGeom.mjGEOM_BOX
      sole.contype = 0
      sole.conaffinity = 0
      sole.pos = [(x0 + x1) / 2, 0.0, (z_sole_bot + z_sole_top) / 2]
      sole.size = [(x1 - x0) / 2, hy, max((z_sole_top - z_sole_bot) / 2, 0.008)]
      sole.rgba = [0.95, 0.96, 0.98, 1.0]
      upper = body.add_geom()
      upper.type = mujoco.mjtGeom.mjGEOM_BOX
      upper.contype = 0
      upper.conaffinity = 0
      upper.pos = [(x0 + x1) / 2 - 0.008, 0.0, (z_sole_top + z_up_top) / 2]
      upper.size = [(x1 - x0) * 0.45, hy * 0.92, (z_up_top - z_sole_top) / 2]
      upper.rgba = list(rgba)
  # Miniverse-style studio checkered floor & soft sky backdrop.
  tex = spec.add_texture()
  tex.name = "studio_checker"
  tex.type = mujoco.mjtTexture.mjTEXTURE_2D
  tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
  tex.rgb1 = [0.84, 0.86, 0.89]
  tex.rgb2 = [0.74, 0.77, 0.81]
  tex.width = 512
  tex.height = 512
  mat = spec.add_material()
  mat.name = "studio_floor"
  mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "studio_checker"
  mat.texrepeat = [12, 12]
  mat.reflectance = 0.08
  floor = spec.worldbody.add_geom()
  floor.type = mujoco.mjtGeom.mjGEOM_PLANE
  floor.size = [0.0, 0.0, 0.05]
  floor.material = "studio_floor"
  sky = spec.add_texture()
  sky.name = "studio_sky"
  sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
  sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
  sky.rgb1 = [0.16, 0.20, 0.27]
  sky.rgb2 = [0.08, 0.10, 0.14]
  sky.width = 256
  sky.height = 256
  model = spec.compile()
  if cond.gain_scale != 1.0:
    model.actuator_gainprm[:, 0] *= cond.gain_scale
    model.actuator_biasprm[:, 1] *= cond.gain_scale
    model.actuator_biasprm[:, 2] *= cond.gain_scale
  if cond.friction_scale != 1.0:
    model.dof_frictionloss[6:] *= cond.friction_scale
    model.dof_damping[6:] *= cond.friction_scale
  # Give the Dollhouse G1 crisp distinct colors (keeps mask teal + metallic panels).
  for i in range(model.nmat):
    mname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, i) or ""
    if mname == "silver":
      model.mat_rgba[i] = [0.82, 0.85, 0.90, 1.0]
    elif mname == "black":
      model.mat_rgba[i] = [0.20, 0.23, 0.28, 1.0]
    elif mname == "mask_head":
      model.mat_rgba[i] = [0.22, 0.76, 0.82, 1.0]
  return model


def _rollout_frames(
  ckpt_path: Path,
  label: str,
  robot_xml: Path,
  cond: ST.StressCondition,
  mode: str,
  motions: Path,
  clip_name: str,
  seconds: float,
  noisy: bool,
  width: int,
  height: int,
  every: int,
) -> list[np.ndarray]:
  state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
  cfg = state_dict["cfg"]
  tracker = build_tracker_from_state(state_dict, device="cpu")
  _, kin_torso = build_kinematics("cpu")
  model = build_colored_scene_model(robot_xml, cond)
  model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
  model.vis.global_.offheight = max(model.vis.global_.offheight, height)
  model.vis.headlight.ambient[:] = 0.45
  model.vis.headlight.diffuse[:] = 0.72
  model.vis.headlight.specular[:] = 0.25
  data = mujoco.MjData(model)
  renderer = mujoco.Renderer(model, height, width)
  cam = mujoco.MjvCamera()
  names = G1.ACTION_JOINT_NAMES
  jq = [int(model.jnt_qposadr[model.joint(n).id]) for n in names]
  jv = [int(model.jnt_dofadr[model.joint(n).id]) for n in names]
  default_q = torch.tensor([G1.DEFAULT_JOINT_POS[n] for n in names])
  scale = torch.tensor([G1.ACTION_SCALE[n] for n in names])
  j = O.tracker_joints(tracker)
  noise_scale = O.noise_scale("cpu", j)
  gen = torch.Generator().manual_seed(0)
  action_clip = float(cfg["action_clip"])
  offsets = tuple(cfg.get("reference_offsets", O.DEFAULT_REFERENCE_OFFSETS))
  lift_enc = bool(cfg.get("lift_encoder_ref", False))
  raise_z = cond.shoe.ankle_raise_m
  steps = round(seconds * POLICY_HZ)

  if mode == "standing":
    pose = S.quiet_poses(motions, count=1)[0]
    q0 = np.asarray(pose["qpos"], np.float64)
    ref0 = torch.zeros(1, 67)
    ref0[0, 0:7] = torch.from_numpy(q0[0:7]).float()
    ref0[0, 13:40] = torch.from_numpy(q0[7:34]).float()
    mujoco.mj_resetData(model, data)
    data.qpos[0:7], data.qpos[jq] = q0[0:7], q0[7:34]
    data.qpos[2] += raise_z
    mujoco.mj_forward(model, data)
    lib = None
  else:
    lib = MotionLibrary(motions, "cpu", clip_names=[clip_name])
    ref0 = lib.state(torch.tensor([0]), torch.tensor([0])).float()
    mujoco.mj_resetData(model, data)
    data.qpos[0:7], data.qvel[0:6] = ref0[0, 0:7].numpy(), ref0[0, 7:13].numpy()
    data.qpos[jq], data.qvel[jv] = ref0[0, 13:40].numpy(), ref0[0, 40:67].numpy()
    data.qpos[2] += raise_z
    mujoco.mj_forward(model, data)
    steps = min(steps, int(lib.lengths[0]) - 1)

  origin_xy = data.qpos[0:2].copy()
  prev, hist = torch.zeros(1, j.num), None
  queue = [torch.zeros(1, j.num) for _ in range(cond.action_delay + 1)]
  offs_t = torch.tensor(O.validate_reference_offsets(offsets))
  font = ImageFont.load_default(size=22)
  small = ImageFont.load_default(size=16)
  frames, lookat, fell_at = [], None, -1

  def get_state() -> torch.Tensor:
    s = np.concatenate((data.qpos[0:7], data.qvel[0:6], data.qpos[jq], data.qvel[jv]))
    return torch.from_numpy(s.astype(np.float32))[None]

  with torch.no_grad():
    for i in range(steps):
      s = get_state()
      obs = O.actor_observation(s, prev, torch.zeros(1, len(names)), default_q, j)
      if noisy:
        obs = obs + (2.0 * torch.rand(obs.shape, generator=gen) - 1.0) * noise_scale
      hist = (
        obs.repeat(1, O.HISTORY) if hist is None else torch.cat((hist[:, j.obs_dim :], obs), -1)
      )
      if mode == "standing":
        ref_now = ref0.clone()
        fut = ref0[:, None].expand(1, O.FUTURE, 67).clone()
      else:
        f = torch.tensor([i])
        ref_now = lib.state(torch.tensor([0]), f).float()
        fut = lib.state(torch.tensor([[0]]), f[:, None] + offs_t).float()
      if lift_enc:
        ref_now[..., 2] += raise_z
        fut[..., 2] += raise_z
      a = tracker(O.encoder_features(kin_torso, s, ref_now, fut, j), hist).clamp(
        -action_clip, action_clip
      )
      queue = [a, *queue[:-1]]
      applied = queue[cond.action_delay]
      if cond.push_step == i:
        data.qvel[0] += cond.push_vel_xy[0]
        data.qvel[1] += cond.push_vel_xy[1]
      data.ctrl[:] = (default_q + scale * j.expand(applied)[0]).numpy()
      for _ in range(DECIMATION):
        mujoco.mj_step(model, data)
      s1 = get_state()
      ref_check = (
        ref0 if mode == "standing" else lib.state(torch.tensor([0]), torch.tensor([i + 1])).float()
      ).clone()
      ref_check[..., 2] += raise_z
      if fell_at < 0 and bool(R.physical_failure(s1, ref_check)[0]):
        fell_at = i + 1
      prev = a
      if i % every == 0:
        pelvis = data.qpos[:3].copy()
        lookat = pelvis if lookat is None else 0.88 * lookat + 0.12 * pelvis
        cam.lookat[:] = (lookat[0], lookat[1], 0.68)
        cam.distance, cam.elevation, cam.azimuth = 2.45, -14.0, 142.0
        renderer.update_scene(data, cam)
        scene = renderer.scene
        # Draw subtle origin ring on floor for drift reference in standing mode.
        if mode == "standing" and scene.ngeom < scene.maxgeom:
          g = scene.geoms[scene.ngeom]
          mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            np.array([0.16, 0.003, 0.0]),
            np.array([origin_xy[0], origin_xy[1], 0.003]),
            np.eye(3).ravel(),
            np.array([0.18, 0.82, 0.44, 0.55], dtype=np.float32),
          )
          scene.ngeom += 1
        img = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(img)
        draw.rectangle((0, 0, width, 66), fill=(15, 19, 26))
        drift_cm = 100.0 * float(np.linalg.norm(data.qpos[0:2] - origin_xy))
        status = f"FELL @ {fell_at / POLICY_HZ:.1f}s" if fell_at >= 0 else "STABLE"
        status_col = (248, 113, 113) if fell_at >= 0 else (74, 222, 128)
        draw.text((14, 8), f"{label}  |  {cond.name}", fill=(248, 250, 252), font=font)
        draw.text(
          (14, 38),
          f"t={i / POLICY_HZ:4.1f}s   drift={drift_cm:5.1f} cm   {status}",
          fill=status_col,
          font=small,
        )
        frames.append(np.asarray(img))
  return frames


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("--motions", type=Path, required=True)
  p.add_argument("--checkpoints", nargs="+", type=Path, required=True, help="1 or 2 checkpoints")
  p.add_argument("--labels", nargs="+", required=True)
  p.add_argument("--condition", default="chunky_sneaker")
  p.add_argument("--mode", choices=("standing", "tracking"), default="standing")
  p.add_argument("--clip", default="", help="clip name when mode=tracking")
  p.add_argument("--seconds", type=float, default=10.0)
  p.add_argument("--noisy", action="store_true")
  p.add_argument("--width", type=int, default=640)
  p.add_argument("--height", type=int, default=640)
  p.add_argument("--every", type=int, default=2)
  p.add_argument("--out", type=Path, required=True)
  args = p.parse_args()
  cond_map = {c.name: c for c in ST.default_stress_conditions()}
  cond = cond_map[args.condition]
  emb_dir = args.out.parent / "_embodiment"
  robot_xml = emb_dir / "robot.xml"
  if not robot_xml.exists():
    E.write_embodiment(emb_dir)
  panels = [
    _rollout_frames(
      ckpt,
      lbl,
      robot_xml,
      cond,
      args.mode,
      args.motions,
      args.clip,
      args.seconds,
      args.noisy,
      args.width,
      args.height,
      args.every,
    )
    for ckpt, lbl in zip(args.checkpoints, args.labels, strict=True)
  ]
  n_frames = min(len(f) for f in panels)
  combined = [
    np.concatenate([p[i] for p in panels], axis=1) if len(panels) > 1 else panels[0][i]
    for i in range(n_frames)
  ]
  args.out.parent.mkdir(parents=True, exist_ok=True)
  imageio.mimwrite(args.out, combined, fps=POLICY_HZ // args.every, codec="libx264", quality=8)
  print(str(args.out), flush=True)


if __name__ == "__main__":
  main()
