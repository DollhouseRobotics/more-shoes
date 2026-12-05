"""Run the standing-in-shoes and sim-to-real stress benchmark on any Stage 1/1b checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from super_adapter.rl.adapter import build_tracker_from_state
from super_adapter.tasks.tracking.mdp import observations as O
from super_adapter.tasks.tracking.mdp.motion_library import MotionLibrary
from super_adapter.tasks.tracking.rl import export as E
from super_adapter.tasks.tracking.rl import shoe_eval as SE
from super_adapter.tasks.tracking.rl import standing as S
from super_adapter.tasks.tracking.rl import stress_eval as ST
from super_adapter.tasks.tracking.rl.stage1 import build_kinematics


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--motions", type=Path, required=True)
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--clips-per-category", type=int, default=4)
  p.add_argument("--conditions", nargs="*", help="subset of condition names")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--threads", type=int, default=4)
  args = p.parse_args()
  torch.set_num_threads(args.threads)
  state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
  cfg = state["cfg"]
  tracker = build_tracker_from_state(state, device="cpu")
  kin, kin_torso = build_kinematics("cpu")
  emb_dir = args.out / "embodiment"
  robot_xml = emb_dir / "robot.xml"
  if not robot_xml.exists():
    E.write_embodiment(emb_dir)
  poses = S.quiet_poses(args.motions)
  windows = SE.evaluation_windows(args.motions, args.clips_per_category, 6.0, args.seed)
  names = sorted({w[0] for w in windows})
  lib = MotionLibrary(args.motions, "cpu", clip_names=names)
  conds = ST.default_stress_conditions()
  if args.conditions:
    conds = [c for c in conds if c.name in args.conditions]
  offsets = tuple(cfg.get("reference_offsets", O.DEFAULT_REFERENCE_OFFSETS))
  action_clip = float(cfg["action_clip"])
  lift_enc = bool(cfg.get("lift_encoder_ref", False))
  standing_rows, tracking_rows = [], []
  for cond in conds:
    st_clean = ST.standing_stress(
      robot_xml,
      poses,
      tracker,
      kin_torso,
      action_clip,
      cond,
      noisy=False,
      seed=args.seed,
      lift_encoder_ref=lift_enc,
    )
    st_noisy = ST.standing_stress(
      robot_xml,
      poses,
      tracker,
      kin_torso,
      action_clip,
      cond,
      noisy=True,
      seed=args.seed,
      lift_encoder_ref=lift_enc,
    )
    tr = ST.tracking_stress(
      robot_xml,
      lib,
      windows,
      tracker,
      kin,
      kin_torso,
      action_clip,
      cond,
      reference_offsets=offsets,
      lift_encoder_ref=lift_enc,
    )
    standing_rows.append({"condition": cond.name, "clean": st_clean, "noisy": st_noisy})
    tracking_rows.append(tr)
    print(
      f"{cond.name:>20} | stand drift clean={100 * st_clean['pelvis_xy_drift_m']:5.1f}cm "
      f"noisy={100 * st_noisy['pelvis_xy_drift_m']:5.1f}cm fall={st_noisy['fall_fraction']:.2f} "
      f"jitter={st_noisy['target_rate_fast_rms_rad_s']:.2f} | "
      f"track succ={tr['success_rate']:.3f} rew={tr['normalized_reward']:.3f} "
      f"err={tr['err_body_pos_mm']:.1f}mm",
      flush=True,
    )
  report = {
    "checkpoint": str(args.checkpoint),
    "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    "iteration": state.get("iteration"),
    "adapter_type": cfg.get("adapter_type", ""),
    "standing": standing_rows,
    "tracking": tracking_rows,
  }
  args.out.mkdir(parents=True, exist_ok=True)
  (args.out / "stress_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
  main()
