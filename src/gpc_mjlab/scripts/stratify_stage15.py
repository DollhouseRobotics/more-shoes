"""Stratify motions into mastered/challenging clips with a frozen Stage 1 tracker.

Freezes ``--stage1`` (a Stage 1 ``resume.pt``) into ``<out>/stage1_init.pt``,
segments every prepared motion of both splits into clips of at most 10 s and
rolls each clip out five times (Stage 1 reset perturbation, physical
randomization and sensor noise; deterministic actions, no collection noise).
Clips with at least four completions are mastered, the others challenging.
Writes ``<out>/stratification.json``; nothing touches a training run.

Example:
  gpc-stratify-stage15 --motions data/motions --stage1 runs/stage1-val/resume.pt \\
    --out runs/stage15-strat --envs 4096
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch

from gpc_mjlab.rl.networks import Tracker, tracker_weights
from gpc_mjlab.tasks.tracking.mdp import observations as O
from gpc_mjlab.tasks.tracking.mdp.motion_library import POLICY_HZ, MotionLibrary
from gpc_mjlab.tasks.tracking.rl import stratification as S
from gpc_mjlab.tasks.tracking.rl.real_env import RealEnv
from gpc_mjlab.tasks.tracking.rl.stage1 import build_kinematics
from gpc_mjlab.tasks.tracking.rl.stage1_run import _git, env_device
from gpc_mjlab.tasks.tracking.rl.stage15 import stage1_cfg


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("--motions", type=Path, required=True)
  p.add_argument("--stage1", type=Path, required=True, help="Stage 1 resume.pt")
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--envs", type=int, default=4096, help="parallel rollouts per batch")
  p.add_argument("--clip-seconds", type=float, default=10.0)
  p.add_argument("--rollouts", type=int, default=5)
  p.add_argument("--min-successes", type=int, default=4)
  p.add_argument("--seed", type=int, default=20261105)
  p.add_argument("--max-sources", type=int, default=0, help="debug: first N sources only")
  p.add_argument("--device", default=env_device())
  args = p.parse_args()
  out = args.out
  if (out / "stratification.json").exists():
    raise SystemExit(f"{out}/stratification.json exists; the partition is fixed once written")
  init = S.freeze_stage1(args.stage1, out / "stage1_init.pt")
  state = torch.load(init["path"], map_location=args.device, weights_only=False)
  cfg = stage1_cfg(state["cfg"])
  j = O.PolicyJoints.from_stage1(state["cfg"])
  tracker = Tracker(j.encoder_dim, j.history_dim, j.num, joints=j.to(args.device)).to(args.device)
  tracker.load_state_dict(tracker_weights(state))
  tracker.eval().requires_grad_(False)
  del state

  sources = json.loads((args.motions / "clips.json").read_text())
  if args.max_sources:
    sources = sources[: args.max_sources]
  clip_frames = round(args.clip_seconds * POLICY_HZ)
  segments = S.segment_clips(sources, clip_frames)
  S.write_library(args.motions, segments, out / "library")
  lib = MotionLibrary(out / "library", args.device, clip_names=[c["name"] for c in segments])
  kin, kin_torso = build_kinematics(args.device)
  # Episode limit above the clip length: completion at the clip end is success,
  # never a coincident timeout.
  env = RealEnv(
    args.envs,
    args.device,
    lib,
    None,
    kin,
    kin_torso,
    cfg.gamma,
    clip_frames + 1,
    reference_offsets=cfg.reference_offsets,
  )
  t0 = time.time()
  results = S.stratify(tracker, env, args.rollouts, args.seed, cfg.action_clip)
  clips = []
  for seg, rows in zip(segments, results, strict=True):
    successes = sum(r["success"] for r in rows)
    role = "mastered" if successes >= args.min_successes else "challenging"
    clips.append(seg | {"role": role, "successes": successes, "rollouts": rows})
  counts = Counter(f"{c['split']}/{c['role']}" for c in clips)
  seconds = Counter()
  for c in clips:
    seconds[f"{c['split']}/{c['role']}"] += (c["frames"] - 1) / POLICY_HZ
  manifest = {
    "schema": S.SCHEMA,
    "created": time.time(),
    "code": {
      "git_commit": _git("rev-parse", "HEAD"),
      "git_dirty": bool(_git("status", "--porcelain", "--", "src")),
    },
    "init": init,
    "corpus": S.corpus_identity(args.motions),
    "protocol": {
      "clip_seconds": args.clip_seconds,
      "partial_clips": "last clip aligned to the motion end, overlapping its predecessor",
      "rollouts": args.rollouts,
      "min_successes": args.min_successes,
      "seed": args.seed,
      "batch_seed": "seed + batch index; rows (clip, rollout) fill env slots in order",
      "envs": args.envs,
      "reset_perturbation": True,
      "physics_randomization": True,
      "sensor_noise": True,
      "action_noise": 0.0,
      "action_clip": cfg.action_clip,
      "success": "clip end reached without SuperMimic physical failure",
      "sources": len(sources),
      "device": args.device,
      "seconds": round(time.time() - t0, 1),
    },
    "counts": dict(sorted(counts.items())),
    "hours": {k: round(v / 3600, 4) for k, v in sorted(seconds.items())},
    "clips": clips,
  }
  path = out / "stratification.json"
  path.write_text(json.dumps(manifest))
  print(
    json.dumps({"manifest": str(path), "counts": manifest["counts"], "hours": manifest["hours"]})
  )
  for need in ("train/challenging", "train/mastered"):
    if not counts.get(need):
      print(f"[stratify] WARNING: {need} is empty; Stage 1.5 training will refuse this partition")


if __name__ == "__main__":
  main()
