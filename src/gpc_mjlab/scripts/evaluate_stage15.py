"""Evaluate a Stage 1.5 run against its frozen Stage 1 tracker and show preservation.

Loads ``<run-dir>/resume.pt``, collects ``--collect-steps`` training steps so
every training episode has nonzero progress, then runs the matched-seed
mastered/challenging evaluation in the separate evaluation environment. The
JSON report contains per-role completion, gains and retention, held-out model
errors and before/after training-state fingerprints and per-env episode state.
Nothing is written to checkpoints or Miniverse.

With ``--full-corpus`` it instead re-rolls every clip of the run's
stratification manifest with ``--checkpoint`` (a ``policy_*.pt`` or
``resume.pt``) under the manifest's exact protocol (clips, rollouts, seeds,
env count, randomization, success threshold), so each clip's outcome is
matched against its Stage 1 stratification outcome. The report gives per
split/role/category completion and the challenging->mastered and
mastered->challenging transitions; ``<report stem>_clips.json`` holds the
per-clip results. It touches no training state.

Examples:
  gpc-evaluate-stage15 --motions data/motions --run-dir runs/stage15-a \\
    --report runs/stage15-a/evaluation_report.json
  gpc-evaluate-stage15 --motions data/motions --run-dir runs/stage15-a --full-corpus \\
    --checkpoint runs/stage15-a/checkpoints/policy_0007000.pt --report full_eval.json
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from gpc_mjlab.rl.networks import Tracker, tracker_weights
from gpc_mjlab.scripts.evaluate_stage1 import snapshot
from gpc_mjlab.tasks.tracking.mdp import observations as O
from gpc_mjlab.tasks.tracking.mdp.motion_library import POLICY_HZ, MotionLibrary
from gpc_mjlab.tasks.tracking.rl import stratification as S
from gpc_mjlab.tasks.tracking.rl.real_env import RealEnv
from gpc_mjlab.tasks.tracking.rl.stage1 import build_kinematics
from gpc_mjlab.tasks.tracking.rl.stage1_run import _git, env_device
from gpc_mjlab.tasks.tracking.rl.stage15 import Stage15Trainer
from gpc_mjlab.tasks.tracking.rl.stage15_run import load_cfg


def full_corpus(args, cfg, strat: Path) -> None:
  manifest, manifest_sha = S.load_manifest(strat)
  proto = manifest["protocol"]
  state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
  j = O.PolicyJoints.from_stage1(state["cfg"])
  tracker = Tracker(j.encoder_dim, j.history_dim, j.num, joints=j.to(args.device)).to(args.device)
  tracker.load_state_dict(tracker_weights(state))
  tracker.eval().requires_grad_(False)
  clips = manifest["clips"]
  lib = MotionLibrary(strat.parent / "library", args.device, clip_names=[c["name"] for c in clips])
  kin, kin_torso = build_kinematics(args.device)
  clip_frames = round(proto["clip_seconds"] * POLICY_HZ)  # episode limit as in stratification
  env = RealEnv(proto["envs"], args.device, lib, None, kin, kin_torso, cfg.gamma, clip_frames + 1)
  t0 = time.time()
  results = S.stratify(tracker, env, proto["rollouts"], proto["seed"], proto["action_clip"])
  seconds = round(time.time() - t0, 1)
  rows, groups = [], defaultdict(Counter)
  for c, rs in zip(clips, results, strict=True):
    successes = sum(r["success"] for r in rs)
    now = "mastered" if successes >= proto["min_successes"] else "challenging"
    ret = sum(r["normalized_return"] for r in rs) / len(rs)
    rows.append(
      {k: c[k] for k in ("name", "source", "split", "category", "frames")}
      | {"stage1_role": c["role"], "stage1_successes": c["successes"], "successes": successes}
      | {"role": now, "normalized_return": round(ret, 6), "rollouts": rs}
    )
    dataset = c["category"].split("/")[0]
    for key in (f"{c['split']}/{c['role']}", f"{c['split']}/all", f"{c['split']}/{dataset}"):
      g = groups[key]
      g["clips"] += 1
      g["rollouts"] += len(rs)
      g["successes"] += successes
      g["stage1_successes"] += c["successes"]
      g["mastered"] += now == "mastered"
      g["stage1_mastered"] += c["role"] == "mastered"
      g["return_sum"] += ret
  summary = {
    key: {
      "clips": g["clips"],
      "completion_rate": round(g["successes"] / g["rollouts"], 4),
      "stage1_completion_rate": round(g["stage1_successes"] / g["rollouts"], 4),
      "mastered_fraction": round(g["mastered"] / g["clips"], 4),
      "stage1_mastered_fraction": round(g["stage1_mastered"] / g["clips"], 4),
      "normalized_return": round(g["return_sum"] / g["clips"], 4),
    }
    for key, g in sorted(groups.items())
  }
  transitions = Counter(f"{r['split']}/{r['stage1_role']}->{r['role']}" for r in rows)
  still = Counter(
    r["category"] for r in rows if r["split"] == "train" and r["role"] == "challenging"
  )
  regressed = [
    {k: r[k] for k in ("name", "split", "category", "stage1_successes", "successes")}
    for r in rows
    if r["stage1_role"] == "mastered" and r["role"] == "challenging"
  ]
  report = {
    "checkpoint": str(args.checkpoint),
    "iteration": state.get("iteration"),
    "tracker_digest": S.state_digest(state["tracker"]),
    "stratification": {"path": str(strat), "sha256": manifest_sha},
    "stage1_init": manifest["init"],
    "protocol": proto | {"device": args.device, "seconds": seconds},
    "code": {
      "git_commit": _git("rev-parse", "HEAD"),
      "git_dirty": bool(_git("status", "--porcelain", "--", "src")),
    },
    "summary": summary,
    "transitions": dict(sorted(transitions.items())),
    "train_still_challenging_by_category": dict(still.most_common()),
    "regressed_clips": regressed,
  }
  args.report.parent.mkdir(parents=True, exist_ok=True)
  args.report.write_text(json.dumps(report, indent=2))
  clips_path = args.report.with_name(args.report.stem + "_clips.json")
  clips_path.write_text(json.dumps(rows))
  print(json.dumps({"report": str(args.report), "seconds": seconds} | {"transitions": transitions}))


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("--motions", type=Path, required=True)
  p.add_argument("--run-dir", type=Path, required=True)
  p.add_argument("--report", type=Path, required=True)
  p.add_argument("--collect-steps", type=int, default=37)
  p.add_argument("--device", default=env_device())
  p.add_argument("--full-corpus", action="store_true", help="matched full-manifest re-roll")
  p.add_argument("--checkpoint", type=Path, help="tracker file for --full-corpus")
  args = p.parse_args()
  cfg = load_cfg(json.loads((args.run_dir / "config.json").read_text()))
  binding = json.loads((args.run_dir / "miniverse.json").read_text())
  strat = Path(binding["provenance"]["stage15"]["stratification_path"])
  if args.full_corpus:
    full_corpus(args, cfg, strat)
    return
  manifest, _ = S.load_manifest(strat)
  work = args.report.parent / (args.report.stem + "_work")
  t = Stage15Trainer(cfg, args.motions, strat, Path(manifest["init"]["path"]), work, args.device)
  t.load_resumable(
    torch.load(args.run_dir / "resume.pt", map_location=args.device, weights_only=False)
  )
  t.collect(args.collect_steps, cfg.action_noise_std)
  t.pop_stats()
  shown = min(8, cfg.num_envs)
  before_state = snapshot(t, shown) | {
    "sampler_estimate_sum": float(t.sampler.estimate.sum()),
    "sampler_visits_sum": float(t.sampler.visits.sum()),
    "replay_counts": [t.replay.count, t.replay_con.count],
  }
  metrics, before, after = t.evaluate()
  after_state = snapshot(t, shown) | {
    "sampler_estimate_sum": float(t.sampler.estimate.sum()),
    "sampler_visits_sum": float(t.sampler.visits.sum()),
    "replay_counts": [t.replay.count, t.replay_con.count],
  }
  t.collect(1, cfg.action_noise_std)
  continued = snapshot(t, shown)
  report = {
    "iteration": t.iteration,
    "identity": t.identity,
    "collect_steps_before_eval": args.collect_steps,
    "fingerprint_before": before,
    "fingerprint_after": after,
    "fingerprint_equal": before == after,
    "episodes_before": before_state,
    "episodes_after": after_state,
    "episodes_equal": before_state == after_state,
    "after_one_more_training_step": continued,
    "metrics": metrics,
  }
  args.report.parent.mkdir(parents=True, exist_ok=True)
  args.report.write_text(json.dumps(report, indent=2))
  print(
    json.dumps(
      {k: report[k] for k in ("iteration", "fingerprint_equal", "episodes_equal")}
      | {k: v for k, v in metrics.items() if "completion" in k or k.startswith("eval/")}
    )
  )


if __name__ == "__main__":
  main()
