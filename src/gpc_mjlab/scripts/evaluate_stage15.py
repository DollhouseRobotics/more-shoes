"""Evaluate a Stage 1.5 run against its frozen Stage 1 tracker and show preservation.

Loads ``<run-dir>/resume.pt``, collects ``--collect-steps`` training steps so
every training episode has nonzero progress, then runs the matched-seed
mastered/challenging evaluation in the separate evaluation environment. The
JSON report contains per-role completion, gains and retention, held-out model
errors and before/after training-state fingerprints and per-env episode state.
Nothing is written to checkpoints or Miniverse.

Example:
  gpc-evaluate-stage15 --motions data/motions --run-dir runs/stage15-a \\
    --report runs/stage15-a/evaluation_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from gpc_mjlab.scripts.evaluate_stage1 import snapshot
from gpc_mjlab.tasks.tracking.rl import stratification as S
from gpc_mjlab.tasks.tracking.rl.stage1_run import env_device
from gpc_mjlab.tasks.tracking.rl.stage15 import Stage15Trainer
from gpc_mjlab.tasks.tracking.rl.stage15_run import load_cfg


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("--motions", type=Path, required=True)
  p.add_argument("--run-dir", type=Path, required=True)
  p.add_argument("--report", type=Path, required=True)
  p.add_argument("--collect-steps", type=int, default=37)
  p.add_argument("--device", default=env_device())
  args = p.parse_args()
  cfg = load_cfg(json.loads((args.run_dir / "config.json").read_text()))
  binding = json.loads((args.run_dir / "miniverse.json").read_text())
  strat = Path(binding["provenance"]["stage15"]["stratification_path"])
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
