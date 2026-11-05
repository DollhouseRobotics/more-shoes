"""Train or resume a Stage 1.5 acquisition/consolidation refinement run.

Example:
  gpc-train-stage15 --motions data/motions \\
    --stratification runs/stage15-strat/stratification.json \\
    --run-dir runs/stage15-a --iterations 5000 --set consolidation_weight=<calibrated value>

The Stage 1 initialization is the frozen ``stage1_init.pt`` recorded in the
stratification manifest. ``consolidation_weight`` has no default and must be
set. Re-running with the same ``--run-dir`` resumes ``resume.pt`` and the same
Miniverse run; the stored config, Stage 1 checkpoint and manifest identities
must match. Requires MINIVERSE_API_TOKEN.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gpc_mjlab.tasks.tracking.rl import stratification as S
from gpc_mjlab.tasks.tracking.rl.stage1_run import env_device
from gpc_mjlab.tasks.tracking.rl.stage15_cfg import Stage15Cfg
from gpc_mjlab.tasks.tracking.rl.stage15_run import Stage15Run, load_cfg, parse_overrides


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("--motions", type=Path, required=True)
  p.add_argument("--stratification", type=Path, required=True)
  p.add_argument("--run-dir", type=Path, required=True)
  p.add_argument(
    "--iterations", type=int, required=True, help="stop after this Stage 1.5 iteration"
  )
  p.add_argument("--device", default=env_device())
  p.add_argument("--set", nargs="*", default=[], help="Stage15Cfg overrides, key=json")
  args = p.parse_args()
  overrides = parse_overrides(args.set)
  config_path = args.run_dir / "config.json"
  if config_path.exists():
    stored = json.loads(config_path.read_text())
    if overrides and any(stored.get(k) != v for k, v in overrides.items() if k != "example_clips"):
      raise SystemExit(f"overrides differ from stored config {config_path}")
    cfg = load_cfg(stored)
  else:
    cfg = Stage15Cfg(**overrides)
    cfg.require_scientific_settings()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(cfg.to_dict(), indent=2))
  manifest, _ = S.load_manifest(args.stratification)
  run = Stage15Run(
    cfg,
    args.motions,
    args.stratification,
    Path(manifest["init"]["path"]),
    args.run_dir,
    args.device,
    args.run_dir.name,
  )
  print(
    json.dumps(
      {
        "miniverse_run": run.binding["run_id"],
        "bundle": run.binding["bundle_id"],
        "source_revision": run.binding["source_revision"],
        "role_envs": run.trainer.identity["role_envs"],
      }
    ),
    flush=True,
  )
  run.run(args.iterations)


if __name__ == "__main__":
  main()
