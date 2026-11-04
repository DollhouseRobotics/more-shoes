"""Train or resume a Stage 1 tracker run.

Example:
  gpc-train-stage1 --motions data/motions --run-dir runs/stage1-val --iterations 20000 \\
    --set seed=1
Re-running the same command resumes from ``<run-dir>/resume.pt`` and the same
Miniverse run. Requires MINIVERSE_API_TOKEN.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gpc_mjlab.tasks.tracking.rl.stage1_cfg import Stage1Cfg
from gpc_mjlab.tasks.tracking.rl.stage1_run import Stage1Run, env_device, parse_overrides


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("--motions", type=Path, required=True, help="prepared motion directory")
  p.add_argument("--run-dir", type=Path, required=True)
  p.add_argument("--iterations", type=int, required=True, help="stop after this iteration")
  p.add_argument("--device", default=env_device())
  p.add_argument("--set", nargs="*", default=[], help="Stage1Cfg overrides, key=json")
  args = p.parse_args()
  overrides = parse_overrides(args.set)
  config_path = args.run_dir / "config.json"
  if config_path.exists():  # resume: the stored configuration is authoritative
    stored = json.loads(config_path.read_text())
    if overrides and any(stored.get(k) != v for k, v in overrides.items() if k != "example_clips"):
      raise SystemExit(f"overrides differ from stored config {config_path}")
    stored["actor_betas"] = tuple(stored["actor_betas"])
    stored["example_clips"] = tuple(stored["example_clips"])
    cfg = Stage1Cfg(**stored)
  else:
    cfg = Stage1Cfg(**overrides)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(cfg.to_dict(), indent=2))
  run = Stage1Run(cfg, args.motions, args.run_dir, args.device, args.run_dir.name)
  print(
    json.dumps(
      {
        "miniverse_run": run.binding["run_id"],
        "bundle": run.binding["bundle_id"],
        "source_revision": run.binding["source_revision"],
      }
    ),
    flush=True,
  )
  run.run(args.iterations)


if __name__ == "__main__":
  main()
