"""Train or resume Safe-Fall CoLA RLFT on a frozen Stage 2 prior.

Example:
  gpc-train-safe-fall --prior runs/stage2-w1024/checkpoints/policy_0023000.pt \\
    --motions data/motions --starts data/safe_fall_starts.pt \\
    --run-dir runs/safe-fall --iterations 2000
``--motions`` supplies start states only; ``--starts`` is the joystick-rollout
bank from gpc-collect-safe-fall-starts. Re-running the same command resumes
``<run-dir>/resume.pt`` and the same Miniverse run; the stored configuration
is authoritative. Requires MINIVERSE_API_TOKEN.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

from gpc_mjlab.tasks.safe_fall.rl.safe_fall_cfg import SafeFallCfg
from gpc_mjlab.tasks.safe_fall.rl.safe_fall_run import SafeFallRun
from gpc_mjlab.tasks.tracking.rl.stage1_run import env_device


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("--prior", type=Path, required=True, help="Stage 2 policy checkpoint")
  p.add_argument("--motions", type=Path, required=True, help="prepared motion archive")
  p.add_argument("--starts", type=Path, required=True, help="joystick-rollout start bank")
  p.add_argument("--run-dir", type=Path, required=True)
  p.add_argument("--iterations", type=int, required=True, help="stop after this iteration")
  p.add_argument("--device", default=env_device())
  p.add_argument("--set", nargs="*", default=[], help="SafeFallCfg overrides, key=json")
  args = p.parse_args()
  names = {f.name for f in fields(SafeFallCfg)}
  overrides = {}
  for pair in args.set:
    key, value = pair.split("=", 1)
    if key not in names:
      raise SystemExit(f"unknown SafeFallCfg field {key}")
    overrides[key] = json.loads(value)
  config_path = args.run_dir / "config.json"
  if config_path.exists():
    cfg = SafeFallCfg.from_dict(json.loads(config_path.read_text()))
    if any(getattr(cfg, k) != v for k, v in overrides.items()):
      raise SystemExit(f"overrides differ from stored config {config_path}")
  else:
    cfg = SafeFallCfg(**overrides)
    cfg.validate()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(cfg.to_dict(), indent=2))
  run = SafeFallRun(
    cfg, args.prior, args.motions, args.starts, args.run_dir, args.device, args.run_dir.name
  )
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
