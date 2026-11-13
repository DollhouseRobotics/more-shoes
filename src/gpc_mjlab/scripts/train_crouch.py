"""Train or resume crouch CoLA RLFT on a frozen Stage 2 prior.

Example:
  gpc-train-crouch --prior runs/stage2-w1024/checkpoints/policy_0023000.pt \\
    --run-dir runs/crouch --iterations 2000
Re-running the same command resumes ``<run-dir>/resume.pt`` and the same
Miniverse run; the stored configuration is authoritative. Requires
MINIVERSE_API_TOKEN unless ``--no-miniverse`` (local metrics and exports
only; the run directory keeps that mode on resume).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

from gpc_mjlab.tasks.crouch.rl.crouch_cfg import CrouchCfg
from gpc_mjlab.tasks.crouch.rl.crouch_run import CrouchRun
from gpc_mjlab.tasks.tracking.rl.stage1_run import env_device


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("--prior", type=Path, required=True, help="Stage 2 policy checkpoint")
  p.add_argument("--run-dir", type=Path, required=True)
  p.add_argument("--iterations", type=int, required=True, help="stop after this iteration")
  p.add_argument("--device", default=env_device())
  p.add_argument("--set", nargs="*", default=[], help="CrouchCfg overrides, key=json")
  p.add_argument("--no-miniverse", action="store_true", help="offline run without Miniverse")
  args = p.parse_args()
  names = {f.name for f in fields(CrouchCfg)}
  overrides = {}
  for pair in args.set:
    key, value = pair.split("=", 1)
    if key not in names:
      raise SystemExit(f"unknown CrouchCfg field {key}")
    overrides[key] = json.loads(value)
  config_path = args.run_dir / "config.json"
  if config_path.exists():
    cfg = CrouchCfg.from_dict(json.loads(config_path.read_text()))
    if any(getattr(cfg, k) != v for k, v in overrides.items()):
      raise SystemExit(f"overrides differ from stored config {config_path}")
  else:
    cfg = CrouchCfg(**overrides)
    cfg.validate()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(cfg.to_dict(), indent=2))
  run = CrouchRun(cfg, args.prior, args.run_dir, args.device, args.run_dir.name, args.no_miniverse)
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
