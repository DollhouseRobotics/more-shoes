"""Train a head model (body-to-head regressor for the 25-DoF GPC's two neck joints).

Build the dataset once from a head-intact prepared corpus (no --zero-joints)
and the 25-DoF Stage 1 tracker, then train variants into new run directories:
  gpc-train-head --build-data data/head --motions data/motions-head \\
    --tracker tracker.pt --val-percent 10
  gpc-train-head --data data/head/dataset.pt --motions data/motions-head \\
    --tracker tracker.pt --run-dir runs/head-mlp-codes --set codes=true
Each run is a local Miniverse run (view with ``miniverse serve`` on its parent).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

import torch

from gpc_mjlab.tasks.tracking.rl.head_train import HeadCfg, HeadRun


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("--motions", type=Path, required=True, help="head-intact prepared corpus")
  p.add_argument("--tracker", type=Path, required=True, help="25-DoF Stage 1 checkpoint")
  p.add_argument("--build-data", type=Path, help="write dataset.pt into this directory and exit")
  p.add_argument("--val-percent", type=int, default=10)
  p.add_argument("--data", type=Path, help="dataset.pt")
  p.add_argument("--rollout", type=Path, help="simulator rollout dataset.pt (gpc-evaluate-head)")
  p.add_argument("--run-dir", type=Path)
  p.add_argument("--set", nargs="*", default=[], metavar="KEY=JSON")
  args = p.parse_args()
  device = "cuda" if torch.cuda.is_available() else "cpu"
  if args.build_data:
    from gpc_mjlab.tasks.tracking.rl.head_data import build

    meta = build(args.motions, args.tracker, args.build_data, args.val_percent, device)
    print(json.dumps(meta, indent=2))
    return
  if args.data is None or args.run_dir is None:
    p.error("--data and --run-dir are required for training")
  names = {f.name for f in fields(HeadCfg)}
  overrides = {}
  for pair in args.set:
    key, value = pair.split("=", 1)
    if key not in names:
      raise KeyError(f"unknown HeadCfg field {key}")
    overrides[key] = json.loads(value)
  run = HeadRun(
    HeadCfg(**overrides), args.data, args.motions, args.tracker, args.run_dir, device, args.rollout
  )
  print(json.dumps(run.train(), indent=2))


if __name__ == "__main__":
  main()
