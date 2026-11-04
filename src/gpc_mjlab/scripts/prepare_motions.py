"""Download, verify and convert the pinned 50-hour corpus to 50 Hz references."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
import torch

from gpc_mjlab.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from gpc_mjlab.tasks.tracking.mdp.motion_library import (
  POLICY_HZ,
  SOURCE_HZ,
  resample_shard,
  split_of,
)

REPO = "dollhouserobotics/bones-seed-50hrs-dollhouse-g1"
REVISION = "7dae6da0c589375dd9e5d8d1a1c4bdc132333d8c"
VAL_PERCENT = 5


def sha256(path: Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as f:
    while chunk := f.read(1 << 24):
      h.update(chunk)
  return h.hexdigest()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--source", type=Path, required=True, help="download/cache directory")
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--skip-download", action="store_true")
  args = parser.parse_args()
  if not args.skip_download:
    from huggingface_hub import snapshot_download

    snapshot_download(REPO, repo_type="dataset", revision=REVISION, local_dir=args.source)
  sums = dict(
    reversed(line.split()) for line in (args.source / "SHA256SUMS").read_text().splitlines()
  )
  checks = {}
  for name, expected in sums.items():
    actual = sha256(args.source / name)
    if actual != expected:
      raise RuntimeError(f"{name}: sha256 {actual} != {expected}")
    checks[name] = actual
  manifest = json.loads((args.source / "manifest.json").read_text())
  records = manifest["training"]["motions"]

  model = mujoco.MjModel.from_xml_path(str(G1.mjcf_path()))
  tree = [model.joint(i).name for i in range(1, model.njnt)]
  tree_to_action = np.array([tree.index(n) for n in G1.ACTION_JOINT_NAMES])

  args.output.mkdir(parents=True, exist_ok=True)
  qpos_all, qvel_all, clips = [], [], []
  offset = 0
  for shard in sorted({r["shard"] for r in records}):
    shard_records = sorted(
      (r for r in records if r["shard"] == shard), key=lambda r: r["outputIndex"]
    )
    data = torch.load(args.source / f"chunk_{shard:02d}.pt", mmap=True, weights_only=True)
    dt = data["motion_dt"].numpy()
    if not np.allclose(dt, 1 / SOURCE_HZ):
      raise ValueError("unexpected source rate")
    if tuple(data["dps"].shape[1:]) != (27,) or tuple(data["gts"].shape[1:]) != (32, 3):
      raise ValueError("unexpected source layout")
    names = data["motion_files"]
    for r in shard_records:
      if Path(names[r["outputIndex"]]).name != Path(r["sourceName"]).name:
        raise ValueError(f"manifest/shard name mismatch at {r['outputIndex']}")
    qp, qv, frames = resample_shard(data, tree_to_action, shard_records)
    for r, p, v, m in zip(shard_records, qp, qv, frames, strict=True):
      group = r["filename"].removesuffix("_M")
      clips.append(
        dict(
          name=r["filename"],
          group=group,
          split=split_of(group, VAL_PERCENT),
          offset=offset,
          frames=m,
          category=r["category"],
          mirror=r["isMirror"],
          shard=shard,
          sourceIndex=r["sourceIndex"],
          outputIndex=r["outputIndex"],
          description=r.get("description", ""),
        )
      )
      offset += m
      qpos_all.append(p)
      qvel_all.append(v)
    del data
  qpos = np.concatenate(qpos_all)
  qvel = np.concatenate(qvel_all)
  np.save(args.output / "qpos.npy", qpos)
  np.save(args.output / "qvel.npy", qvel)
  (args.output / "clips.json").write_text(json.dumps(clips))
  groups = {s: {c["group"] for c in clips if c["split"] == s} for s in ("train", "val")}
  if groups["train"] & groups["val"]:
    raise RuntimeError("train/validation source groups overlap")
  seconds = Counter()
  counts = Counter()
  for c in clips:
    seconds[c["split"]] += (c["frames"] - 1) / POLICY_HZ
    counts[c["split"]] += 1
  out = dict(
    dataset=REPO,
    revision=REVISION,
    sourceChecksums=checks,
    sourceRate=SOURCE_HZ,
    policyRate=POLICY_HZ,
    jointOrder=list(G1.ACTION_JOINT_NAMES),
    sourceJointOrder=tree,
    stateLayout="qpos: pelvis pos3, wxyz4, joints27; qvel: lin3 world, ang3 body, joints27",
    splitRule=f"sha256(filename without _M)[:8] mod 100 < {VAL_PERCENT} -> val",
    clips={k: counts[k] for k in counts},
    hours={k: seconds[k] / 3600 for k in seconds},
    sourceGroups={k: len(v) for k, v in groups.items()},
    excludedClips=[],
    qposSha256=sha256(args.output / "qpos.npy"),
    qvelSha256=sha256(args.output / "qvel.npy"),
    clipsSha256=sha256(args.output / "clips.json"),
  )
  (args.output / "manifest.json").write_text(json.dumps(out, indent=2))
  print(json.dumps({k: v for k, v in out.items() if k != "sourceChecksums"}, indent=2))


if __name__ == "__main__":
  main()
