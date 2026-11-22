"""Head-model dataset from a prepared head-intact motion corpus.

For every reference frame this stores the onboard body frame
(``head.body_frame`` of the reference state), the reference head pan/tilt
targets, and the 16 FSQ codes the 25-DoF Stage 1 tracker's encoder gives the
reference at that frame (``encoder_features`` with the robot on the reference,
then ``Tracker.encode``), as Stage 2 expert targets are computed. The tracker
was trained on a head-zeroed corpus, so its encoder sees the reference with
both neck channels zeroed; the head targets come from the intact channels.

Held-out split: ``sha256(group)[:8] mod 100 < val_percent`` per source group,
the corpus's own rule, so a take and its mirror stay on the same side.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from gpc_mjlab.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from gpc_mjlab.rl import head as H
from gpc_mjlab.rl.networks import Tracker, tracker_weights
from gpc_mjlab.tasks.tracking.mdp import observations as O
from gpc_mjlab.tasks.tracking.mdp.motion_library import MotionLibrary, split_of
from gpc_mjlab.tasks.tracking.rl.stage1 import build_kinematics

HEAD_STATE_COLUMNS = (13 + 25, 13 + 26, 40 + 25, 40 + 26)  # pan/tilt position, velocity
MOTION_TYPES = {
  "bones-15h-basic/turns": "turns",
  "bones-15h-basic/locomotion": "locomotion",
  "bones-advanced/advanced_locomotion": "locomotion",
  "bones-floor/bones-floor": "floor_getups",
  "g1-getups/g1-getups": "floor_getups",
  "bones-15h-basic/upper_body": "upper_body_gestures",
  "bones-advanced/gestures_comms_pointing": "upper_body_gestures",
}


TYPES = ("turns", "locomotion", "floor_getups", "upper_body_gestures", "other")


def motion_type(category: str) -> str:
  return MOTION_TYPES.get(category, "other")


def load_tracker(path: Path, device: str) -> tuple[Tracker, str, dict]:
  """EMA tracker of a 25-DoF Stage 1 checkpoint (``fixed_joints`` exactly the
  two neck joints, removed from its interface). Returns the tracker, the
  file's sha256 and its training configuration.
  """
  ck = torch.load(path, map_location="cpu", weights_only=False)
  j = O.PolicyJoints.from_stage1(ck["cfg"], device)
  if j.names != G1.ACTION_JOINT_NAMES[: H.HEAD.start]:
    raise ValueError(f"expected a tracker controlling all joints but the neck, got {j.names}")
  tracker = Tracker(j.encoder_dim, j.history_dim, j.num, joints=j)
  tracker.load_state_dict(tracker_weights(ck))
  with path.open("rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()
  return tracker.to(device).eval().requires_grad_(False), digest, ck["cfg"]


def zero_head(state: torch.Tensor) -> torch.Tensor:
  state = state.clone()
  state[..., list(HEAD_STATE_COLUMNS)] = 0.0
  return state


@torch.no_grad()
def build(motions: Path, tracker_path: Path, out: Path, val_percent: int, device: str) -> dict:
  clips = json.loads((motions / "clips.json").read_text())
  lib = MotionLibrary(motions, device)
  tracker, tracker_sha, _ = load_tracker(tracker_path, device)
  _, kin_torso = build_kinematics(device)
  default_q = torch.tensor([G1.DEFAULT_JOINT_POS[n] for n in G1.ACTION_JOINT_NAMES], device=device)
  offs = torch.tensor(O.DEFAULT_REFERENCE_OFFSETS, device=device)
  lengths = lib.lengths
  total = int(lengths.sum())
  clip_of_row = torch.repeat_interleave(torch.arange(lib.num_clips, device=device), lengths)
  frame_of_row = torch.arange(total, device=device) - lib.offsets[clip_of_row]
  frames = torch.empty(total, H.FRAME_DIM)
  target = torch.empty(total, 2)
  codes = torch.empty(total, 16, dtype=torch.int8)
  for lo in range(0, total, 1 << 16):
    c, f = clip_of_row[lo : lo + (1 << 16)], frame_of_row[lo : lo + (1 << 16)]
    ref = lib.state(c, f).float()
    frames[lo : lo + len(c)] = H.body_frame(ref, default_q).cpu()
    target[lo : lo + len(c)] = ref[:, 13 + 25 : 13 + 27].cpu()
    now = zero_head(ref)
    fut = zero_head(lib.state(c[:, None], f[:, None] + offs).float())
    _, code, _ = tracker.encode(O.encoder_features(kin_torso, now, now, fut, tracker.joints))
    codes[lo : lo + len(c)] = code.to(torch.int8).cpu()
  split = [split_of(c["group"], val_percent) for c in clips]
  meta = dict(
    motions=str(motions),
    manifest_sha256=hashlib.sha256((motions / "manifest.json").read_bytes()).hexdigest(),
    corpus={
      k: json.loads((motions / "manifest.json").read_text())[k]
      for k in ("clips", "hours", "qposSha256", "qvelSha256", "clipsSha256")
    },
    tracker=str(tracker_path),
    tracker_sha256=tracker_sha,
    tracker_weights="ema, neck joints removed from the interface",
    codes_rule="Tracker.encode(encoder_features(ref, ref, ref_future)) with neck channels zeroed",
    split_rule=f"sha256(group)[:8] mod 100 < {val_percent} -> val",
    val_percent=val_percent,
    rows=total,
    clips=len(clips),
    val_clips=split.count("val"),
    val_groups=len({c["group"] for c, s in zip(clips, split, strict=True) if s == "val"}),
    train_groups=len({c["group"] for c, s in zip(clips, split, strict=True) if s == "train"}),
    frame_layout="body joint pos - default (25), body joint vel (25), pelvis gyro (3), gravity (3)",
  )
  out.mkdir(parents=True, exist_ok=True)
  torch.save(
    dict(
      frames=frames,
      target=target,
      codes=codes,
      lengths=lengths.cpu(),
      offsets=lib.offsets.cpu(),
      split=torch.tensor([s == "val" for s in split]),
      names=[c["name"] for c in clips],
      categories=[c["category"] for c in clips],
      meta=meta,
    ),
    out / "dataset.pt",
  )
  (out / "dataset.json").write_text(json.dumps(meta, indent=2))
  return meta


class HeadData:
  """The dataset on one device, with history gathering and per-clip row ranges."""

  def __init__(self, path: Path, device: str):
    d = torch.load(path, map_location="cpu", weights_only=False)
    self.meta, self.names, self.categories = d["meta"], d["names"], d["categories"]
    self.types = [motion_type(c) for c in self.categories]
    self.device = device
    self.frames = d["frames"].to(device)
    self.target = d["target"].to(device)
    self.codes = d["codes"].to(device)
    self.lengths, self.offsets = d["lengths"].to(device), d["offsets"].to(device)
    self.val = d["split"].to(device)
    self.clip_of_row = torch.repeat_interleave(
      torch.arange(len(self.names), device=device), self.lengths
    )
    self.kind = torch.tensor([TYPES.index(t) for t in self.types], device=device)
    self.row_kind = self.kind[self.clip_of_row]
    self.row_val = self.val[self.clip_of_row]
    self.train_rows = torch.nonzero(~self.row_val)[:, 0]
    self.val_rows = torch.nonzero(self.row_val)[:, 0]

  def history(self, rows: torch.Tensor, frames: int, stride: int) -> torch.Tensor:
    """(B, frames, 56) oldest first; frames before the clip start hold the first frame,
    as a controller fills its buffer on reset."""
    start = self.offsets[self.clip_of_row[rows]]
    taps = torch.arange(frames - 1, -1, -1, device=rows.device) * stride
    idx = torch.maximum(rows[:, None] - taps, start[:, None])
    return self.frames[idx]

  def clip_rows(self, clip: int) -> torch.Tensor:
    o, n = int(self.offsets[clip]), int(self.lengths[clip])
    return torch.arange(o, o + n, device=self.device)
