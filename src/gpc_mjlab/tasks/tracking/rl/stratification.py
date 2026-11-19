"""Stage 1.5 stratification: segment motions, evaluate the frozen Stage 1 tracker.

Every prepared source motion is cut into clips of at most ``clip_seconds``
(ER Section IV-C). Motions up to that length stay whole. Longer motions get
consecutive full-length clips from frame 0; if frames remain after the last full
clip, one more full-length clip is aligned to the motion end and overlaps its
predecessor (``overlap_frames``). Every frame is covered, no clip exceeds the
limit and no short tail fragment is created or dropped. Clips inherit their
source's split, group and category, so source-motion split membership holds.

Each clip is rolled out ``rollouts`` times from its first frame in a dedicated
MJLab environment with the Stage 1 reset perturbation, physical randomization
and sensor noise, using deterministic tracker outputs without collection noise.
A rollout succeeds if it reaches the clip end without a SuperMimic physical
failure. Clips with at least ``min_successes`` successes are mastered; the rest
are challenging. The manifest stores per-rollout seeds and outcomes, the frozen
Stage 1 checkpoint identity and the source corpus identity.

The stratification run uses its own environment and forks the global RNG, so it
cannot alter any training episode, sampler or counter. ``rollout_clips`` is
also the Stage 1.5 evaluation protocol and is checked against the training-state
fingerprint there.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import torch

from gpc_mjlab.rl.networks import tracker_weights
from gpc_mjlab.tasks.tracking.mdp import rewards as R
from gpc_mjlab.tasks.tracking.mdp.motion_library import POLICY_HZ, MotionLibrary
from gpc_mjlab.tasks.tracking.rl import export as E
from gpc_mjlab.tasks.tracking.rl.real_env import RealEnv

SCHEMA = "gpc-mjlab/stage15-stratification/v1"
INIT_KEYS = (
  "tracker",
  "world",
  "critic",
  "opt_world",
  "opt_actor",
  "opt_critic",
  "cfg",
  "iteration",
  "vector_steps",
)
ROLES = ("challenging", "mastered")


def state_digest(state_dict: dict) -> str:
  """Content digest of a module state dict (key names, dtypes, shapes, values)."""
  h = hashlib.sha256()
  for k in sorted(state_dict):
    v = state_dict[k].detach().contiguous().cpu()
    h.update(f"{k}:{v.dtype}:{tuple(v.shape)};".encode())
    h.update(v.numpy().tobytes())
  return h.hexdigest()


def freeze_stage1(source: Path, out: Path) -> dict:
  """Copy the networks/optimizer state of a Stage 1 ``resume.pt`` to an immutable file.

  Stage 1 overwrites ``resume.pt`` in place and its policy checkpoints lack
  the world model and critic, so Stage 1.5 initializes from this frozen copy
  (without the Stage 1 replay, sampler and RNG, which do not carry over).
  """
  state = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
  if state.get("stage", "1") != "1":
    raise ValueError(f"{source} is a stage {state['stage']} checkpoint, not Stage 1")
  missing = [k for k in INIT_KEYS if k not in state]
  if missing:
    raise ValueError(
      f"{source} lacks {missing}; initialize from a Stage 1 resume.pt, not a policy checkpoint"
    )
  frozen = {k: state[k] for k in INIT_KEYS} | {
    "stage": "1",
    "source": {"path": str(Path(source).resolve()), "sha256": E.sha256(source)},
  }
  frozen["ema"] = state.get("ema")
  out.parent.mkdir(parents=True, exist_ok=True)
  tmp = out.with_suffix(".tmp")
  torch.save(frozen, tmp)
  tmp.replace(out)
  return {
    "path": str(out),
    "sha256": E.sha256(out),
    "iteration": int(frozen["iteration"]),
    "tracker_digest": state_digest(tracker_weights(frozen)),
    "source": frozen["source"],
  }


def segment_clips(clips: list[dict], clip_frames: int) -> list[dict]:
  """Clips of at most ``clip_frames`` policy steps (``clip_frames + 1`` frames)."""
  out = []
  for c in clips:
    last = c["frames"] - 1
    if last <= clip_frames:
      starts = [0]
    else:
      starts = list(range(0, last - clip_frames + 1, clip_frames))
      if starts[-1] + clip_frames < last:
        starts.append(last - clip_frames)
    prev_end = None
    for s in starts:
      steps = min(clip_frames, last - s)
      out.append(
        dict(
          name=f"{c['name']}@{s}",
          source=c["name"],
          source_start=s,
          offset=c["offset"] + s,
          frames=steps + 1,
          overlap_frames=0 if prev_end is None else max(0, prev_end - s + 1),
          split=c["split"],
          group=c["group"],
          category=c["category"],
          mirror=c["mirror"],
        )
      )
      prev_end = s + steps
  return out


def write_library(motions: Path, clips: list[dict], out: Path) -> Path:
  """A prepared-motion directory whose clips are segments of ``motions``.

  The reference arrays are symlinked, not copied; ``MotionLibrary`` reads the
  clip offsets and lengths from ``clips.json``.
  """
  if out.exists():
    shutil.rmtree(out)
  out.mkdir(parents=True)
  for name in ("qpos.npy", "qvel.npy"):
    (out / name).symlink_to((Path(motions) / name).resolve())
  shutil.copy2(Path(motions) / "manifest.json", out / "manifest.json")
  (out / "clips.json").write_text(json.dumps(clips))
  return out


def corpus_identity(motions: Path) -> dict:
  manifest = json.loads((Path(motions) / "manifest.json").read_text())
  return {
    "prepared_manifest_sha256": E.sha256(Path(motions) / "manifest.json"),
    "dataset": manifest.get("dataset"),
    "revision": manifest.get("revision"),
    "qposSha256": manifest.get("qposSha256"),
    "qvelSha256": manifest.get("qvelSha256"),
    "clipsSha256": manifest.get("clipsSha256"),
  }


@torch.no_grad()
def rollout_clips(
  policy, env: RealEnv, clips: torch.Tensor, seed: int, action_clip: float, record: bool = False
) -> dict:
  """Deterministic rollouts of ``env.lib`` clips from frame 0, one per env.

  Runs until each env fails or completes its clip. The global RNG is forked
  and seeded with ``seed``, so equal seeds give equal reset perturbations,
  physical randomization and sensor noise regardless of the policy.
  """
  device = env.device
  devices = [torch.device(device)] if str(device).startswith("cuda") else []
  n = env.num_envs
  lengths = env.lib.lengths[clips]
  out: dict = {}
  with torch.random.fork_rng(devices=devices):
    torch.manual_seed(seed)
    env.reset(assignment=(clips, torch.zeros_like(clips)))
    alive = torch.ones(n, dtype=torch.bool, device=device)
    failed, completed = torch.zeros_like(alive), torch.zeros_like(alive)
    steps = torch.zeros(n, device=device)
    acc: dict[str, torch.Tensor] = {}
    keys = ("state", "action", "next_state", "context", "clip", "frame")
    traj: dict[str, list] = {k: [] for k in (*keys, "alive", "reward", "prev_action")}
    for _ in range(int(lengths.max()) - 1):
      prev = env.prev_action.clone()
      _, features, history = env.policy_inputs()
      action = policy(features, history).clamp(-action_clip, action_clip)
      result = env.step(action, auto_reset=False)
      tr, info = result["transition"], result["info"]
      m = alive.float()
      steps += m
      vals = {
        "reward": info["reward"],
        "saturation": info["saturation"],
        **{k: v for k, v in info["terms"].items() if k.startswith("err_")},
      }
      for k, v in vals.items():
        acc[k] = acc.get(k, torch.zeros(n, device=device)) + v * m
      if record:
        for k in keys:
          traj[k].append(tr[k])
        traj["alive"].append(alive.clone())
        traj["reward"].append(info["reward"])
        traj["prev_action"].append(prev)
      failed |= alive & tr["failure"]
      completed |= alive & tr["clip_end"]
      alive &= ~info["done"]
      if not alive.any():
        break
    out = dict(
      success=completed & ~failed,
      failed=failed,
      steps=steps,
      available=(lengths - 1).float(),
      normalized_return=acc["reward"] / (R.MAX_REWARD * (lengths - 1).clamp_min(1).float()),
      means={k: v / steps.clamp_min(1) for k, v in acc.items()},
    )
    if record:
      out["traj"] = {k: torch.stack(v) for k, v in traj.items()}
  return out


def stratify(
  tracker,
  env: RealEnv,
  rollouts: int,
  seed: int,
  action_clip: float,
  log_every: int = 10,
) -> list[list[dict]]:
  """Per-clip outcome lists for ``rollouts`` rollouts of every clip of ``env.lib``.

  Rows (clip, rollout) fill env slots in order; unused slots of the last
  batch replay clip 0 and are discarded. Batch ``b`` uses seed ``seed + b``.
  """
  lib, n = env.lib, env.num_envs
  rows = [(c, r) for c in range(lib.num_clips) for r in range(rollouts)]
  results: list[list[dict]] = [[] for _ in range(lib.num_clips)]
  batches = (len(rows) + n - 1) // n
  t0 = time.time()
  for b in range(batches):
    chunk = rows[b * n : (b + 1) * n]
    clips = torch.zeros(n, dtype=torch.long, device=env.device)
    clips[: len(chunk)] = torch.tensor([c for c, _ in chunk], device=env.device)
    out = rollout_clips(tracker, env, clips, seed + b, action_clip)
    for slot, (c, r) in enumerate(chunk):
      results[c].append(
        dict(
          rollout=r,
          batch_seed=seed + b,
          env_slot=slot,
          success=bool(out["success"][slot]),
          failed=bool(out["failed"][slot]),
          steps=int(out["steps"][slot]),
          normalized_return=round(float(out["normalized_return"][slot]), 6),
        )
      )
    if (b + 1) % log_every == 0 or b + 1 == batches:
      print(f"[stratify] batch {b + 1}/{batches} {time.time() - t0:.0f}s", flush=True)
  return results


def load_manifest(path: Path) -> tuple[dict, str]:
  manifest = json.loads(Path(path).read_text())
  if manifest.get("schema") != SCHEMA:
    raise ValueError(f"{path} is not a Stage 1.5 stratification manifest")
  return manifest, E.sha256(path)


def role_clips(manifest: dict, split: str, role: str) -> list[dict]:
  return [c for c in manifest["clips"] if c["split"] == split and c["role"] == role]


def _by_hash(clips: list[dict]) -> list[dict]:
  return sorted(clips, key=lambda c: hashlib.sha256(c["name"].encode()).hexdigest())


def evaluation_groups(manifest: dict, per_group: int) -> dict[tuple[str, str], list[dict]]:
  """Fixed per-(split, role) evaluation clips, a deterministic name-hash sample."""
  return {
    (split, role): _by_hash(role_clips(manifest, split, role))[:per_group]
    for split in ("train", "val")
    for role in ROLES
  }


def example_clips(manifest: dict, per_role: int, min_seconds: float = 4.0) -> list[dict]:
  """Switcher references per role: validation clips first, then training clips."""
  out = []
  for role in ROLES:
    pool = []
    for split in ("val", "train"):
      group = [
        c for c in role_clips(manifest, split, role) if c["frames"] > min_seconds * POLICY_HZ
      ]
      pool += _by_hash(group)
    out += pool[:per_role]
  return out


def example_library(motions: Path, clips: list[dict], out: Path, device: str) -> MotionLibrary:
  """Library whose clip names are switcher labels, e.g. ``challenging | name``."""
  labeled = [dict(c, name=f"{c['role']} | {c['name']}") for c in clips]
  write_library(motions, labeled, out)
  return MotionLibrary(out, device, clip_names=[c["name"] for c in labeled])
