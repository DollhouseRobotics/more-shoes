"""Head-model training run: data, optimization, held-out evaluation, Miniverse run.

The run directory is a Miniverse run directory (``telemetry``). Its base
bundle (``bundle/source.mini``) holds the frozen 25-DoF Stage 1 tracker and
the head model; each published checkpoint replaces ``head`` and repeats the
base's ``tracker``. ``config.json`` holds the resolved configuration and
``miniverse.json`` the provenance: code and dependency revisions, the dataset
manifest, the tracker identity, the robot asset and the hardware. Runs take
minutes, so there is no resume: rerun into a new directory.

Held-out scores (``evaluate``) are R² and MAE per joint over all held-out
frames and per motion type, for the raw output and for the deployed filtered
target (``head.filter_sequence``), plus the RMS jerk of the filtered target
against the reference head's jerk on the same clips.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata as md
import json
import math
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from gpc_mjlab.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from gpc_mjlab.rl import head as H
from gpc_mjlab.tasks.tracking.mdp import observations as O
from gpc_mjlab.tasks.tracking.mdp.motion_library import POLICY_HZ, MotionLibrary
from gpc_mjlab.tasks.tracking.rl import export as E
from gpc_mjlab.tasks.tracking.rl import head_export as X
from gpc_mjlab.tasks.tracking.rl.head_data import TYPES, HeadData, load_tracker
from gpc_mjlab.tasks.tracking.rl.stage1 import build_kinematics
from gpc_mjlab.tasks.tracking.rl.telemetry import CheckpointPublisher, Telemetry

REPO_ROOT = Path(__file__).resolve().parents[5]
JOINTS = ("pan", "tilt")


@dataclass
class HeadCfg:
  arch: str = "mlp"  # mlp | conv
  frames: int = 10  # history frames
  stride: int = 5  # policy steps between history frames (10 x 5 = 1 s)
  codes: bool = False  # add the 16 FSQ codes / 3
  width: int = 256
  steps: int = 40000
  batch: int = 4096
  lr: float = 1e-3
  weight_decay: float = 1e-4
  sensor_noise: bool = True  # SM Table A.1 uniform noise on body frames
  rollout_share: float = 0.0  # share of each batch drawn from simulator rollout frames
  eval_interval: int = 2500
  checkpoint_interval: int = 10000
  seed: int = 1

  def to_dict(self) -> dict:
    return asdict(self)


def _git(*args: str) -> str:
  try:
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()
  except Exception:
    return "unknown"


def provenance(cfg: HeadCfg, data: HeadData, rollout: HeadData | None, device: str) -> dict:
  source = hashlib.sha256()
  for path in sorted((REPO_ROOT / "src").rglob("*.py")):
    source.update(str(path.relative_to(REPO_ROOT)).encode() + b"\0" + path.read_bytes() + b"\0")
  hw: dict = {"host": platform.node(), "python": sys.version.split()[0], "device": device}
  if device.startswith("cuda"):
    hw["gpu"] = torch.cuda.get_device_name(device)
  deps = {}
  for p in ("mjlab", "mujoco", "torch", "miniverse-sdk", "dollhouse-robots", "onnx", "onnxruntime"):
    try:
      deps[p] = md.version(p)
    except md.PackageNotFoundError:
      pass
  return {
    "stage": "head",
    "cfg": cfg.to_dict(),
    "seeds": {"train": cfg.seed},
    "code": {
      "git_commit": _git("rev-parse", "HEAD"),
      "git_dirty": bool(_git("status", "--porcelain", "--", "src", "pyproject.toml", "uv.lock")),
      "python_source_sha256": source.hexdigest(),
      "uv_lock_sha256": E.sha256(REPO_ROOT / "uv.lock"),
    },
    "dependencies": deps,
    "dataset": data.meta,
    "rollout_dataset": rollout.meta if rollout is not None else None,
    "robot": {
      "id": G1.ROBOT_ID,
      "robots_revision": G1.ROBOTS_REVISION,
      "mjcf_sha256": G1.MJCF_SHA256,
    },
    "hardware": hw,
  }


def example_clips(data: HeadData) -> list[str]:
  """Deterministic held-out switcher references: two turns, a getup, a crouch,
  locomotion, a floor motion and a gesture (first non-mirrored clip of 3-12 s
  by name hash for each)."""
  picks = (
    ("turns", lambda n, c: c == "bones-15h-basic/turns", 2),
    ("getup", lambda n, c: c == "g1-getups/g1-getups", 1),
    ("crouch", lambda n, c: "crouch" in n.lower(), 1),
    ("locomotion", lambda n, c: c == "bones-15h-basic/locomotion", 1),
    ("floor", lambda n, c: c == "bones-floor/bones-floor" and "crouch" not in n.lower(), 1),
    ("gesture", lambda n, c: c == "bones-advanced/gestures_comms_pointing", 1),
  )
  val = data.val.tolist()
  lengths = data.lengths.tolist()
  out = []
  for _, keep, count in picks:
    pool = [
      n
      for n, c, v, m in zip(data.names, data.categories, val, lengths, strict=True)
      if v and not n.endswith("_M") and keep(n, c) and 3 * POLICY_HZ <= m <= 12 * POLICY_HZ
    ]
    pool.sort(key=lambda n: hashlib.sha256(n.encode()).hexdigest())
    out += [n for n in pool if n not in out][:count]
  return out


def head_inputs(data: HeadData, rows: torch.Tensor, cfg: HeadCfg):
  return data.history(rows, cfg.frames, cfg.stride), data.codes[rows] if cfg.codes else None


@torch.no_grad()
def predict(model: H.HeadModel, data: HeadData, rows: torch.Tensor, cfg: HeadCfg) -> torch.Tensor:
  out = [model(*head_inputs(data, r, cfg)) for r in rows.split(1 << 15)]
  return torch.cat(out)


def scores(pred: torch.Tensor, target: torch.Tensor, kind: torch.Tensor, prefix: str) -> dict:
  """R² (against each subset's own mean) and MAE per joint, overall and per type."""
  out = {}
  for name, sel in [("all", None), *[(t, kind == i) for i, t in enumerate(TYPES)]]:
    p, y = (pred, target) if sel is None else (pred[sel], target[sel])
    if len(y) < 2:
      continue
    r2 = 1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
    mae = (p - y).abs().mean(0)
    for j, jn in enumerate(JOINTS):
      out[f"{prefix}/{name}/r2_{jn}"] = float(r2[j])
      out[f"{prefix}/{name}/mae_{jn}_rad"] = float(mae[j])
  return out


def jerk_rms(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
  """RMS third-difference jerk (rad/s^3) per joint over padded (C, T, 2) sequences."""
  j = (x[:, 3:] - 3 * x[:, 2:-1] + 3 * x[:, 1:-2] - x[:, :-3]) * POLICY_HZ**3
  valid = torch.arange(j.shape[1], device=x.device)[None] < (lengths[:, None] - 3)
  return ((j**2) * valid[..., None]).sum((0, 1)).div(valid.sum()).sqrt()


def padded(values: torch.Tensor, data: HeadData, clips: torch.Tensor) -> torch.Tensor:
  """(C, Tmax, 2) of per-row ``values`` (rows of the held-out clips, in order)."""
  lengths = data.lengths[clips]
  out = values.new_zeros(len(clips), int(lengths.max()), 2)
  starts = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)[:-1]))
  t = torch.arange(len(values), device=values.device) - torch.repeat_interleave(starts, lengths)
  out[torch.repeat_interleave(torch.arange(len(clips), device=values.device), lengths), t] = values
  return out


@torch.no_grad()
def evaluate(model: H.HeadModel, data: HeadData, cfg: HeadCfg, prefix: str, full: bool) -> dict:
  model.eval()
  rows = data.val_rows
  pred, target, kind = predict(model, data, rows, cfg), data.target[rows], data.row_kind[rows]
  out = scores(pred, target, kind, f"{prefix}/raw")
  if full:
    clips = torch.nonzero(data.val)[:, 0]
    lengths = data.lengths[clips]
    filt = H.filter_sequence(padded(pred, data, clips))
    valid = torch.arange(filt.shape[1], device=filt.device)[None] < lengths[:, None]
    out |= scores(filt[valid], target, kind, f"{prefix}/filtered")
    ref_j, pred_j = jerk_rms(padded(target, data, clips), lengths), jerk_rms(filt, lengths)
    for j, jn in enumerate(JOINTS):
      out[f"{prefix}/smooth/jerk_rms_{jn}_filtered"] = float(pred_j[j])
      out[f"{prefix}/smooth/jerk_rms_{jn}_reference"] = float(ref_j[j])
      out[f"{prefix}/smooth/jerk_ratio_{jn}"] = float(pred_j[j] / ref_j[j])
  model.train()
  return out


class HeadRun:
  def __init__(
    self,
    cfg: HeadCfg,
    data_path: Path,
    motions: Path,
    tracker_path: Path,
    run_dir: Path,
    device: str,
    rollout_path: Path | None = None,
  ):
    self.cfg, self.device, self.run_dir = cfg, device, Path(run_dir)
    if self.run_dir.exists():
      raise FileExistsError(f"{run_dir} exists; head runs do not resume")
    torch.manual_seed(cfg.seed)
    self.data = HeadData(data_path, device)
    self.rollout = HeadData(rollout_path, device) if rollout_path else None
    if (cfg.rollout_share > 0) != (self.rollout is not None):
      raise ValueError("rollout_share > 0 needs --rollout and vice versa")
    self.model = H.HeadModel(cfg.frames, cfg.codes, cfg.arch, cfg.width).to(device)
    sample = self.data.train_rows[
      torch.randint(len(self.data.train_rows), (1 << 20,), device=device)
    ]
    self.model.frame_norm.fit(self.data.frames[sample])
    self.model.target_norm.fit(self.data.target[sample])
    self.tracker_path, self.motions = Path(tracker_path), Path(motions)
    self.run_dir.mkdir(parents=True)
    self.prov = provenance(cfg, self.data, self.rollout, device)
    self.prov["tracker"] = {"path": str(tracker_path), "sha256": self.data.meta["tracker_sha256"]}
    (self.run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    self.examples = example_clips(self.data)
    self.prov["examples"] = self.examples
    self.base = self._base_bundle()
    self.prov["bundle"] = self.base
    (self.run_dir / "miniverse.json").write_text(json.dumps(self.prov, indent=2))
    self.telemetry = Telemetry(self.run_dir, f"gpc-mjlab head {self.run_dir.name}")
    self.publisher = CheckpointPublisher(self.run_dir, self.telemetry.run)

  def head_graph(self) -> H.HeadGraph:
    default_q = torch.tensor([G1.DEFAULT_JOINT_POS[n] for n in G1.ACTION_JOINT_NAMES])
    return H.HeadGraph(copy.deepcopy(self.model).cpu().eval(), self.cfg.stride, default_q)

  def _ref_head(self) -> list:
    lib = MotionLibrary(self.motions, "cpu", clip_names=self.examples)
    out = []
    for c in range(lib.num_clips):
      rows = torch.arange(int(lib.offsets[c]), int(lib.offsets[c] + lib.lengths[c]))
      head = lib.qpos[rows[:: X.REF_HEAD_EVERY], 7 + 25 : 7 + 27]
      out.append([[round(float(v), 3) for v in r] for r in head])
    return out

  def _base_bundle(self) -> dict:
    tracker, _, tcfg = load_tracker(self.tracker_path, "cpu")
    _, kin_torso = build_kinematics("cpu")
    examples = X.zeroed_examples(self.motions, self.examples)
    offsets = tuple(tcfg["reference_offsets"])
    tracker_graph = E.InferenceGraph(tracker, kin_torso, examples, tcfg["action_clip"], offsets)
    info = X.build_bundle(
      self.run_dir / "bundle" / "source",
      self.head_graph(),
      None,
      tracker_graph,
      examples,
      self._ref_head(),
      "gpc-head-25dof",
      {"tracker_sha256": self.data.meta["tracker_sha256"], "step": 0},
      {"stage": "head", "cfg": self.cfg.to_dict(), "examples": self.examples},
    )
    gen = torch.Generator().manual_seed(0)
    samples = []
    for i in range(16):
      m = i % examples.num_clips
      f = int(torch.randint(0, int(examples.lengths[m]), (1,), generator=gen))
      s = examples.state(torch.tensor([m]), torch.tensor([f])).float()
      s = s + 0.02 * torch.randn(s.shape, generator=gen)
      s[:, 3:7] = torch.nn.functional.normalize(s[:, 3:7], dim=-1)
      s[:, [38, 39, 65, 66]] = 0.0  # the neck view the controller passes
      j = tracker_graph.joints
      prev = 0.1 * torch.randn(1, j.num, generator=gen)
      samples.append(
        (
          s,
          0.1 * torch.randn(1, (O.HISTORY - 1) * j.obs_dim, generator=gen),
          prev,
          torch.tensor([[float(i % 4 == 0)]]),
          torch.tensor([m]),
          torch.tensor([f]),
        )
      )
    info["tracker_parity"] = E.parity(tracker_graph, Path(info["tracker_onnx"]), samples)
    info["head_parity"] = X.head_parity(self.head_graph(), Path(info["head_onnx"]))
    info["tracker_action_clip"], info["tracker_reference_offsets"] = tcfg["action_clip"], offsets
    return info

  def batch(self, n: int, source: HeadData):
    rows = source.train_rows[torch.randint(len(source.train_rows), (n,), device=self.device)]
    hist, codes = head_inputs(source, rows, self.cfg)
    if self.cfg.sensor_noise:
      hist = hist + (2 * torch.rand_like(hist) - 1) * H.noise_scale(self.device)
    return hist, codes, source.target[rows]

  def publish(self, step: int) -> dict:
    out = self.run_dir / "exports" / f"step_{step:07d}"
    graph = self.head_graph()
    path = out / "head.onnx"
    sha = X.export_head(graph, path, "gpc-head-25dof", {"step": step} | self.prov["tracker"])
    parity = X.head_parity(graph, path)
    torch.save(
      dict(model=self.model.state_dict(), cfg=self.cfg.to_dict(), step=step),
      self.run_dir / f"head_{step:07d}.pt",
    )
    models = {"tracker": self.base["tracker_onnx"], "head": str(path)}
    self.publisher.submit(dict(step=step, models=models, label=f"step-{step}", head_sha256=sha))
    return parity

  def train(self) -> dict:
    cfg = self.cfg
    opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
      opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, cfg.steps) / cfg.steps))
    )
    n_roll = round(cfg.batch * cfg.rollout_share)
    t0, seen = time.time(), 0
    for step in range(1, cfg.steps + 1):
      parts = [self.batch(cfg.batch - n_roll, self.data)]
      if n_roll:
        parts.append(self.batch(n_roll, self.rollout))
      hist = torch.cat([p[0] for p in parts])
      codes = torch.cat([p[1] for p in parts]) if cfg.codes else None
      target = torch.cat([p[2] for p in parts])
      pred = self.model(hist, codes)
      err = (pred - target) / self.model.target_norm.std
      loss = (err**2).mean()
      opt.zero_grad(set_to_none=True)
      loss.backward()
      grad = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
      opt.step()
      sched.step()
      seen += len(target)
      if step % 100 == 0:
        self.telemetry.log(
          {
            "train/loss_normalized_mse": float(loss),
            "train/mae_pan_rad": float((pred - target)[:, 0].abs().mean()),
            "train/mae_tilt_rad": float((pred - target)[:, 1].abs().mean()),
            "train/grad_norm": float(grad),
            "train/lr": sched.get_last_lr()[0],
            "perf/samples_per_s": seen / (time.time() - t0),
          },
          step,
        )
      final = step == cfg.steps
      if step % cfg.eval_interval == 0 or final:
        m = evaluate(self.model, self.data, cfg, "val", full=final)
        if self.rollout is not None:
          m |= evaluate(self.model, self.rollout, cfg, "val_rollout", full=final)
        self.telemetry.log(m, step)
        print(
          f"[{step}] loss {float(loss):.4f} val r2 pan {m['val/raw/all/r2_pan']:.3f}"
          f" tilt {m['val/raw/all/r2_tilt']:.3f}",
          flush=True,
        )
      if step % cfg.checkpoint_interval == 0 or final:
        self.telemetry.log(self.publish(step) | self.publisher.summary(), step)
    m |= {"steps": cfg.steps, "train_seconds": time.time() - t0, "samples": seen}
    m["parameters"] = sum(p.numel() for p in self.model.parameters())
    (self.run_dir / "eval.json").write_text(json.dumps(m, indent=2))
    self.telemetry.close()
    return m
