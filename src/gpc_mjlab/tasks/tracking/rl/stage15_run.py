"""Stage 1.5 run lifecycle: Miniverse run, loop, checkpoints and resume.

Reuses ``Stage1Run``'s loop, telemetry, evaluation logging, native and
resumable checkpoints and per-checkpoint ONNX export/parity/publication. Only
the trainer, the Miniverse binding and the switcher references differ: the
references are role-labeled mastered and challenging clips from the
stratification manifest, fixed in the binding so a resumed run keeps them.
"""

from __future__ import annotations

import json
import time
from dataclasses import fields
from pathlib import Path

from gpc_mjlab.tasks.tracking.rl import export as E
from gpc_mjlab.tasks.tracking.rl import stratification as S
from gpc_mjlab.tasks.tracking.rl.stage1_run import (
  ORGANIZATION_ID,
  Stage1Run,
  provenance,
  upload_bundle,
)
from gpc_mjlab.tasks.tracking.rl.stage15 import Stage15Trainer
from gpc_mjlab.tasks.tracking.rl.stage15_cfg import Stage15Cfg
from gpc_mjlab.tasks.tracking.rl.telemetry import CheckpointPublisher, Telemetry, client

BUNDLE_NAME = "GPC Stage 1.5 refined tracker"


def load_cfg(d: dict) -> Stage15Cfg:
  d = dict(d)
  d["actor_betas"] = tuple(d["actor_betas"])
  d["example_clips"] = tuple(d.get("example_clips", ()))
  return Stage15Cfg(**d)


def parse_overrides(pairs: list[str]) -> dict:
  names = {f.name for f in fields(Stage15Cfg)}
  out = {}
  for pair in pairs:
    key, value = pair.split("=", 1)
    if key not in names:
      raise KeyError(f"unknown Stage15Cfg field {key}")
    out[key] = tuple(value.split(",")) if key == "example_clips" else json.loads(value)
  return out


class Stage15Run(Stage1Run):
  def __init__(
    self,
    cfg: Stage15Cfg,
    motions: Path,
    stratification: Path,
    init: Path,
    run_dir: Path,
    device: str,
    name: str,
  ):
    self.cfg, self.motions, self.run_dir, self.device = cfg, Path(motions), Path(run_dir), device
    self.run_dir.mkdir(parents=True, exist_ok=True)
    self.job_id = name
    self.stratification = Path(stratification)
    self.trainer = Stage15Trainer(
      cfg, self.motions, self.stratification, init, self.run_dir, device
    )
    self.binding_path = self.run_dir / "miniverse.json"
    stored = json.loads(self.binding_path.read_text()) if self.binding_path.exists() else None
    manifest = self.trainer.manifest
    if stored is None:
      clips = S.example_clips(manifest, cfg.examples_per_role)
    else:
      by_name = {c["name"]: c for c in manifest["clips"]}
      clips = [by_name[n] for n in stored["example_segments"]]
    self.example_segments = clips
    self.examples = S.example_library(self.motions, clips, self.run_dir / "examples_library", "cpu")
    self.examples_names = [c["name"] for c in self.examples.clips]
    self.standing_poses = self._standing_poses()
    self.binding = stored or self._bind_miniverse()
    self.telemetry = Telemetry(self.run_dir, self.binding["run_id"], cfg.flush_seconds)
    self.publisher = CheckpointPublisher(self.run_dir, self.telemetry.run, self.job_id)

  def _bind_miniverse(self) -> dict:
    t = self.trainer
    prov = provenance(self.cfg, self.motions, self.device, self.examples_names)
    prov |= {
      "stage": "1.5",
      "stage15": t.identity
      | {
        "stratification_path": str(self.stratification.resolve()),
        "stratification_counts": t.manifest["counts"],
        "stratification_protocol": t.manifest["protocol"],
        "stage1_init_source": t.manifest["init"]["source"],
      },
    }
    bundle_id = f"gpc-mjlab-stage15-{self.job_id}"
    roles = {
      role: [c["name"] for c in self.example_segments if c["role"] == role] for role in S.ROLES
    }
    info = E.build_bundle(
      self.run_dir / "bundle" / "source",
      self._graph(),
      self.examples,
      bundle_id,
      BUNDLE_NAME,
      {"iteration": 0, "job": self.job_id, "stage": "1.5"},
      {
        "stage": "gpc-mjlab Stage 1.5 refined tracker",
        "job": self.job_id,
        "references": self.examples_names,
        "mastered_references": roles["mastered"],
        "challenging_references": roles["challenging"],
        "code": prov["code"],
        "dataset_revision": prov["dataset"].get("revision"),
        "robot": prov["robot"],
        "stage1_init": t.identity,
        "visibility": "private",
      },
    )
    uploaded = upload_bundle(Path(info["archive"]), f"{bundle_id}:{info['archive_sha256']}")
    revision = uploaded.get("revisionId") or uploaded.get("revision", {}).get("id")
    if uploaded.get("state") != "ready" or not revision:
      raise RuntimeError(f"source bundle not ready: {uploaded}")
    run = (
      client()
      .training(spool_dir=self.run_dir / "miniverse-spool")
      .create(
        f"gpc-mjlab stage1.5 {self.job_id}",
        bundle_id,
        revision,
        organization_id=ORGANIZATION_ID,
        project="gpc-mjlab",
        config=prov,
        tags=["stage1.5", "tracker", "refinement"],
        idempotency_key=f"gpc-mjlab:stage15:{self.job_id}",
      )
    )
    binding = {
      "run_id": run.id,
      "bundle_id": bundle_id,
      "source_revision": revision,
      "source_bundle": info,
      "upload": uploaded,
      "provenance": prov,
      "example_segments": [c["name"] for c in self.example_segments],
      "created": time.time(),
    }
    self.binding_path.write_text(json.dumps(binding, indent=2))
    return binding
