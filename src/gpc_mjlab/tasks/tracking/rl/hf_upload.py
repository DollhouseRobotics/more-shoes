"""Continuous private Hugging Face checkpoint uploader (saving-training-artifacts).

Uploads lean immutable checkpoint snapshots (policy + resumable trainer state
without multi-GB replay buffers) to ``revision="run/<run-id>"`` of a verified
private model repository under ``dollhouserobotics``. Publishes SHA-256
manifests, verifies remote metadata at the payload commit SHA, writes
``complete.json``, and only then advances ``latest.json``.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from pathlib import Path

from huggingface_hub import HfApi


def _sha256(path: Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as f:
    while chunk := f.read(1 << 24):
      h.update(chunk)
  return h.hexdigest()


class HFCheckpointUploader:
  """Synchronous verified uploader for one training run branch."""

  def __init__(self, repo_id: str, run_id: str, branch: str, run_meta: dict):
    self.api = HfApi()
    self.repo_id = repo_id
    self.run_id = run_id
    self.branch = branch or f"run/{run_id}"
    self.last_verified_step = -1
    self.last_payload_commit = ""
    self._ensure_private_repo_and_branch(run_meta)

  def _ensure_private_repo_and_branch(self, run_meta: dict) -> None:
    self.api.create_repo(self.repo_id, repo_type="model", private=True, exist_ok=True)
    info = self.api.repo_info(self.repo_id, repo_type="model")
    if info.private is not True:
      raise RuntimeError(f"HF destination {self.repo_id} is not private")
    refs = self.api.list_repo_refs(self.repo_id, repo_type="model")
    branches = {b.name for b in refs.branches}
    if self.branch not in branches:
      # Branch from main's lightweight root revision (which holds no checkpoints).
      self.api.create_branch(self.repo_id, repo_type="model", branch=self.branch, revision="main")
    # Upload run.json on the run branch.
    payload = json.dumps(
      run_meta
      | {
        "run_id": self.run_id,
        "hf_repo": self.repo_id,
        "hf_branch": self.branch,
        "updated_at": time.time(),
      },
      indent=2,
    ).encode()
    self.api.upload_file(
      path_or_fileobj=payload,
      path_in_repo="run.json",
      repo_id=self.repo_id,
      repo_type="model",
      revision=self.branch,
      commit_message=f"Init run metadata for {self.run_id}",
    )

  def upload_checkpoint(self, step: int, files: dict[str, Path]) -> dict:
    """Upload immutable snapshot files, verify at payload SHA, mark complete and latest."""
    prefix = f"checkpoints/step-{step:012d}"
    with tempfile.TemporaryDirectory(prefix=f"hf_ckpt_{step}_") as tmp:
      stage = Path(tmp)
      manifest_files = []
      for rel_name, src_path in sorted(files.items()):
        if not src_path.exists():
          continue
        dst = stage / rel_name
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Hardlink when on same filesystem, else copy bytes.
        try:
          dst.hardlink_to(src_path)
        except OSError:
          dst.write_bytes(src_path.read_bytes())
        manifest_files.append(
          {"path": rel_name, "size": dst.stat().st_size, "sha256": _sha256(dst)}
        )
      manifest = {
        "run_id": self.run_id,
        "step": step,
        "created_at": time.time(),
        "files": manifest_files,
      }
      (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
      commit = self.api.upload_folder(
        repo_id=self.repo_id,
        repo_type="model",
        revision=self.branch,
        folder_path=str(stage),
        path_in_repo=prefix,
        commit_message=f"Save {self.run_id} checkpoint at step {step}",
      )
      payload_sha = commit.oid
      # Verify remote metadata at the payload commit SHA before marking complete.
      remote = {
        item.path: item.size
        for item in self.api.list_repo_tree(
          self.repo_id,
          path_in_repo=prefix,
          repo_type="model",
          revision=payload_sha,
          recursive=True,
        )
        if getattr(item, "size", None) is not None
      }
      for entry in manifest_files:
        rpath = f"{prefix}/{entry['path']}"
        if remote.get(rpath) != entry["size"]:
          raise RuntimeError(
            f"HF verify failed for {rpath}: remote={remote.get(rpath)} local={entry['size']}"
          )
      complete = {
        "run_id": self.run_id,
        "step": step,
        "prefix": prefix,
        "manifest": f"{prefix}/manifest.json",
        "payload_commit": payload_sha,
        "verified_at": time.time(),
      }
      self.api.upload_file(
        path_or_fileobj=(json.dumps(complete, indent=2) + "\n").encode(),
        path_in_repo=f"{prefix}/complete.json",
        repo_id=self.repo_id,
        repo_type="model",
        revision=self.branch,
        commit_message=f"Mark {self.run_id} step {step} complete",
      )
      latest = complete | {"hf_repo": self.repo_id, "hf_branch": self.branch}
      self.api.upload_file(
        path_or_fileobj=(json.dumps(latest, indent=2) + "\n").encode(),
        path_in_repo="latest.json",
        repo_id=self.repo_id,
        repo_type="model",
        revision=self.branch,
        commit_message=f"Advance latest pointer to step {step}",
      )
      self.last_verified_step = step
      self.last_payload_commit = payload_sha
      print(
        f"[hf] verified {self.repo_id}@{self.branch} {prefix} commit={payload_sha[:12]}",
        flush=True,
      )
      return latest
