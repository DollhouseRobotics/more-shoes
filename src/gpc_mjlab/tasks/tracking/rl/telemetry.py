"""Miniverse run lifecycle for Stage 1: metrics, flushing and checkpoint ledger.

Metrics go to a local JSON Lines log and the Miniverse SDK's durable spool.
A background thread flushes every ``flush_seconds`` (also during the initial
fill, evaluation and export), so telemetry freshness distinguishes a live run
from a stalled one. Checkpoints are published from a background worker; the
ledger records every attempt and keeps failed ones for retry, and a checkpoint
counts as published only once Miniverse reports its derived revision ready.
A checkpoint Miniverse itself marks failed is retried once under a fresh
idempotency key, then recorded as rejected so later checkpoints still publish.
"""

from __future__ import annotations

import json
import os
import threading
import time
import traceback
from pathlib import Path

import rerun_bindings
from miniverse_sdk.api import Client
from miniverse_sdk.training import TrainingRun

ORIGIN = os.environ.get("MINIVERSE_ORIGIN", "https://miniverse.bot")


def client() -> Client:
  token = os.environ.get("MINIVERSE_API_TOKEN")
  if not token:
    raise RuntimeError("MINIVERSE_API_TOKEN is not set")
  return Client(ORIGIN, token)


def run_url(run_id: str) -> str:
  return f"{ORIGIN}/training/{run_id}"


class Telemetry:
  """``run_id`` None is an offline run: metrics go only to ``metrics.jsonl``."""

  def __init__(self, run_dir: Path, run_id: str | None, flush_seconds: float):
    self.run_dir = Path(run_dir)
    self.run: TrainingRun | None = (
      None
      if run_id is None
      else client().training(spool_dir=self.run_dir / "miniverse-spool").resume(run_id)
    )
    self.lock = threading.Lock()  # SDK journal and flush, flusher-side only
    self._pending: list[tuple[dict, int]] = []
    self._pending_lock = threading.Lock()
    self.local = (self.run_dir / "metrics.jsonl").open("a")
    self.flush_seconds = flush_seconds
    self.flushes = self.flush_failures = 0
    self.last_flush_ok = time.time()
    self._stop = threading.Event()
    self._thread = threading.Thread(target=self._flusher, daemon=True)
    self._thread.start()

  def log(self, metrics: dict[str, float], step: int) -> None:
    """Write the local log now and queue the sample for the SDK journal.

    The training thread never waits on Miniverse: a flush from a distant host
    took 6-10 s, and holding the journal lock across it stalled every third
    iteration. The flusher journals queued samples, in order, before each
    flush.
    """
    clean = {k: float(v) for k, v in metrics.items() if v == v and abs(v) != float("inf")}
    with self._pending_lock:
      self.local.write(json.dumps({"step": step, "time": time.time(), "metrics": clean}) + "\n")
      self.local.flush()
      self._pending.append((clean, step))

  def flush(self) -> bool:
    with self.lock:
      with self._pending_lock:
        pending, self._pending = self._pending, []
      if self.run is None:
        return True
      for clean, step in pending:
        self.run.log(clean, step=step)
      try:
        self.run.flush()
        self.flushes += 1
        self.last_flush_ok = time.time()
        return True
      except Exception:  # retained in the SDK spool; retried next flush
        self.flush_failures += 1
        print(
          f"[telemetry] flush failed ({self.flush_failures}):\n{traceback.format_exc()}", flush=True
        )
        return False
      finally:
        # miniverse-sdk 0.7.1 opens a rerun recording per flush whose two
        # threads outlive disconnect(); over hours they exhaust the host's
        # thread limit (pthread_create EAGAIN).
        rerun_bindings.flush_and_cleanup_orphaned_recordings()

  def _flusher(self) -> None:
    while not self._stop.wait(self.flush_seconds):
      self.flush()

  def close(self) -> None:
    self._stop.set()
    self._thread.join(timeout=60)
    self.flush()
    self.local.close()


class CheckpointRejected(RuntimeError):
  """Miniverse marked the checkpoint failed or rejected; retrying the same key returns it again."""


class CheckpointPublisher:
  """Background publication of exported checkpoints with a durable ledger."""

  def __init__(self, run_dir: Path, run: TrainingRun, job_id: str, timeout_s: float = 3600):
    self.path = Path(run_dir) / "checkpoints.json"
    self.ledger: list[dict] = json.loads(self.path.read_text()) if self.path.exists() else []
    self.run, self.job_id, self.timeout_s = run, job_id, timeout_s
    self.lock = threading.Lock()
    self.queue: list[dict] = [e for e in self.ledger if e["status"] not in ("ready", "rejected")]
    self.cv = threading.Condition()
    self._thread = threading.Thread(target=self._worker, daemon=True)
    self._thread.start()

  def _save(self) -> None:
    tmp = self.path.with_suffix(".tmp")
    tmp.write_text(json.dumps(self.ledger, indent=2))
    tmp.replace(self.path)

  def submit(self, entry: dict) -> None:
    entry = dict(entry, status="pending", attempts=0)
    with self.lock:
      self.ledger.append(entry)
      self._save()
    with self.cv:
      self.queue.append(entry)
      self.cv.notify()

  def _find(self, checkpoint_id: str) -> dict | None:
    cursor, seen = None, set()
    while True:
      value = self.run.get(cursor=cursor)
      page = value.get("checkpoints") or {}
      for c in page.get("items", []):
        if c.get("id") == checkpoint_id:
          return c
      cursor = page.get("nextCursor")
      # Miniverse currently ignores the cursor and returns the newest 25 with the
      # same nextCursor, so an older checkpoint would be searched for forever.
      if not cursor or cursor in seen:
        return None
      seen.add(cursor)

  def _publish(self, entry: dict) -> None:
    entry["attempts"] += 1
    models = entry.get("models") or {"tracker": entry["onnx"]}
    result = self.run.checkpoint(
      entry["step"],
      entry["label"],
      models,
      idempotency_key=f"{self.job_id}:{'+'.join(models)}:{entry['step']}"
      + (f":retry{entry['key_retry']}" if entry.get("key_retry") else ""),
    )
    checkpoint = result.get("checkpoint", result)
    entry["checkpoint_id"] = checkpoint.get("id")
    entry["finalize_response"] = result
    entry["status"] = "uploaded"
    deadline = time.time() + self.timeout_s
    while time.time() < deadline:
      found = self._find(entry["checkpoint_id"]) or checkpoint
      state = found.get("state") or found.get("status")
      entry["state"] = state
      entry["revision_id"] = found.get("revisionId") or found.get("revision", {}).get("id")
      entry["bundle_id"] = found.get("bundleId") or entry.get("bundle_id")
      if state == "ready" and entry["revision_id"]:
        entry["status"] = "ready"
        entry["ready_time"] = time.time()
        entry["checkpoint"] = found
        return
      if state in ("failed", "rejected"):
        raise CheckpointRejected(f"checkpoint {entry['checkpoint_id']} {state}: {found}")
      time.sleep(10)
    raise TimeoutError(f"checkpoint {entry['checkpoint_id']} not ready after {self.timeout_s}s")

  def _worker(self) -> None:
    while True:
      with self.cv:
        while not self.queue:
          self.cv.wait()
        entry = self.queue[0]
      try:
        self._publish(entry)
        print(
          f"[publish] step {entry['step']} ready: {entry['checkpoint_id']} "
          f"revision {entry['revision_id']}",
          flush=True,
        )
        with self.cv:
          self.queue.pop(0)
      except Exception as error:  # keep for retry; visible in ledger and log
        entry["status"] = "failed"
        entry["error"] = repr(error)
        print(f"[publish] step {entry['step']} failed: {error!r}", flush=True)
        if isinstance(error, CheckpointRejected) and not entry.get("key_retry"):
          entry["key_retry"], entry["retry_attempts"] = 1, 0  # once, under a fresh key
        elif entry.get("key_retry"):
          entry["retry_attempts"] = entry.get("retry_attempts", 0) + 1
          if isinstance(error, CheckpointRejected) or entry["retry_attempts"] >= 3:
            entry["status"] = "rejected"
            print(f"[publish] step {entry['step']} rejected; continuing", flush=True)
            with self.cv:
              self.queue.pop(0)
        if entry["status"] == "failed":
          time.sleep(min(300, 30 * entry["attempts"]))
      with self.lock:
        self._save()

  def summary(self) -> dict[str, float]:
    with self.lock:
      ready = sum(e["status"] == "ready" for e in self.ledger)
      failed = sum(e["status"] in ("failed", "rejected") for e in self.ledger)
      return {
        "publish/checkpoints_ready": float(ready),
        "publish/checkpoints_failed": float(failed),
        "publish/checkpoints_total": float(len(self.ledger)),
      }

  def wait(self, timeout_s: float) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
      with self.cv:
        if not self.queue:
          return True
      time.sleep(5)
    return False
