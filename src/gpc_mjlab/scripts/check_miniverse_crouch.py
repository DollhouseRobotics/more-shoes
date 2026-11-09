"""Exercise a published crouch CoLA Miniverse revision through its seed control.

For each sampler seed, runs an approved Miniverse test against
``BUNDLE@REVISION`` that selects the seed and steps for ``--seconds``, and
reports the pelvis height averaged over the last 2 s, its minimum, the first
time it is below 0.30 m and the commands Miniverse applied.
Infrastructure-failed sessions are retried. The report is JSON.

Example:
  gpc-check-miniverse-crouch training-trn_x@brv_y --seeds 0 1 --report check.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

# The test sandbox has restricted numpy and no Python builtins (int, float, ...).
PROGRAM = """
class Test:
    def __init__(self):
        self.steps = 0
        self.last = []
        self.min_z = 10.0
        self.fall_t = -1.0

    def step(self, frame):
        data = frame.sim_data
        z = np.asarray(data.joint_positions)[2].item()
        if z < self.min_z:
            self.min_z = z
        if z < 0.30 and self.fall_t < 0:
            self.fall_t = data.simulation_time
        self.steps += 1
        if self.steps > STEPS - 100:
            self.last.append(z)
        if self.steps >= STEPS:
            return TestDone(result={"final_pelvis_height_m": np.mean(np.asarray(self.last)).item(),
                                    "min_pelvis_height_m": self.min_z, "fall_time_s": self.fall_t,
                                    "commands": frame.evidence["effectiveCommands"],
                                    "cadence": frame.evidence["cadence"]})
        return TestContinue(commands={"seed": [SEED]})
"""


def run_test(revision: str, seed: int, seconds: float, attempts: int) -> dict:
  source = f"SEED = {float(seed)!r}\nSTEPS = {round(seconds * 50)}\n" + PROGRAM
  tries, report = [], {}
  with tempfile.NamedTemporaryFile("w", suffix=".py") as f:
    f.write(source)
    f.flush()
    for _ in range(attempts):
      cmd = [sys.executable, "-m", "miniverse_sdk", "--json", "test", "start", revision]
      out = subprocess.run(
        cmd + ["--file", f.name, "--seed", "0"], capture_output=True, text=True, check=False
      )
      try:
        report = json.loads(out.stdout).get("report", {})
      except json.JSONDecodeError:
        report = {"outcome": "client_error", "diagnostic": out.stderr[-2000:]}
      tries.append(
        {
          "outcome": report.get("outcome"),
          "diagnostic": report.get("diagnostic"),
          "session": (report.get("identity") or {}).get("sessionId"),
        }
      )
      if report.get("outcome") != "infrastructure_failed":
        break
  return {
    "seed": seed,
    "attempts": tries,
    "outcome": report.get("outcome"),
    "identity": report.get("identity"),
    "result": report.get("result"),
  }


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("revision", help="BUNDLE_ID@REVISION_ID")
  p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
  p.add_argument("--seconds", type=float, default=10.0)
  p.add_argument("--attempts", type=int, default=4)
  p.add_argument("--report", type=Path, required=True)
  args = p.parse_args()
  tests = [run_test(args.revision, s, args.seconds, args.attempts) for s in args.seeds]
  args.report.parent.mkdir(parents=True, exist_ok=True)
  args.report.write_text(json.dumps({"revision": args.revision, "tests": tests}, indent=2))
  print(
    json.dumps(
      [
        {"seed": t["seed"], "outcome": t["outcome"]}
        | {k: v for k, v in (t["result"] or {}).items() if k != "cadence"}
        for t in tests
      ]
    )
  )
  if any(t["outcome"] != "passed" for t in tests):
    raise SystemExit(1)


if __name__ == "__main__":
  main()
