"""Exercise a published Stage 1 Miniverse revision through its motion switcher.

Runs an approved Miniverse test against ``BUNDLE@REVISION`` (a training
checkpoint's derived revision or a source bundle) that selects every switcher
reference in turn for ``--seconds`` and reports, per reference, the policy
steps run, the minimum pelvis height and the time the pelvis first drops below
0.4 m (a fall). Infrastructure-failed sessions are retried. The report is
written as JSON.

Example:
  gpc-check-miniverse training-trn_x@brv_y --motions 8 --report check.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

# The test sandbox exposes restricted numpy and the test interfaces but no
# Python builtins such as int/float/hasattr, so the program avoids them.
PROGRAM = """
class Test:
    def __init__(self):
        self.motion = 0
        self.steps = 0
        self.results = []
        self.min_z = 10.0
        self.fall_t = -1.0

    def step(self, frame):
        data = frame.sim_data
        q = np.asarray(data.joint_positions)
        z = q[2].item()
        if self.steps > 0:
            if z < self.min_z:
                self.min_z = z
            if z < 0.4 and self.fall_t < 0:
                self.fall_t = data.simulation_time
        self.steps += 1
        if self.steps > STEPS:
            self.results.append({"motion": self.motion, "steps": self.steps - 1,
                                 "commands": frame.evidence["effectiveCommands"],
                                 "min_root_z": self.min_z, "fall_time_s": self.fall_t,
                                 "end_time_s": data.simulation_time})
            self.motion += 1
            self.steps, self.min_z, self.fall_t = 0, 10.0, -1.0
            if self.motion >= MOTIONS:
                return TestDone(result={"motions": self.results,
                                        "cadence": frame.evidence["cadence"]})
            return TestContinue(commands={"motion": [self.motion]})
        return TestContinue()
"""


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("revision", help="BUNDLE_ID@REVISION_ID")
  p.add_argument("--motions", type=int, required=True, help="number of switcher references")
  p.add_argument("--seconds", type=float, default=3.0)
  p.add_argument("--attempts", type=int, default=4)
  p.add_argument("--report", type=Path, required=True)
  args = p.parse_args()
  steps = round(args.seconds * 50)
  source = f"STEPS = {steps}\nMOTIONS = {args.motions}\n" + PROGRAM
  attempts = []
  with tempfile.NamedTemporaryFile("w", suffix=".py") as f:
    f.write(source)
    f.flush()
    for _ in range(args.attempts):
      out = subprocess.run(
        [
          sys.executable,
          "-m",
          "miniverse_sdk",
          "--json",
          "test",
          "start",
          args.revision,
          "--file",
          f.name,
          "--seed",
          "0",
        ],
        capture_output=True,
        text=True,
        check=False,
      )
      try:
        report = json.loads(out.stdout).get("report", {})
      except json.JSONDecodeError:
        report = {"outcome": "client_error", "diagnostic": out.stderr[-2000:]}
      attempts.append(
        {
          "outcome": report.get("outcome"),
          "diagnostic": report.get("diagnostic"),
          "session": report.get("identity", {}).get("sessionId"),
        }
      )
      if report.get("outcome") != "infrastructure_failed":
        break
  result = {
    "revision": args.revision,
    "seconds_per_motion": args.seconds,
    "attempts": attempts,
    "outcome": report.get("outcome"),
    "identity": report.get("identity"),
    "result": report.get("result"),
  }
  args.report.parent.mkdir(parents=True, exist_ok=True)
  args.report.write_text(json.dumps(result, indent=2))
  motions = (report.get("result") or {}).get("motions", [])
  print(
    json.dumps(
      {
        "outcome": result["outcome"],
        "attempts": len(attempts),
        "motions": [
          {k: m[k] for k in ("motion", "steps", "fall_time_s", "min_root_z")} for m in motions
        ],
      }
    )
  )
  if result["outcome"] != "passed":
    raise SystemExit(1)


if __name__ == "__main__":
  main()
