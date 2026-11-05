"""Exercise a published Stage 2 Miniverse revision through its controls.

Runs an approved Miniverse test against ``BUNDLE@REVISION`` that selects every
start pose with each of ``--seeds`` sampler seeds for ``--seconds`` each and
reports, per (start, seed), the policy steps run, the minimum pelvis height,
the time the pelvis first drops below 0.4 m (a fall) and the first four
accepted actuation targets of the episode, so different seeds can be seen to
sample different actions from the same start. Infrastructure-failed sessions are
retried. The report is JSON.

Example:
  gpc-check-miniverse-stage2 training-trn_x@brv_y --starts 6 --seeds 2 --report check.json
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
        self.index = 0
        self.steps = 0
        self.results = []
        self.min_z = 10.0
        self.fall_t = -1.0
        self.first = []

    def step(self, frame):
        data = frame.sim_data
        q = np.asarray(data.joint_positions)
        z = q[2].item()
        if self.steps > 0:
            if z < self.min_z:
                self.min_z = z
            if z < 0.4 and self.fall_t < 0:
                self.fall_t = data.simulation_time
            if self.steps == 1:
                self.first = frame.evidence["acceptedActuation"]["values"][0:4]
        self.steps += 1
        if self.steps > STEPS:
            self.results.append({"start": self.index // SEEDS, "seed": self.index % SEEDS,
                                 "steps": self.steps - 1,
                                 "commands": frame.evidence["effectiveCommands"],
                                 "min_root_z": self.min_z, "fall_time_s": self.fall_t,
                                 "first_actuation": self.first})
            self.index += 1
            self.steps, self.min_z, self.fall_t, self.first = 0, 10.0, -1.0, []
            if self.index >= STARTS * SEEDS:
                return TestDone(result={"rollouts": self.results,
                                        "cadence": frame.evidence["cadence"]})
            return TestContinue(commands={"start": [self.index // SEEDS],
                                          "seed": [self.index % SEEDS]})
        return TestContinue()
"""


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("revision", help="BUNDLE_ID@REVISION_ID")
  p.add_argument("--starts", type=int, required=True, help="number of start poses")
  p.add_argument("--seeds", type=int, default=2, help="sampler seeds per start pose")
  p.add_argument("--seconds", type=float, default=3.0)
  p.add_argument("--attempts", type=int, default=4)
  p.add_argument("--report", type=Path, required=True)
  args = p.parse_args()
  source = (
    f"STEPS = {round(args.seconds * 50)}\nSTARTS = {args.starts}\nSEEDS = {args.seeds}\n" + PROGRAM
  )
  attempts, report = [], {}
  with tempfile.NamedTemporaryFile("w", suffix=".py") as f:
    f.write(source)
    f.flush()
    for _ in range(args.attempts):
      cmd = [sys.executable, "-m", "miniverse_sdk", "--json", "test", "start", args.revision]
      out = subprocess.run(
        cmd + ["--file", f.name, "--seed", "0"], capture_output=True, text=True, check=False
      )
      try:
        report = json.loads(out.stdout).get("report", {})
      except json.JSONDecodeError:
        report = {"outcome": "client_error", "diagnostic": out.stderr[-2000:]}
      attempts.append(
        {
          "outcome": report.get("outcome"),
          "diagnostic": report.get("diagnostic"),
          "session": (report.get("identity") or {}).get("sessionId"),
        }
      )
      if report.get("outcome") != "infrastructure_failed":
        break
  result = {
    "revision": args.revision,
    "seconds_per_rollout": args.seconds,
    "attempts": attempts,
    "outcome": report.get("outcome"),
    "identity": report.get("identity"),
    "result": report.get("result"),
  }
  args.report.parent.mkdir(parents=True, exist_ok=True)
  args.report.write_text(json.dumps(result, indent=2))
  rollouts = (report.get("result") or {}).get("rollouts", [])
  print(
    json.dumps(
      {
        "outcome": result["outcome"],
        "attempts": len(attempts),
        "rollouts": [
          {k: r[k] for k in ("start", "seed", "steps", "fall_time_s", "min_root_z")}
          for r in rollouts
        ],
      }
    )
  )
  if result["outcome"] != "passed":
    raise SystemExit(1)


if __name__ == "__main__":
  main()
