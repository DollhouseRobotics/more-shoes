"""Exercise a published Safe-Fall CoLA Miniverse revision in both controllers.

Miniverse tests cannot restart an episode, so each session runs the default
start (the standing joystick-rollout state, no push) for ``--seconds``: once
with the safe-fall controller and once switched to damping mode at the first
step (Robo-GPC Figure 5: a standing robot switched to damping collapses).
Per session it reports the peak magnitude of the summed world contact force
on the robot (self contacts cancel in the sum, so this is the floor force),
the settled torso height over the last second, the lowest pelvis height and
the commands Miniverse applied. Infrastructure-failed sessions are retried.
The report is JSON.

Example:
  gpc-check-miniverse-safe-fall training-trn_x@brv_y --report check.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

CONTROLLERS = ("safe fall", "damping")

# The test sandbox has restricted numpy and no Python builtins (int, float, ...).
PROGRAM = """
class Test:
    def __init__(self):
        self.steps = 0
        self.peak = 0.0
        self.min_pelvis = 10.0
        self.heights = []
        self.torso = None

    def step(self, frame):
        data = frame.sim_data
        if self.torso is None:
            names = data.model.body_ids
            for i in range(len(names)):
                if names[i] == "torso_link":
                    self.torso = i
                if names[i] == "pelvis":
                    self.pelvis = i
        bt = np.asarray(data.body_transforms)
        force = np.asarray(data.contacts.net_forces_world).sum(0)
        f = np.sqrt((force * force).sum()).item()
        if f > self.peak:
            self.peak = f
        z = bt[self.pelvis][2].item()
        if z < self.min_pelvis:
            self.min_pelvis = z
        self.heights.append(bt[self.torso][2].item())
        self.steps += 1
        if self.steps >= SECONDS * 50:
            tail = np.asarray(self.heights[-50:])
            return TestDone(result={"controller_index": CONTROLLER, "steps": self.steps,
                                    "simulation_time": data.simulation_time,
                                    "peak_contact_force_n": self.peak,
                                    "settled_torso_height_m": np.mean(tail).item(),
                                    "min_pelvis_height_m": self.min_pelvis,
                                    "commands": frame.evidence["effectiveCommands"],
                                    "cadence": frame.evidence["cadence"]})
        return TestContinue(commands={"controller": [CONTROLLER]})
"""


def run_test(revision: str, source: str, attempts: int) -> tuple[dict, list]:
  log, report = [], {}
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
      log.append(
        {
          "outcome": report.get("outcome"),
          "diagnostic": report.get("diagnostic"),
          "session": (report.get("identity") or {}).get("sessionId"),
        }
      )
      if report.get("outcome") != "infrastructure_failed":
        break
  return report, log


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("revision", help="BUNDLE_ID@REVISION_ID")
  p.add_argument("--seconds", type=float, default=4.0)
  p.add_argument("--attempts", type=int, default=4)
  p.add_argument("--report", type=Path, required=True)
  args = p.parse_args()
  sessions = []
  for controller, name in enumerate(CONTROLLERS):
    source = f"SECONDS = {args.seconds!r}\nCONTROLLER = {controller}\n" + PROGRAM
    report, log = run_test(args.revision, source, args.attempts)
    sessions.append(
      {
        "controller": name,
        "attempts": log,
        "outcome": report.get("outcome"),
        "identity": report.get("identity"),
        "result": report.get("result"),
      }
    )
  result = {"revision": args.revision, "seconds": args.seconds, "sessions": sessions}
  args.report.parent.mkdir(parents=True, exist_ok=True)
  args.report.write_text(json.dumps(result, indent=2))
  summary = [
    {"controller": s["controller"], "outcome": s["outcome"]}
    | {k: v for k, v in (s["result"] or {}).items() if k not in ("commands", "cadence")}
    for s in sessions
  ]
  print(json.dumps(summary))
  if any(s["outcome"] != "passed" for s in sessions):
    raise SystemExit(1)


if __name__ == "__main__":
  main()
