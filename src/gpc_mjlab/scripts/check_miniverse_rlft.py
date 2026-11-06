"""Exercise a published joystick CoLA Miniverse revision through its controls.

Runs an approved Miniverse test against ``BUNDLE@REVISION`` that drives the
``movement`` joystick and ``facing`` command through a scripted sequence
(stand, forward, left, backward, turn in place) and reports per segment the
mean pelvis velocity in the start-heading frame over its second half, the
pelvis yaw change, the minimum pelvis height and the first fall below 0.45 m.
Infrastructure-failed sessions are retried. The report is JSON.

Example:
  gpc-check-miniverse-rlft training-trn_x@brv_y --report check.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

# (seconds, movement [right, forward] m/s, facing rad)
SCRIPT = (
  (2.0, (0.0, 0.0), 0.0),
  (4.0, (0.0, 1.0), 0.0),
  (4.0, (-0.6, 0.0), 0.0),
  (3.0, (0.0, -0.5), 0.0),
  (3.0, (0.0, 0.0), 1.5),
)

# The test sandbox has restricted numpy and no Python builtins (int, float, ...).
PROGRAM = """
class Test:
    def __init__(self):
        self.seg = 0
        self.steps = 0
        self.out = []
        self.vel = []
        self.min_z = 10.0
        self.fall_t = -1.0
        self.yaw0 = None

    def yaw(self, q):
        w = q[3].item(); x = q[4].item(); y = q[5].item(); z = q[6].item()
        return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)).item()

    def step(self, frame):
        data = frame.sim_data
        q = np.asarray(data.joint_positions)
        v = np.asarray(data.joint_velocities)
        yaw = self.yaw(q)
        if self.yaw0 is None:
            self.yaw0 = yaw
            self.seg_yaw = yaw
        z = q[2].item()
        if z < self.min_z:
            self.min_z = z
        if z < 0.45 and self.fall_t < 0:
            self.fall_t = data.simulation_time
        seconds, stick, facing = SCRIPT[self.seg]
        n = seconds * 50
        if self.steps >= n / 2:
            c = np.cos(self.yaw0).item(); s = np.sin(self.yaw0).item()
            self.vel.append([c * v[0].item() + s * v[1].item(), -s * v[0].item() + c * v[1].item()])
        self.steps += 1
        if self.steps >= n:
            mean = np.mean(np.asarray(self.vel), 0)
            d = yaw - self.seg_yaw
            self.out.append({"movement": stick, "facing": facing,
                             "mean_forward_mps": mean[0].item(), "mean_left_mps": mean[1].item(),
                             "yaw_change_rad": np.arctan2(np.sin(d), np.cos(d)).item(),
                             "commands": frame.evidence["effectiveCommands"]})
            self.seg += 1
            self.steps, self.vel, self.seg_yaw = 0, [], yaw
            if self.seg >= len(SCRIPT):
                return TestDone(result={"segments": self.out, "min_root_z": self.min_z,
                                        "fall_time_s": self.fall_t,
                                        "cadence": frame.evidence["cadence"]})
        seconds, stick, facing = SCRIPT[self.seg]
        return TestContinue(commands={"movement": [stick[0], stick[1]], "facing": [facing]})
"""


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("revision", help="BUNDLE_ID@REVISION_ID")
  p.add_argument("--attempts", type=int, default=4)
  p.add_argument("--report", type=Path, required=True)
  args = p.parse_args()
  source = f"SCRIPT = {[list(s) for s in SCRIPT]!r}\n" + PROGRAM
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
    "script": SCRIPT,
    "attempts": attempts,
    "outcome": report.get("outcome"),
    "identity": report.get("identity"),
    "result": report.get("result"),
  }
  args.report.parent.mkdir(parents=True, exist_ok=True)
  args.report.write_text(json.dumps(result, indent=2))
  res = report.get("result") or {}
  segs = [
    {k: s[k] for k in ("movement", "facing", "mean_forward_mps", "mean_left_mps", "yaw_change_rad")}
    for s in res.get("segments", [])
  ]
  print(
    json.dumps(
      {"outcome": result["outcome"], "fall_time_s": res.get("fall_time_s"), "segments": segs}
    )
  )
  if result["outcome"] != "passed":
    raise SystemExit(1)


if __name__ == "__main__":
  main()
