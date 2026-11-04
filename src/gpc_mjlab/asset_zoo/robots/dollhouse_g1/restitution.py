"""Calibrate the foot-ground solref damping ratio for restitution 0.5.

MuJoCo contacts are soft constraints, not a PhysX restitution coefficient. We
measure the restitution of a single foot (the canonical 7-capsule
``left_ankle_roll_link`` collision set and inertia) dropped flat on the plane
with the training integrator, timestep and solver settings, as the ratio of
peak rebound to impact normal velocity, and bisect the solref damping ratio
(time constant fixed at 0.02 s, MuJoCo's default) to reach the target at the
selected impact speed. Run: ``python -m gpc_mjlab.asset_zoo.robots.dollhouse_g1.restitution``.
"""

from __future__ import annotations

import json

import mujoco
import numpy as np

from gpc_mjlab.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1

TARGET = 0.5
TIMECONST = G1.FOOT_SOLREF_TIMECONST


def _foot_xml(dampratio: float) -> str:
  m = mujoco.MjModel.from_xml_path(str(G1.mjcf_path()))
  b = m.body("left_ankle_roll_link").id
  caps = []
  for g in range(m.ngeom):
    if m.geom_bodyid[g] == b and m.geom(g).name.startswith("left_foot"):
      caps.append((m.geom_pos[g], m.geom_quat[g], m.geom_size[g][:2]))
  geoms = "".join(
    f'<geom type="capsule" pos="{p[0]} {p[1]} {p[2]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}" '
    f'size="{s[0]} {s[1]}" condim="3" priority="1" friction="{G1.NOMINAL_FOOT_FRICTION}" '
    f'solref="{TIMECONST} {dampratio}"/>'
    for p, q, s in caps
  )
  ip, iq, mass, inertia = m.body_ipos[b], m.body_iquat[b], m.body_mass[b], m.body_inertia[b]
  option = '<option timestep="0.005" integrator="implicitfast" iterations="10" ls_iterations="20"/>'
  return f"""<mujoco>{option}
  <worldbody><geom type="plane" size="5 5 .1"/>
  <body name="foot" pos="0 0 0.2"><freejoint/>
  <inertial pos="{ip[0]} {ip[1]} {ip[2]}" quat="{iq[0]} {iq[1]} {iq[2]} {iq[3]}" mass="{mass}"
   diaginertia="{inertia[0]} {inertia[1]} {inertia[2]}"/>{geoms}</body></worldbody></mujoco>"""


def measure(dampratio: float, speed: float) -> float:
  model = mujoco.MjModel.from_xml_string(_foot_xml(dampratio))
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  lowest = min(data.geom_xpos[g][2] - model.geom_size[g][0] for g in range(1, model.ngeom))
  data.qpos[2] -= lowest - 0.002  # start 2 mm above the plane
  data.qvel[2] = -speed
  model.opt.gravity[:] = 0  # isolate the contact response from gravity
  rebound = 0.0
  for _ in range(400):
    mujoco.mj_step(model, data)
    rebound = max(rebound, data.qvel[2])
  return rebound / speed


def calibrate(speed: float = 1.0) -> dict:
  lo, hi = 0.01, 1.0
  for _ in range(40):
    mid = 0.5 * (lo + hi)
    if measure(mid, speed) > TARGET:
      lo = mid
    else:
      hi = mid
  ratio = 0.5 * (lo + hi)
  sweep = {f"{v:.2f}": measure(ratio, v) for v in (0.25, 0.5, 1.0, 2.0, 3.0)}
  return dict(
    timeconst=TIMECONST,
    dampratio=ratio,
    impact_speed=speed,
    target=TARGET,
    measured_restitution_by_speed=sweep,
    default_solref_restitution=measure(1.0, speed),
    analytic_damped_oscillator_ratio=float(
      -np.log(TARGET) / np.sqrt(np.pi**2 + np.log(TARGET) ** 2)
    ),
  )


if __name__ == "__main__":
  print(json.dumps(calibrate(), indent=2))
