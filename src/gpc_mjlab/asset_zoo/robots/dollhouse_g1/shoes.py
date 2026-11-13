"""Parametric shoe pairs on the Dollhouse G1 foot collision model.

Each foot collides through seven 1 cm capsules on ``*_ankle_roll_link`` whose
bottoms lie 35 mm below the ankle-roll origin. A shoe keeps those seven
capsules (MuJoCo Warp shares contact bits across worlds, so a training-time
randomizer cannot add or remove geoms) and changes, on both feet:

  sole_m    forefoot stack: every capsule moves down by this much
  drop_m    extra heel stack, interpolated linearly from toe to heel, so the
            heel-to-toe capsules tilt
  toe_m     sole extension ahead of the bare toe (front endpoints and the two
            short toe capsules move forward)
  heel_m    sole extension behind the bare heel (rear endpoints move back)
  width_m   total extra sole width (lateral capsule offsets scale outward)
  mass_kg   added mass per shoe: a uniform box around the sole and a 6 cm
            upper, combined with the link's inertia about the new COM
  friction  outsole sliding friction
  solref_timeconst  foot contact time constant, softer when larger (damping
            ratio stays 1, see the spec's restitution decision). MuJoCo's soft
            contact is not a foam midsole: standing sole penetration is 0.42 mm
            at the nominal 0.02 s and only 1.0 mm at 0.05 s, so this softens
            contact dynamics rather than modeling millimetres of compression

``Shoe()`` is the bare foot and leaves the model unchanged. Curved (rocker)
soles and toe spring cannot be represented by straight capsules. These are
evaluation and future-randomization proposals, not measured shoes: the ranges
below are placeholders until real sneakers are measured.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import mujoco
import numpy as np

from gpc_mjlab.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
FOOT_CAPSULES = tuple(
  f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)
)
BARE_X_FRONT = 0.132  # longest capsule endpoints in the ankle-roll frame
BARE_X_REAR = -0.054
BARE_HALF_WIDTH = 0.026  # outermost capsule axis
BARE_SOLE_Z = -0.035  # capsule axis z (-0.025) minus radius (0.01)
UPPER_HEIGHT = 0.06  # shoe upper above the bare sole, for the mass model


@dataclass(frozen=True)
class Shoe:
  name: str = "bare"
  sole_m: float = 0.0
  drop_m: float = 0.0
  toe_m: float = 0.0
  heel_m: float = 0.0
  width_m: float = 0.0
  mass_kg: float = 0.0
  friction: float = G1.NOMINAL_FOOT_FRICTION
  solref_timeconst: float = G1.FOOT_SOLREF_TIMECONST

  def stack_at(self, x: np.ndarray | float) -> np.ndarray:
    """Sole stack below the bare sole at ankle-frame x: ``sole_m`` at the
    shoe's toe, ``sole_m + drop_m`` at its heel."""
    front, rear = BARE_X_FRONT + self.toe_m, BARE_X_REAR - self.heel_m
    heel_fraction = np.clip((front - np.asarray(x)) / (front - rear), 0.0, 1.0)
    return self.sole_m + self.drop_m * heel_fraction

  @property
  def ankle_raise_m(self) -> float:
    """Raise of the ankle-roll origin when the sole stands flat."""
    return float(self.stack_at(0.0))


# Placeholder ranges for random evaluation shoes (and a later randomizer).
RANGES = dict(
  sole_m=(0.0, 0.04),
  drop_m=(0.0, 0.012),
  toe_m=(0.0, 0.04),
  heel_m=(0.0, 0.02),
  width_m=(0.0, 0.015),
  mass_kg=(0.2, 0.6),
  friction=(0.6, 1.5),
  solref_timeconst=(0.02, 0.04),
)


def random_shoes(count: int, seed: int, prefix: str = "random") -> list[Shoe]:
  rng = np.random.default_rng(seed)
  return [
    Shoe(name=f"{prefix}_{i:02d}", **{k: float(rng.uniform(*r)) for k, r in RANGES.items()})
    for i in range(count)
  ]


def held_out_shoes(random_count: int = 6, seed: int = 1) -> list[Shoe]:
  """Shoes outside the evaluation set for randomization-trained trackers:
  a drop and a sole beyond the ``RANGES`` maxima, and random pairs from
  another seed than ``evaluation_shoes``."""
  return [
    Shoe(name="drop_16mm", drop_m=0.016),
    Shoe(name="sole_50mm", sole_m=0.05),
    *random_shoes(random_count, seed, prefix="heldout"),
  ]


def evaluation_shoes(random_count: int = 12, seed: int = 0) -> list[Shoe]:
  """Bare control, one-factor sweeps from bare, three named pairs and random
  pairs drawn uniformly from ``RANGES``."""
  bare = Shoe()
  mm = 1e-3
  sweeps = (
    [dataclasses.replace(bare, name=f"sole_{v}mm", sole_m=v * mm) for v in (10, 20, 30, 40)]
    + [dataclasses.replace(bare, name=f"drop_{v}mm", drop_m=v * mm) for v in (6, 12)]
    + [dataclasses.replace(bare, name=f"toe_{v}mm", toe_m=v * mm) for v in (20, 40)]
    + [dataclasses.replace(bare, name=f"heel_{v}mm", heel_m=v * mm) for v in (10, 20)]
    + [dataclasses.replace(bare, name=f"width_{v}mm", width_m=v * mm) for v in (10, 20)]
    + [dataclasses.replace(bare, name=f"mass_{v}kg", mass_kg=v) for v in (0.3, 0.6)]
    + [dataclasses.replace(bare, name=f"friction_{v}", friction=v) for v in (0.4, 1.0, 1.5)]
    + [
      dataclasses.replace(bare, name=f"solref_{v}s", solref_timeconst=v) for v in (0.03, 0.05, 0.1)
    ]
  )
  named = [
    Shoe("light_sneaker", 0.015, 0.004, 0.015, 0.005, 0.005, 0.25, 0.9, 0.025),
    Shoe("running_sneaker", 0.03, 0.01, 0.025, 0.01, 0.01, 0.35, 1.0, 0.03),
    Shoe("chunky_sneaker", 0.04, 0.012, 0.04, 0.02, 0.015, 0.6, 1.1, 0.04),
  ]
  return [bare, *sweeps, *named, *random_shoes(random_count, seed)]


def _shoe_capsule(fromto: np.ndarray, shoe: Shoe) -> np.ndarray:
  p = np.asarray(fromto, dtype=np.float64).reshape(2, 3).copy()
  if abs(p[1, 0] - p[0, 0]) > 0.1:  # heel-to-toe capsule
    front = int(p[1, 0] > p[0, 0])
    p[front, 0] += shoe.toe_m
    p[1 - front, 0] -= shoe.heel_m
  else:  # short toe capsule
    p[:, 0] += shoe.toe_m
  p[:, 1] *= 1.0 + 0.5 * shoe.width_m / BARE_HALF_WIDTH
  p[:, 2] -= shoe.stack_at(p[:, 0])
  return p.reshape(6)


def _with_shoe_mass(body: mujoco.MjsBody, shoe: Shoe) -> None:
  """Add a uniform-box shoe to the body's explicit inertial."""
  m0, p0 = float(body.mass), np.asarray(body.ipos, dtype=np.float64)
  R = np.zeros(9)
  mujoco.mju_quat2Mat(R, np.asarray(body.iquat, dtype=np.float64))
  R = R.reshape(3, 3)
  I0 = R @ np.diag(body.inertia) @ R.T
  r = 0.01
  x0, x1 = BARE_X_REAR - shoe.heel_m - r, BARE_X_FRONT + shoe.toe_m + r
  half_y = BARE_HALF_WIDTH + r + 0.5 * shoe.width_m
  z0 = BARE_SOLE_Z - (shoe.sole_m + 0.5 * shoe.drop_m)
  z1 = BARE_SOLE_Z + UPPER_HEIGHT
  m = shoe.mass_kg
  p = np.array([(x0 + x1) / 2, 0.0, (z0 + z1) / 2])
  a, b, c = x1 - x0, 2 * half_y, z1 - z0
  I1 = m / 12.0 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])
  mass = m0 + m
  com = (m0 * p0 + m * p) / mass

  def shift(inertia, mi, d):
    return inertia + mi * (d @ d * np.eye(3) - np.outer(d, d))

  diag, axes = np.linalg.eigh(shift(I0, m0, p0 - com) + shift(I1, m, p - com))
  if np.linalg.det(axes) < 0:
    axes[:, 0] *= -1
  quat = np.zeros(4)
  mujoco.mju_mat2Quat(quat, axes.reshape(9))
  body.mass, body.ipos, body.iquat, body.inertia = mass, com, quat, diag


def apply_shoe(spec: mujoco.MjSpec, shoe: Shoe) -> mujoco.MjSpec:
  """Fit ``shoe`` to both feet of a Dollhouse G1 spec in place."""
  for name in FOOT_CAPSULES:
    g = spec.geom(name)
    if np.isnan(g.fromto[0]):
      raise ValueError(f"{name} is not defined by fromto")
    g.fromto = _shoe_capsule(g.fromto, shoe)
    g.friction[0] = shoe.friction
    g.solref[0] = shoe.solref_timeconst
  if shoe.mass_kg > 0:
    for foot in FEET:
      _with_shoe_mass(spec.body(foot), shoe)
  return spec
