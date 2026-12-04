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

``Shoe()`` is the bare foot and leaves the model unchanged. The flat layout
above cannot represent curved (rocker) soles or toe spring, and its ``RANGES``
are placeholders.

Profile shoes (``Shoe.profile``, our adaptation, spec "Shoe profile
randomization") re-pose the same seven capsules as a sole profile instead:
a flat section at the two lateral edges from the heel bevel to the rocker
apex at ``BARE_X_FRONT + toe_m``, a forefoot rocker of two chords per edge
from the apex to the shoe tip at ``BARE_X_FRONT + tip_m`` (a parabola, close
to a circular arc, leaving the tip at ``rocker_rad`` above the flat plane),
and a central heel-bevel capsule rising by ``heel_bevel_m`` over the last
``HEEL_BEVEL_LEN`` of the heel. ``soft_m`` widens the contact ``solimp``
transition (a softer, deeper-sinking sole). ``PROFILE_RANGES`` come from
published shoe geometry scaled to youth size 4-5 sneakers on this foot.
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
CAPSULE_RADIUS = 0.01
HEEL_BEVEL_LEN = 0.025  # profile shoes: heel bevel length at the rear of the flat section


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
  profile: bool = False  # profile layout (rocker, heel bevel, soft sole)
  rocker_rad: float = 0.0  # rocker angle at the tip
  tip_m: float = 0.0  # shoe tip ahead of the bare toe
  heel_bevel_m: float = 0.0
  soft_m: float = 0.0  # added solimp width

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


# Profile shoes: youth US 4Y-5Y sneakers (foot 222-232 mm) on this 186 mm foot.
# Sources and derivations: docs/gpc-mjlab-stage1-spec.md "Shoe profile randomization".
# ``toe_m`` places the rocker apex (negative: behind the bare toe), ``tip_m`` the
# shoe tip, ``rocker_rad`` the rocker angle at the tip (toe spring).
PROFILE_RANGES = dict(
  sole_m=(0.008, 0.028),
  drop_m=(0.0, 0.02),
  toe_m=(-0.075, 0.02),
  heel_m=(0.0, 0.02),
  width_m=(0.005, 0.025),
  mass_kg=(0.12, 0.35),
  rocker_rad=(0.05, 0.35),
  tip_m=(0.025, 0.06),
  heel_bevel_m=(0.0, 0.008),
  soft_m=(0.0, 0.008),
  friction=(0.6, 1.2),
  solref_timeconst=(0.02, 0.04),
)
PROFILE_KEYS = ("rocker_rad", "tip_m", "heel_bevel_m", "soft_m")


def profile_segments(sole, drop, toe, heel, width, rocker, tip, heel_bevel, xp=np):
  """Capsule axis endpoints (..., 7, 3) of a profile sole in the ankle-roll
  frame, for ``foot1``..``foot7`` of either foot. Parameters broadcast (scalars,
  or arrays/tensors of shape (..., 1)); ``xp`` is ``numpy`` or ``torch``.

  Segments: flat section at -y/+y, rocker chord 1 at -y/+y, rocker chord 2 at
  -y/+y, central heel bevel."""
  r = CAPSULE_RADIUS
  xr, xf = BARE_X_REAR - heel, BARE_X_FRONT + toe
  toe_len = xp.clip(tip - toe, 0.005, None)  # rocker length, apex to tip
  toe_spring = 0.5 * toe_len * xp.tan(rocker)  # tip lift of the parabola
  xb, xm, xt = xr + HEEL_BEVEL_LEN, xf + 0.5 * toe_len, xf + toe_len
  yw = BARE_HALF_WIDTH + 0.5 * width

  def axis_z(x, rise):
    stack = sole + drop * xp.clip((xf - x) / (xf - xr), 0.0, 1.0)
    return BARE_SOLE_Z + r - stack + rise

  zb, zf = axis_z(xb, 0.0), axis_z(xf, 0.0)
  zm, zt = axis_z(xm, 0.25 * toe_spring), axis_z(xt, toe_spring)
  zr = axis_z(xr, heel_bevel)
  zero = 0.0 * xr

  broadcast = xp.broadcast_arrays if xp is np else xp.broadcast_tensors

  def point(x, y, z):
    return xp.stack(broadcast(x + zero, y + zero, z + zero), -1)

  ends = [
    (point(xb, -yw, zb), point(xf, -yw, zf)),
    (point(xb, yw, zb), point(xf, yw, zf)),
    (point(xf, -yw, zf), point(xm, -yw, zm)),
    (point(xf, yw, zf), point(xm, yw, zm)),
    (point(xm, -yw, zm), point(xt, -yw, zt)),
    (point(xm, yw, zm), point(xt, yw, zt)),
    (point(xr, zero, zr), point(xb, zero, zb)),
  ]
  a = xp.stack([e[0] for e in ends], -2)
  b = xp.stack([e[1] for e in ends], -2)
  return a, b


def profile_index(capsule_name: str) -> int:
  """Profile segment of ``<side>_foot<i>_collision``: ``i - 1``."""
  return int(capsule_name.split("_foot")[1].split("_")[0]) - 1


def profile_gauntlet_shoes() -> list[Shoe]:
  """Named profile shoes spanning youth sneaker families (parameters in
  ``PROFILE_RANGES`` units), plus one beyond the training ranges. Families are
  modelled on published adult lab data scaled to a size 4Y-5Y foot, not on
  measured pairs, except ``hw_size4_fit`` (the g1-2 sneaker of 2026-12-04, fitted
  to its standing logs in sim)."""

  def shoe(name, sole, drop, toe, heel, width, mass, rocker, tip, bevel, soft, friction=0.9):
    return Shoe(
      name,
      sole,
      drop,
      toe,
      heel,
      width,
      mass,
      friction,
      G1.FOOT_SOLREF_TIMECONST,
      profile=True,
      rocker_rad=rocker,
      tip_m=tip,
      heel_bevel_m=bevel,
      soft_m=soft,
    )

  return [
    shoe("flat_court", 0.012, 0.006, 0.015, 0.010, 0.020, 0.30, 0.10, 0.035, 0.0, 0.001),
    shoe("everyday_trainer", 0.020, 0.010, -0.030, 0.010, 0.015, 0.22, 0.20, 0.045, 0.004, 0.004),
    shoe("hw_size4_fit", 0.020, 0.016, -0.020, 0.010, 0.010, 0.30, 0.17, 0.045, 0.004, 0.003),
    shoe("soft_walker", 0.022, 0.013, -0.025, 0.010, 0.015, 0.20, 0.20, 0.040, 0.005, 0.008),
    shoe("cushioned_rocker", 0.025, 0.005, -0.060, 0.015, 0.020, 0.20, 0.30, 0.050, 0.007, 0.006),
    shoe("extreme_rocker_ood", 0.030, 0.022, -0.090, 0.015, 0.010, 0.35, 0.42, 0.065, 0.010, 0.011),
  ]


def random_profile_shoes(count: int, seed: int, prefix: str = "profile") -> list[Shoe]:
  rng = np.random.default_rng(seed)
  return [
    Shoe(
      name=f"{prefix}_{i:02d}",
      profile=True,
      **{k: float(rng.uniform(*r)) for k, r in PROFILE_RANGES.items()},
    )
    for i in range(count)
  ]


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


def named_shoes() -> dict[str, Shoe]:
  """Evaluation, held-out and profile-gauntlet shoes by name."""
  shoes = [*evaluation_shoes(), *held_out_shoes(), *profile_gauntlet_shoes()]
  out = {s.name: s for s in shoes}
  assert len(out) == len(shoes), "shoe names must be unique"
  return out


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
  tip = max(shoe.tip_m, shoe.toe_m + 0.005) if shoe.profile else shoe.toe_m
  x0, x1 = BARE_X_REAR - shoe.heel_m - r, BARE_X_FRONT + tip + r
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
  if shoe.profile:
    a, b = profile_segments(
      shoe.sole_m,
      shoe.drop_m,
      shoe.toe_m,
      shoe.heel_m,
      shoe.width_m,
      shoe.rocker_rad,
      shoe.tip_m,
      shoe.heel_bevel_m,
    )
  for name in FOOT_CAPSULES:
    g = spec.geom(name)
    if np.isnan(g.fromto[0]):
      raise ValueError(f"{name} is not defined by fromto")
    if shoe.profile:
      i = profile_index(name)
      g.fromto = np.concatenate((a[i], b[i]))
      g.solimp[2] += shoe.soft_m
    else:
      g.fromto = _shoe_capsule(g.fromto, shoe)
    g.friction[0] = shoe.friction
    g.solref[0] = shoe.solref_timeconst
  if shoe.mass_kg > 0:
    for foot in FEET:
      _with_shoe_mass(spec.body(foot), shoe)
  return spec
