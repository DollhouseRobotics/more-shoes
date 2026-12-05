"""Physical randomization and its realized simulator context.

Selected ranges (spec "Physical domain randomization"), drawn independently
and uniformly. Foot friction and torso COM are drawn once per world when the
environment is constructed; all other parameters are drawn at every episode
reset. All parameters stay fixed within an episode:

  foot friction            per env       [0.3, 1.2] (absolute, all foot geoms)
  joint calibration bias   per actuator  [-0.01, 0.01] rad
  torso COM offset         per env       x [-0.025, 0.025], y/z [-0.05, 0.05] m
  torso added mass         per env       [-3, 6] kg, inertia scaled by mass ratio
  motor strength scale     per actuator  [0.8, 1.2]
  PD gain scale            per actuator  [0.8, 1.2], common to Kp and Kd
  armature scale           per actuator  [1.0, 1.05]

Optional shoes (``shoe_probability`` > 0, our adaptation for shoe-adaptive
tracking): with that probability per reset both feet wear one parametric shoe
pair from ``shoes.py``, with sole, drop, toe, heel, width and mass drawn
uniformly from ``shoes.RANGES`` (per-key ``shoe_ranges`` overrides, e.g. a
negative ``toe_m`` for a shortened rocker-like sole); otherwise the feet stay bare. Friction keeps
the foot-friction draw above and the contact time constant stays nominal.
With ``shoe_profile`` the shoes are profile shoes (``shoes.profile_segments``):
``shoes.PROFILE_RANGES`` with four more parameters (rocker angle, shoe tip,
heel bevel, soft-sole ``solimp`` width) and ``SHOE_PROFILE_DIM`` context entries.
The realized shoe parameters (zeros when bare) are kept in ``shoe``; trainers
that opt in append them to the context (``SHOE_DIM`` entries).

MuJoCo position actuators compute ``clamp(kp (u - q) - kd qd, +-F)``. Writing
``s g kp``, ``s g kd`` and ``+-s F`` yields ``s clamp(g kp (u - q) - g kd qd,
+-F)``: the randomized-gain PD torque clipped to the nominal effort limit and
then multiplied by strength, exactly as specified. Action scales stay nominal.
Calibration bias enters the PD error through MJLab's JointPositionAction
(target - bias) and the sensed joint positions in the observation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.event_manager import EventTermCfg, RecomputeLevel

from super_adapter.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from super_adapter.asset_zoo.robots.dollhouse_g1 import shoes as SH
from super_adapter.tasks.tracking.mdp import kinematics as K

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

NJ = G1.NUM_ACTIONS
CONTEXT_DIM = 1 + 1 + 3 + 4 * NJ
# Context slices: friction | added mass | COM offset | bias | strength | gain | armature
RANGES = dict(
  friction=((0.3, 1.2),),
  added_mass=((-3.0, 6.0),),
  com=((-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05)),
  bias=((-0.01, 0.01),) * NJ,
  strength=((0.8, 1.2),) * NJ,
  gain=((0.8, 1.2),) * NJ,
  armature=((1.0, 1.05),) * NJ,
)
NOMINAL = dict(
  friction=1.0, added_mass=0.0, com=0.0, bias=0.0, strength=1.0, gain=1.0, armature=1.0
)

# Optional shoe context appended after the physics context. Bare is all zeros
# (normalized -1); sampling uses shoes.RANGES, normalization starts at zero.
SHOE_KEYS = ("sole_m", "drop_m", "toe_m", "heel_m", "width_m", "mass_kg")
SHOE_DIM = len(SHOE_KEYS)
SHOE_BOUNDS = {k: (0.0, SH.RANGES[k][1]) for k in SHOE_KEYS}
# Profile shoes: the six keys above, then the profile keys. Normalization spans
# the sampled range and zero (bare), so a negative toe stays inside [-1, 1].
SHOE_PROFILE_KEYS = SHOE_KEYS + SH.PROFILE_KEYS
SHOE_PROFILE_DIM = len(SHOE_PROFILE_KEYS)
SHOE_PROFILE_BOUNDS = {
  k: (min(0.0, SH.PROFILE_RANGES[k][0]), SH.PROFILE_RANGES[k][1]) for k in SHOE_PROFILE_KEYS
}
SHOE_SOLREF_RANGE = (G1.FOOT_SOLREF_TIMECONST, 0.08)
ACTUATOR_FRICTION_RANGE = (0.5, 2.0)
ACTUATOR_DAMPING_RANGE = (0.5, 2.0)


_BOUNDS: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def context_dim_for(
  shoe_context: bool = False,
  shoe_solref: bool = False,
  actuator_friction: bool = False,
  action_delay_max: int = 0,
  shoe_profile: bool = False,
) -> int:
  dim = CONTEXT_DIM
  if shoe_context:
    dim += (SHOE_PROFILE_DIM if shoe_profile else SHOE_DIM) + (1 if shoe_solref else 0)
  if actuator_friction:
    dim += 2 * NJ
  if action_delay_max > 0:
    dim += 1
  return dim


def context_bounds(
  device,
  shoe_context: bool = False,
  shoe_solref: bool = False,
  actuator_friction: bool = False,
  action_delay_max: int = 0,
  shoe_profile: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
  key = (str(device), shoe_context, shoe_solref, actuator_friction, action_delay_max, shoe_profile)
  if key not in _BOUNDS:
    ranges = [r for v in RANGES.values() for r in v]
    if shoe_context:
      if shoe_profile:
        ranges += [SHOE_PROFILE_BOUNDS[k] for k in SHOE_PROFILE_KEYS]
      else:
        ranges += [SHOE_BOUNDS[k] for k in SHOE_KEYS]
      if shoe_solref:
        ranges += [(0.0, SHOE_SOLREF_RANGE[1] - SHOE_SOLREF_RANGE[0])]
    if actuator_friction:
      ranges += [ACTUATOR_FRICTION_RANGE] * NJ + [ACTUATOR_DAMPING_RANGE] * NJ
    if action_delay_max > 0:
      ranges += [(0.0, float(action_delay_max))]
    lo = torch.tensor([r[0] for r in ranges], device=device)
    hi = torch.tensor([r[1] for r in ranges], device=device)
    _BOUNDS[key] = (lo, hi)
  return _BOUNDS[key]


def _bounds(device, dim: int = CONTEXT_DIM) -> tuple[torch.Tensor, torch.Tensor]:
  """Context ranges, built once per device and width: no host-to-device copy
  per call, so CUDA-graph-captured training updates can normalize context."""
  key = (str(device), dim)
  if key not in _BOUNDS:
    ranges = [r for v in RANGES.values() for r in v]
    if dim == CONTEXT_DIM + SHOE_DIM:
      ranges += [SHOE_BOUNDS[k] for k in SHOE_KEYS]
    elif dim == CONTEXT_DIM + SHOE_PROFILE_DIM:
      ranges += [SHOE_PROFILE_BOUNDS[k] for k in SHOE_PROFILE_KEYS]
    assert len(ranges) == dim, f"unknown context width {dim}"
    lo = torch.tensor([r[0] for r in ranges], device=device)
    hi = torch.tensor([r[1] for r in ranges], device=device)
    _BOUNDS[key] = (lo, hi)
  return _BOUNDS[key]


def normalize_context(
  context: torch.Tensor,
  bounds: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
  """Map each context entry to [-1, 1] over its selected range (the physics
  context alone, or with shoe/actuator/delay parameters appended)."""
  lo, hi = _bounds(context.device, context.shape[-1]) if bounds is None else bounds
  return (2 * context - lo - hi) / (hi - lo)


def shoe_lift(context: torch.Tensor, shoe_context: bool) -> torch.Tensor:
  """Ankle raise (..., 1) of the shoe standing flat (``Shoe.ankle_raise_m``);
  zero for a bare foot or a context without shoe parameters. ``shoe_context``
  says whether the shoe columns follow ``CONTEXT_DIM``: the context width alone
  cannot tell, since actuator-friction and delay columns can follow instead."""
  if not shoe_context:
    return torch.zeros_like(context[..., :1])
  s = context[..., CONTEXT_DIM : CONTEXT_DIM + SHOE_DIM]
  sole, drop, toe, heel = s[..., 0:1], s[..., 1:2], s[..., 2:3], s[..., 3:4]
  front, rear = SH.BARE_X_FRONT + toe, SH.BARE_X_REAR - heel
  return sole + drop * (front / (front - rear)).clamp(0.0, 1.0)


def lift_reference(ref: torch.Tensor, lift: torch.Tensor) -> torch.Tensor:
  """Reference states (..., 67) with the root raised by ``lift`` (B, 1), for
  (B, 67) or (B, F, 67) references. Rewards and failures compare a shod robot
  with it; the tracker's encoder keeps the unchanged reference, as on hardware."""
  if ref.dim() == lift.dim() + 1:
    lift = lift[..., None, :]
  return torch.cat((ref[..., :2], ref[..., 2:3] + lift, ref[..., 3:]), -1)


def _matrix_to_quat(R: torch.Tensor) -> torch.Tensor:
  """Rotation matrices (..., 3, 3) to unit quaternions (w, x, y, z)."""
  m = R
  t = torch.stack(
    (
      1 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2],
      1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2],
      1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2],
      1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2],
    ),
    -1,
  )
  r = 2 * torch.sqrt(t.clamp_min(1e-12))  # 4 |q_k| for each candidate k
  a = m[..., 2, 1] - m[..., 1, 2]
  b = m[..., 0, 2] - m[..., 2, 0]
  c = m[..., 1, 0] - m[..., 0, 1]
  xy, xz, yz = m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1]
  cand = torch.stack(
    (
      torch.stack((r[..., 0] / 4, a / r[..., 0], b / r[..., 0], c / r[..., 0]), -1),
      torch.stack((a / r[..., 1], r[..., 1] / 4, xy / r[..., 1], xz / r[..., 1]), -1),
      torch.stack((b / r[..., 2], xy / r[..., 2], r[..., 2] / 4, yz / r[..., 2]), -1),
      torch.stack((c / r[..., 3], xz / r[..., 3], yz / r[..., 3], r[..., 3] / 4), -1),
    ),
    -2,
  )
  k = t.argmax(-1)[..., None, None].expand(*t.shape[:-1], 1, 4)
  return K.normalize(cand.gather(-2, k)[..., 0, :])


def encoder_bias_from_context(context: torch.Tensor) -> torch.Tensor:
  return context[..., 5 : 5 + NJ]


class PhysicsRandomization:
  """Reset-mode event term; ``context`` holds each env's realized parameters."""

  model_fields = (
    "geom_friction",
    "body_mass",
    "body_inertia",
    "body_ipos",
    "actuator_gainprm",
    "actuator_biasprm",
    "actuator_forcerange",
    "dof_armature",
    "body_subtreemass",
    "dof_invweight0",
    "body_invweight0",
    "tendon_length0",
    "tendon_invweight0",
    "actuator_acc0",
  )
  # Expanded per world only for instances with shoe_probability > 0.
  shoe_model_fields = (
    "geom_pos",
    "geom_quat",
    "geom_size",
    "geom_rbound",
    "geom_aabb",
    "body_iquat",
  )
  shoe_solref_fields = ("geom_solref",)
  shoe_profile_fields = ("geom_solimp",)
  actuator_friction_fields = ("dof_frictionloss", "dof_damping")
  recompute = RecomputeLevel.set_const

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    self.env = env
    self.robot = env.scene["robot"]
    self.nominal = bool(cfg.params.get("nominal", False))
    self.shoe_probability = float(cfg.params.get("shoe_probability", 0.0))
    self.shoe_solref = bool(cfg.params.get("shoe_solref", False))
    self.shoe_profile = bool(cfg.params.get("shoe_profile", False))
    base = SH.PROFILE_RANGES if self.shoe_profile else SH.RANGES
    self.shoe_keys = SHOE_PROFILE_KEYS if self.shoe_profile else SHOE_KEYS
    ranges = base | {k: tuple(v) for k, v in cfg.params.get("shoe_ranges", {}).items()}
    unknown = set(ranges) - set(base)
    if unknown:
      raise ValueError(f"unknown shoe_ranges keys {sorted(unknown)}")
    self.shoe_lo, self.shoe_hi = (
      torch.tensor([ranges[k][i] for k in self.shoe_keys], device=env.device) for i in (0, 1)
    )
    self.actuator_friction = bool(cfg.params.get("actuator_friction", False))
    self.shoe = torch.zeros(env.num_envs, len(self.shoe_keys), device=env.device)
    self.shoe_solref_delta = torch.zeros(env.num_envs, 1, device=env.device)
    self.act_fric_damp = torch.ones(env.num_envs, 2 * NJ, device=env.device)
    self.lift = torch.zeros(env.num_envs, device=env.device)  # ankle raise, metres
    extra_fields: tuple[str, ...] = ()
    if self.shoe_probability > 0:  # read by MJLab's event manager after construction
      extra_fields += self.shoe_model_fields
      if self.shoe_solref:
        extra_fields += self.shoe_solref_fields
      if self.shoe_profile:
        extra_fields += self.shoe_profile_fields
    if self.actuator_friction:
      extra_fields += self.actuator_friction_fields
    if extra_fields:
      self.model_fields = type(self).model_fields + extra_fields
    lo, hi = _bounds(env.device)
    self.lo, self.hi = lo, hi
    self.context = torch.zeros(env.num_envs, CONTEXT_DIM, device=env.device)
    self._nominal_context = torch.cat(
      [torch.full((len(RANGES[k]),), float(NOMINAL[k]), device=env.device) for k in RANGES]
    )
    self.context[:] = self._nominal_context
    if not self.nominal:
      startup = [0, 2, 3, 4]  # friction and torso COM, fixed for this world's lifetime
      self.context[:, startup] = lo[startup] + torch.rand(
        env.num_envs, len(startup), device=env.device
      ) * (hi[startup] - lo[startup])
    self._resolved = False

  def _resolve(self) -> None:
    robot, sim = self.robot, self.env.sim
    geom_local, geom_names = robot.find_geoms(G1.FOOT_GEOMS)
    self.foot_geoms = robot.indexing.geom_ids[torch.tensor(geom_local, device=self.env.device)]
    self.profile_index = torch.tensor(
      [SH.profile_index(n) for n in geom_names], device=self.env.device
    )
    self.torso = int(robot.indexing.body_ids[robot.find_bodies("^torso_link$")[0][0]])
    tree = list(robot.joint_names)
    self.action_to_tree = torch.tensor(
      [tree.index(n) for n in G1.ACTION_JOINT_NAMES], device=self.env.device
    )
    self.ctrl = robot.indexing.ctrl_ids  # actuator configs are in action order
    self.dof = robot.indexing.joint_v_adr[self.action_to_tree]
    self.default = {
      f: sim.get_default_field(f)
      for f in (
        "geom_friction",
        "body_mass",
        "body_inertia",
        "body_ipos",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_forcerange",
        "dof_armature",
      )
    }
    if self.shoe_probability > 0:
      self.default |= {f: sim.get_default_field(f) for f in self.shoe_model_fields}
      if self.shoe_solref:
        self.default |= {f: sim.get_default_field(f) for f in self.shoe_solref_fields}
      if self.shoe_profile:
        self.default |= {f: sim.get_default_field(f) for f in self.shoe_profile_fields}
      self._resolve_shoes()
    if self.actuator_friction:
      self.default |= {f: sim.get_default_field(f) for f in self.actuator_friction_fields}
    self._resolved = True

  def _resolve_shoes(self) -> None:
    """Bare capsule endpoints (rear, front) in the ankle-roll frames."""
    d, g, dev = self.default, self.foot_geoms, self.env.device
    assert len(g) == len(SH.FOOT_CAPSULES)
    z = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(len(g), 3)
    half = K.quat_rotate(d["geom_quat"][g], z) * d["geom_size"][g, 1:2]
    a, b = d["geom_pos"][g] - half, d["geom_pos"][g] + half
    forward = (b[:, 0] >= a[:, 0])[:, None]
    self.cap_rear, self.cap_front = torch.where(forward, a, b), torch.where(forward, b, a)
    self.cap_long = (self.cap_front[:, 0] - self.cap_rear[:, 0] > 0.1).float()  # heel to toe
    robot = self.robot
    local = [robot.find_bodies(f"^{f}$")[0][0] for f in SH.FEET]
    self.feet = robot.indexing.body_ids[torch.tensor(local, device=dev)]

  def _write_shoes(self, env_ids: torch.Tensor, shoe: torch.Tensor) -> None:
    """Per-world foot capsules and foot inertials for shoes (n, SHOE_DIM): the
    batched ``shoes.apply_shoe`` without its friction and solref. Bare envs
    get the exact default values."""
    m, d, g, f = self.env.sim.model, self.default, self.foot_geoms, self.feet
    params = [v[:, None] for v in shoe.double().unbind(-1)]
    sole, drop, toe, heel, width, mass = params[:SHOE_DIM]
    front_x, rear_x = SH.BARE_X_FRONT + toe, SH.BARE_X_REAR - heel

    def moved(p: torch.Tensor, dx: torch.Tensor) -> torch.Tensor:
      p = p.double()
      x = p[None, :, 0] + dx
      y = p[None, :, 1] * (1.0 + 0.5 * width / SH.BARE_HALF_WIDTH)
      stack = sole + drop * ((front_x - x) / (front_x - rear_x)).clamp(0.0, 1.0)
      return torch.stack((x, y, p[None, :, 2] - stack), -1)

    if self.shoe_profile:
      rocker, tip, heel_bevel, soft = params[SHOE_DIM:]
      a, b = SH.profile_segments(
        *(v[:, 0] for v in (sole, drop, toe, heel, width, rocker, tip, heel_bevel)),
        xp=torch,
      )  # (n, 7, 3) per profile segment
      a, b = a[:, self.profile_index], b[:, self.profile_index]
      front_x = SH.BARE_X_FRONT + torch.maximum(tip, toe + 0.005)  # shoe tip, for the mass model
    else:
      long = self.cap_long[None].double()
      a = moved(self.cap_rear, toe * (1 - long) - heel * long)
      b = moved(self.cap_front, toe.expand(-1, len(g)))
    axis = b - a
    half = 0.5 * axis.norm(dim=-1)
    v = axis / (2 * half[..., None])
    quat = K.normalize(torch.stack((1 + v[..., 2], -v[..., 1], v[..., 0], 0 * v[..., 0]), -1))
    radius = d["geom_size"][g, 0].double()[None]
    bare = (shoe == 0).all(-1)[:, None, None]  # (n, 1, 1)

    def put(field, new, default, *index):
      e = env_ids[:, None]
      value = torch.where(bare if new.dim() == 3 else bare[..., 0], default[None].double(), new)
      getattr(m, field)[(e, *index)] = value.to(getattr(m, field).dtype)

    gi = g[None]
    put("geom_pos", 0.5 * (a + b), d["geom_pos"][g], gi)
    put("geom_quat", quat, d["geom_quat"][g], gi)
    put("geom_size", half, d["geom_size"][g, 1], gi, 1)
    put("geom_rbound", radius + half, d["geom_rbound"][g], gi)
    aabb = torch.stack((radius.expand_as(half), radius.expand_as(half), radius + half), -1)
    put("geom_aabb", aabb, d["geom_aabb"].reshape(-1, 2, 3)[g, 1], gi, 1)  # local half sizes
    if self.shoe_profile:  # softer sole: wider solimp transition
      put(
        "geom_solimp", d["geom_solimp"][g, 2].double()[None] + soft, d["geom_solimp"][g, 2], gi, 2
      )
    # Foot inertials: the link plus a uniform box shoe (sole and a 6 cm upper).
    m0, p0 = d["body_mass"][f].double(), d["body_ipos"][f].double()  # (2,), (2, 3)
    R0 = K.quat_to_matrix(d["body_iquat"][f].double())
    I0 = R0 @ torch.diag_embed(d["body_inertia"][f].double()) @ R0.transpose(-1, -2)
    r = 0.01
    x0, x1 = rear_x - r, front_x + r
    width_y = 2 * (SH.BARE_HALF_WIDTH + r) + width
    z0, z1 = SH.BARE_SOLE_Z - (sole + 0.5 * drop), SH.BARE_SOLE_Z + SH.UPPER_HEIGHT
    p = torch.cat(((x0 + x1) / 2, 0 * x0, (z0 + z1) / 2), -1)[:, None]  # (n, 1, 3)
    sa, sb, sc = (x1 - x0) ** 2, width_y**2, (z1 - z0) ** 2
    I1 = torch.diag_embed(mass / 12.0 * torch.cat((sb + sc, sa + sc, sa + sb), -1))[:, None]
    total = m0[None] + mass  # (n, 2)
    com = (m0[None, :, None] * p0[None] + mass[..., None] * p) / total[..., None]
    eye = torch.eye(3, dtype=torch.float64, device=shoe.device)

    def shifted(inertia, mi, dv):  # parallel-axis theorem
      outer = dv[..., :, None] * dv[..., None, :]
      return inertia + mi[..., None, None] * ((dv * dv).sum(-1)[..., None, None] * eye - outer)

    inertia = shifted(I0[None], m0[None], p0[None] - com) + shifted(I1, mass.expand(-1, 2), p - com)
    diag, axes = torch.linalg.eigh(inertia)
    flip = torch.where(torch.linalg.det(axes) < 0, -1.0, 1.0).to(axes)
    axes = torch.cat((axes[..., :1] * flip[..., None, None], axes[..., 1:]), -1)
    fi = f[None]
    put("body_mass", total, m0, fi)
    put("body_ipos", com, p0, fi)
    put("body_inertia", diag, d["body_inertia"][f], fi)
    put("body_iquat", _matrix_to_quat(axes), d["body_iquat"][f], fi)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    nominal: bool = False,
    shoe_probability: float = 0.0,
    shoe_solref: bool = False,
    shoe_ranges: dict | None = None,
    shoe_profile: bool = False,
    actuator_friction: bool = False,
  ) -> None:
    if not self._resolved:
      self._resolve()
    if env_ids is None:
      env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    if self.nominal:
      ctx = self._nominal_context.expand(n, -1).clone()
    else:
      ctx = self.lo + torch.rand(n, CONTEXT_DIM, device=env.device) * (self.hi - self.lo)
      ctx[:, 0] = self.context[env_ids, 0]
      ctx[:, 2:5] = self.context[env_ids, 2:5]
    self.context[env_ids] = ctx
    m, d = env.sim.model, self.default
    e = env_ids[:, None]
    friction = ctx[:, 0:1]
    m.geom_friction[e, self.foot_geoms[None], 0] = friction.expand(n, len(self.foot_geoms))
    t = self.torso
    m0 = d["body_mass"][t]
    mass = m0 + ctx[:, 1]
    m.body_mass[env_ids, t] = mass
    m.body_inertia[env_ids, t] = d["body_inertia"][t] * (mass / m0)[:, None]
    m.body_ipos[env_ids, t] = d["body_ipos"][t] + ctx[:, 2:5]
    o = 5 + NJ
    strength, gain, arm = ctx[:, o : o + NJ], ctx[:, o + NJ : o + 2 * NJ], ctx[:, o + 2 * NJ :]
    c = self.ctrl[None]
    sg = strength * gain
    m.actuator_gainprm[e, c, 0] = d["actuator_gainprm"][self.ctrl, 0] * sg
    m.actuator_biasprm[e, c, 1] = d["actuator_biasprm"][self.ctrl, 1] * sg
    m.actuator_biasprm[e, c, 2] = d["actuator_biasprm"][self.ctrl, 2] * sg
    m.actuator_forcerange[e, c] = d["actuator_forcerange"][self.ctrl] * strength[..., None]
    m.dof_armature[e, self.dof[None]] = d["dof_armature"][self.dof] * arm
    if self.actuator_friction:
      if self.nominal:
        f_s = torch.ones(n, NJ, device=env.device)
        d_s = torch.ones(n, NJ, device=env.device)
      else:
        fl, fh = ACTUATOR_FRICTION_RANGE
        dl, dh = ACTUATOR_DAMPING_RANGE
        f_s = fl + torch.rand(n, NJ, device=env.device) * (fh - fl)
        d_s = dl + torch.rand(n, NJ, device=env.device) * (dh - dl)
      self.act_fric_damp[env_ids, :NJ] = f_s
      self.act_fric_damp[env_ids, NJ:] = d_s
      m.dof_frictionloss[e, self.dof[None]] = d["dof_frictionloss"][self.dof] * f_s
      m.dof_damping[e, self.dof[None]] = d["dof_damping"][self.dof] * d_s
    bias_tree = torch.zeros(n, NJ, device=env.device)
    bias_tree[:, self.action_to_tree] = ctx[:, 5 : 5 + NJ]
    self.robot.data.encoder_bias[env_ids] = bias_tree
    if self.shoe_probability > 0:
      shod = torch.rand(n, 1, device=env.device) < self.shoe_probability
      lo, hi = self.shoe_lo, self.shoe_hi
      shoe = (lo + torch.rand(n, len(lo), device=env.device) * (hi - lo)) * shod
      self.shoe[env_ids] = shoe
      self.lift[env_ids] = shoe_lift(torch.cat((ctx, shoe), -1), True)[:, 0]
      self._write_shoes(env_ids, shoe)
      if self.shoe_solref:
        sr_lo, sr_hi = SHOE_SOLREF_RANGE
        delta = torch.rand(n, 1, device=env.device) * (sr_hi - sr_lo) * shod
        self.shoe_solref_delta[env_ids] = delta
        sr = sr_lo + delta
        m.geom_solref[e, self.foot_geoms[None], 0] = sr.expand(n, len(self.foot_geoms))
