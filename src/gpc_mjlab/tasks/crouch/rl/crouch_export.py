"""Crouch CoLA ONNX export, Miniverse source bundle and closed-loop check.

One exported ``policy`` model is a single 50 Hz step with the Stage 2 prior
export's inputs and outputs: the clean sensor frame -> four full-support
categorical tokens from the adapted prior (constant task input 1, uniforms
supplied by the controller) -> 16 FSQ codes -> the frozen decoder over the
ten-frame history -> joint targets. The bundle's only control is a sampler
seed switcher, since the task has no user command.
"""

from __future__ import annotations

import copy
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import torch

from gpc_mjlab.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from gpc_mjlab.rl import prior as P
from gpc_mjlab.rl.cola import ColaPolicy
from gpc_mjlab.tasks.crouch.mdp import TORSO_BODY
from gpc_mjlab.tasks.steering.rl import cola_export as SX
from gpc_mjlab.tasks.tracking.mdp import observations as O
from gpc_mjlab.tasks.tracking.mdp.motion_library import POLICY_HZ
from gpc_mjlab.tasks.tracking.rl import export as E
from gpc_mjlab.tasks.tracking.rl import stage2_export as X
from gpc_mjlab.tasks.tracking.tracking_env_cfg import DECIMATION

NUM_SEEDS = 8
parity = X.parity
latency = X.latency


class CrouchPolicyGraph(SX.ColaPolicyGraph):
  def forward(self, robot_state, past_obs, prev_action, reset, uniform):
    task = torch.ones_like(reset)  # constant task input (TASK_DIM 1)
    return super().forward(robot_state, past_obs, prev_action, reset, uniform, task)


def build_bundle(
  out: Path,
  graph: CrouchPolicyGraph,
  bundle_id: str,
  provenance: dict,
  metadata: dict,
  embodiment_from: Path | None = None,
) -> dict:
  if out.exists():
    shutil.rmtree(out)
  if embodiment_from is None:
    actuators = E.write_embodiment(out / "embodiment")
  else:
    shutil.copytree(embodiment_from, out / "embodiment")
    actuators = [f"{n}_actuator" for n in G1.ACTION_JOINT_NAMES]
  model_path = out / "models" / "policy.onnx"
  onnx_sha = X.export_model(graph, model_path, bundle_id, provenance, actuators)
  constants = dict(
    INITIAL_STATE=SX.initial_state(),
    JOINT_NAMES=list(G1.ACTION_JOINT_NAMES),
    FREE_JOINT=E.FREE_JOINT,
    OBS_DIM=graph.joints.obs_dim,
    ACTION_DIM=graph.joints.num,
    HISTORY=O.HISTORY,
    NUM_TOKENS=P.NUM_TOKENS,
    NUM_SEEDS=NUM_SEEDS,
  )
  template = (Path(__file__).parent / "miniverse_crouch_policy.py").read_text()
  source = "\n".join(f"{k} = {v!r}" for k, v in constants.items()) + "\n\n" + template
  (out / "policy.py").write_text(source)
  bundle = dict(
    version="v1",
    id=bundle_id,
    name="GPC crouch (CoLA)",
    description=(
      "Crouch-adapted generative prior: from the standing start the robot lowers its pelvis "
      "and torso into a crouch and holds it. Switch the sampler seed to restart with "
      "different token draws."
    ),
    primarySimulator="mujoco",
    embodiment=dict(kind="mjcf", path="embodiment/robot.xml"),
    models=[dict(id="policy")],
    program=dict(apiVersion="dhr.python-policy/v1", entrypoint="policy:Policy"),
    commands=[
      dict(
        id="seed",
        kind="scalar",
        label="Sampler seed",
        unit="choice",
        default=[0],
        range=[0, NUM_SEEDS - 1],
        step=1,
        frame="selection",
        sliceLength=1,
        update="on-release",
        restart="episode",
      )
    ],
    ui=dict(
      components=[
        dict(
          id="seed-selector",
          renderer="builtin/switcher",
          commandId="seed",
          options=dict(
            items=[dict(value=i, label=f"seed {i}") for i in range(NUM_SEEDS)], wrap=True
          ),
        )
      ]
    ),
    viewer=dict(camera=dict(framingScale=1.3)),
    metadata=metadata,
  )
  (out / "bundle.json").write_text(json.dumps(bundle, indent=2) + "\n")
  archive = out.with_suffix(".mini")
  with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for file in sorted(out.rglob("*")):
      if file.is_file():
        z.write(file, file.relative_to(out))
  return dict(
    archive=str(archive),
    archive_sha256=E.sha256(archive),
    onnx=str(model_path),
    onnx_sha256=onnx_sha,
    policy_sha256=E.sha256(out / "policy.py"),
  )


def parity_samples(seed: int, count: int = 32, joints: O.PolicyJoints | None = None) -> list[tuple]:
  """The joystick export's random inputs without the command."""
  return [s[:5] for s in SX.parity_samples(seed, count, joints)]


@torch.no_grad()
def closed_loop_check(
  bundle_dir: Path,
  policy: ColaPolicy,
  fall_height: float,
  seconds: float = 10.0,
  seeds: tuple[int, ...] = (0, 1),
) -> dict:
  """Run the bundle's own policy.py and ONNX model in native MuJoCo from the
  standing start for each sampler seed, recomputing tokens and actions with
  the training-code path at every step from the same state, history and
  uniforms. Reports the pelvis and torso (nominal CoM) heights averaged over
  the last 2 s and the first step the pelvis is below ``fall_height``."""
  import mujoco

  spec = mujoco.MjSpec.from_file(str(bundle_dir / "embodiment" / "robot.xml"))
  spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.0, 0.0, 0.05])
  model = spec.compile()
  data = mujoco.MjData(model)
  torso_id = model.body(TORSO_BODY).id
  sess = X._session(bundle_dir / "models" / "policy.onnx")

  class Model:
    def run(self, feeds):
      names = [o.name for o in sess.get_outputs()]
      return dict(zip(names, sess.run(names, feeds), strict=True))

  class StepResult:
    def __init__(self, actuation, metrics=None, **_):
      self.actuation, self.metrics = actuation, metrics or {}

  scope = dict(np=np, ControllerInitialState=dict, StepResult=StepResult)
  exec(compile((bundle_dir / "policy.py").read_text(), "policy.py", "exec"), scope)
  view = E._Slices(model)
  j = O.tracker_joints(policy.tracker)
  policy = copy.deepcopy(policy).cpu().eval()
  default_q = X._default_q()
  task = torch.ones(1, 1)
  rollouts = []
  for seed in seeds:
    ctrl = scope["Policy"]()
    ctrl.initialize(type("Ctx", (), dict(models={"policy": Model()}))())
    commands = {"seed": [float(seed)]}
    init = ctrl.reset_state(commands)
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = init["root_position"]
    x, y, z, w = init["root_rotation"]
    data.qpos[3:7] = (w, x, y, z)
    for n in G1.ACTION_JOINT_NAMES:
      data.qpos[view.joint_slice(n)] = init["joint_positions"][n]
    mujoco.mj_forward(model, data)
    hist, prev = None, torch.zeros(1, j.num)
    mismatch, max_diff, fell_at = 0, 0.0, -1
    heights = []
    steps = round(seconds * POLICY_HZ)
    for i in range(steps):
      result = ctrl.step(E._Step(data, view, commands, i))
      s = torch.from_numpy(ctrl.robot_state(E._Step(data, view, {}, i).sim_data))
      obs = O.actor_observation(s, prev, torch.zeros(1, 27), default_q, j)
      hist = (
        obs.repeat(1, O.HISTORY) if hist is None else torch.cat((hist[:, j.obs_dim :], obs), -1)
      )
      tokens, _ = policy.sample(obs, task, torch.from_numpy(ctrl.last_uniform))
      action = policy.decode(tokens, hist)
      if not torch.equal(tokens, torch.from_numpy(ctrl.last_tokens).long()):
        mismatch += 1
      else:
        max_diff = max(max_diff, float((action - torch.from_numpy(ctrl.prev)).abs().max()))
      prev = torch.from_numpy(ctrl.prev.copy())
      data.ctrl[:] = result.actuation
      for _ in range(DECIMATION):
        mujoco.mj_step(model, data)
      heights.append((float(data.qpos[2]), float(data.xipos[torso_id][2])))
      if data.qpos[2] < fall_height and fell_at < 0:
        fell_at = i + 1
    last = np.asarray(heights[-2 * POLICY_HZ :]).mean(0)
    rollouts.append(
      dict(
        seed=seed,
        steps=steps,
        fell_at_step=fell_at,
        final_pelvis_height_m=float(last[0]),
        final_torso_height_m=float(last[1]),
        token_mismatch_steps=mismatch,
        max_abs_action_diff=max_diff,
      )
    )
  return dict(
    rollouts=rollouts,
    token_mismatch_steps=int(sum(r["token_mismatch_steps"] for r in rollouts)),
    max_abs_action_diff=max(r["max_abs_action_diff"] for r in rollouts),
  )
