"""Head-model ONNX export and its Miniverse source bundle.

The bundle runs the frozen 25-DoF Stage 1 tracker (model ``tracker``, the
Stage 1 export graph on a head-zeroed reference bank, so its encoder sees the
references it was trained on) with the head model (model ``head``) driving
the two neck actuators. The tracker's interface has no neck joints; the
controller gives it the robot state with the neck at zero and at rest, as in
training, never the measured head, and feeds the tracker's FSQ codes to
the head model, as the Stage 2 prior's sampled codes would be at run time.
A checkpoint replaces ``head`` and repeats the base's unchanged ``tracker``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import onnx
import torch

from gpc_mjlab.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from gpc_mjlab.rl import head as H
from gpc_mjlab.tasks.tracking.mdp import observations as O
from gpc_mjlab.tasks.tracking.mdp.motion_library import POLICY_HZ, MotionLibrary
from gpc_mjlab.tasks.tracking.rl import export as E
from gpc_mjlab.tasks.tracking.rl.head_data import HEAD_STATE_COLUMNS

NECK_ACTUATORS = ["head_pan_joint_actuator", "head_tilt_joint_actuator"]
HEAD_METADATA_KEY = "com.dollhouserobotics.gpc.head_model"
REF_HEAD_EVERY = 5  # 10 Hz reference head samples keep the controller source small
# The tracker interface load_tracker accepts: every joint but the neck.
TRACKER_JOINTS = O.PolicyJoints(G1.ACTION_JOINT_NAMES[: H.HEAD.start])


def head_inputs(graph: H.HeadGraph) -> list[tuple[str, str, list[int]]]:
  out = [("robot_state", "float32", [1, 67]), ("past", "float32", [1, (graph.span - 1) * 56])]
  if graph.model.codes:
    out.append(("codes", "float32", [1, 16]))
  return out + [("filter_state", "float32", [1, 4]), ("reset", "float32", [1, 1])]


def head_outputs(graph: H.HeadGraph) -> list[tuple[str, int]]:
  return [("position_targets", 2), ("raw", 2), ("buffer", graph.span * 56), ("filter_state_out", 4)]


def example_inputs(graph: H.HeadGraph) -> tuple[torch.Tensor, ...]:
  out = []
  for name, _, shape in head_inputs(graph):
    t = torch.zeros(shape)
    if name == "robot_state":
      t[0, 3] = 1.0
    if name == "reset":
      t.fill_(1.0)
    out.append(t)
  return tuple(out)


def export_head(graph: H.HeadGraph, path: Path, bundle_id: str, provenance: dict) -> str:
  """ONNX of one head step. A Miniverse 0.3 contract needs exactly one
  ``actuatorTargets`` output covering every actuator, which a neck-only
  companion model cannot declare, so the head carries no simulation contract
  (the loader then applies graph checks only). Its interface and provenance
  are stored under ``HEAD_METADATA_KEY``; the controller merges its two neck
  targets into the tracker's 27 actuator targets."""
  graph = graph.cpu().eval()
  inputs, outputs = head_inputs(graph), head_outputs(graph)
  path.parent.mkdir(parents=True, exist_ok=True)
  with torch.no_grad():
    torch.onnx.export(
      graph,
      example_inputs(graph),
      str(path),
      input_names=[n for n, _, _ in inputs],
      output_names=[n for n, _ in outputs],
      opset_version=18,
      dynamo=False,
    )
  model = onnx.load(str(path))
  info = dict(
    bundleId=bundle_id,
    modelSha256=hashlib.sha256(model.SerializeToString(deterministic=True)).hexdigest(),
    policyHz=POLICY_HZ,
    inputs=[dict(name=n, dtype=t, shape=s) for n, t, s in inputs],
    outputs=[dict(name=n, dtype="float32", shape=[1, w]) for n, w in outputs],
    neckActuators=NECK_ACTUATORS,
    frameLayout="body joint pos - default (25), body joint vel (25), pelvis gyro (3), gravity (3)",
    filter=dict(
      lowpassHz=H.LOWPASS_HZ, stages=2, rateLimitRadPerS=H.RATE_LIMIT, limits=H.HEAD_LIMITS
    ),
    stride=graph.stride,
    frames=graph.model.frames,
    codes=graph.model.codes,
    provenance=provenance,
  )
  prop = model.metadata_props.add()
  prop.key, prop.value = HEAD_METADATA_KEY, E.canonical(info).decode()
  onnx.save(model, str(path))
  return E.sha256(path)


@torch.no_grad()
def head_parity(graph: H.HeadGraph, onnx_path: Path, samples: int = 64) -> dict[str, float]:
  """Max native/ONNX Runtime differences over random multi-step sequences."""
  sess = E.ort_session(onnx_path)
  graph = graph.cpu().eval()
  inputs = head_inputs(graph)
  gen = torch.Generator().manual_seed(0)
  worst = {n: 0.0 for n, _ in head_outputs(graph)}
  past = torch.zeros(1, (graph.span - 1) * 56)
  state = torch.zeros(1, 4)
  for i in range(samples):
    robot = torch.randn(1, 67, generator=gen) * 0.3
    robot[0, 3:7] = torch.nn.functional.normalize(
      robot[0, 3:7] + torch.tensor([1.0, 0, 0, 0]), dim=0
    )
    feed = dict(robot_state=robot, past=past, filter_state=state)
    feed["reset"] = torch.tensor([[float(i == 0)]])
    if graph.model.codes:
      feed["codes"] = torch.randint(-3, 4, (1, 16), generator=gen).float()
    args = [feed[n] for n, _, _ in inputs]
    native = graph(*args)
    got = sess.run([n for n, _ in head_outputs(graph)], {k: v.numpy() for k, v in feed.items()})
    for (n, _), a, b in zip(head_outputs(graph), native, got, strict=True):
      worst[n] = max(worst[n], float(np.abs(a.numpy() - b).max()))
    past, state = native[2][:, 56:], native[3]
  return {f"export/head_parity_max_abs_{n}": v for n, v in worst.items()}


def zeroed_examples(motions: Path, names: list[str]) -> MotionLibrary:
  lib = MotionLibrary(motions, "cpu", clip_names=names)
  # Neck columns of qpos (pos3 + wxyz4 + joints) and qvel (lin3 + ang3 + joints).
  lib.qpos[:, [7 + 25, 7 + 26]] = 0.0
  lib.qvel[:, [6 + 25, 6 + 26]] = 0.0
  assert all(c - 13 in (25, 26) or c - 40 in (25, 26) for c in HEAD_STATE_COLUMNS)
  return lib


def build_bundle(
  out: Path,
  head_graph: H.HeadGraph,
  tracker_onnx: Path | None,
  tracker_graph: E.InferenceGraph | None,
  examples: MotionLibrary,
  ref_head: list[list[list[float]]],
  bundle_id: str,
  provenance: dict,
  metadata: dict,
  embodiment_from: Path | None = None,
) -> dict:
  """Write the source bundle directory and its .mini archive. Pass either the
  tracker graph (base bundle) or an already exported ``tracker_onnx`` (copied).
  ``ref_head`` is each example's intact reference pan/tilt every REF_HEAD_EVERY
  frames, shown next to the model's targets in the controller metrics."""
  if out.exists():
    shutil.rmtree(out)
  if embodiment_from is None:
    actuators = E.write_embodiment(out / "embodiment")
  else:
    shutil.copytree(embodiment_from, out / "embodiment")
    actuators = [f"{n}_actuator" for n in G1.ACTION_JOINT_NAMES]
  tracker_path = out / "models" / "tracker.onnx"
  if tracker_onnx is None:
    E.export_onnx(tracker_graph, tracker_path, bundle_id, provenance, actuators)
  else:
    tracker_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tracker_onnx, tracker_path)
  head_path = out / "models" / "head.onnx"
  head_sha = export_head(head_graph, head_path, bundle_id, provenance)
  labels = [c["name"] for c in examples.clips]
  constants = dict(
    MOTION_LABELS=labels,
    RESET_STATES=E.reset_states(examples),
    JOINT_NAMES=list(G1.ACTION_JOINT_NAMES),
    FREE_JOINT=E.FREE_JOINT,
    LENGTHS=[int(n) for n in examples.lengths.cpu()],
    OBS_DIM=TRACKER_JOINTS.obs_dim,
    ACTION_DIM=TRACKER_JOINTS.num,
    HISTORY=O.HISTORY,
    HEAD_SPAN=head_graph.span,
    HEAD_CODES=bool(head_graph.model.codes),
    REF_HEAD_EVERY=REF_HEAD_EVERY,
    REF_HEAD=ref_head,
  )
  template = (Path(__file__).parent / "miniverse_head_policy.py").read_text()
  source = "\n".join(f"{k} = {v!r}" for k, v in constants.items()) + "\n\n" + template
  assert len(source.encode()) < 64 * 1024, len(source.encode())
  (out / "policy.py").write_text(source)
  bundle = dict(
    version="v1",
    id=bundle_id,
    name="GPC 25-DoF tracker with learned head",
    description="Stage 1 25-DoF tracker on named references; the head model drives the neck.",
    primarySimulator="mujoco",
    embodiment=dict(kind="mjcf", path="embodiment/robot.xml"),
    models=[dict(id="tracker"), dict(id="head")],
    program=dict(apiVersion="dhr.python-policy/v1", entrypoint="policy:Policy"),
    commands=[
      dict(
        id="motion",
        kind="scalar",
        label="Motion",
        unit="clip",
        default=[0],
        range=[0, len(labels) - 1],
        step=1,
        frame="selection",
        sliceLength=1,
        update="on-release",
        restart="episode",
      ),
      dict(
        id="head_model",
        kind="scalar",
        label="Head model (1 on, 0 neck fixed)",
        unit="",
        default=[1],
        range=[0, 1],
        step=1,
        frame="selection",
        sliceLength=1,
        update="on-release",
        restart="episode",
      ),
    ],
    ui=dict(
      components=[
        dict(
          id="motion-selector",
          renderer="builtin/switcher",
          commandId="motion",
          options=dict(items=[dict(value=i, label=lbl) for i, lbl in enumerate(labels)], wrap=True),
        ),
        dict(
          id="head-toggle",
          renderer="builtin/switcher",
          commandId="head_model",
          options=dict(
            items=[dict(value=0, label="neck fixed"), dict(value=1, label="head model")]
          ),
        ),
      ]
    ),
    viewer=dict(camera=dict(framingScale=1.15)),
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
    tracker_onnx=str(tracker_path),
    tracker_onnx_sha256=E.sha256(tracker_path),
    head_onnx=str(head_path),
    head_onnx_sha256=head_sha,
    policy_sha256=E.sha256(out / "policy.py"),
  )
