# ruff: noqa: F821
# Miniverse controller template for the 25-DoF tracker with the learned head.
# The exporter prepends constants (MOTION_LABELS, RESET_STATES, JOINT_NAMES,
# FREE_JOINT, LENGTHS, OBS_DIM, ACTION_DIM, HISTORY, HEAD_SPAN, HEAD_CODES, REF_HEAD_EVERY,
# REF_HEAD); Miniverse supplies np, ControllerInitialState and StepResult. Not
# imported by the package.
#
# Model "tracker" is the frozen 25-DoF Stage 1 export on head-zeroed references.
# Its interface has no neck joints; it sees the robot state with the neck at
# zero and at rest, as in training, never the measured head, so head motion
# cannot feed back into the body policy. Model "head" reads only onboard body sensors (body joints,
# pelvis IMU) plus, in the code variants, the tracker's FSQ codes, and keeps its
# own frame buffer and low-pass / rate-limit / joint-limit filter state. With
# the "head_model" command at 0 the neck is held at zero, as in training.


class Policy:
  physics_hz = 200
  policy_hz = 50
  publish_hz = 50
  control_loop = "policy-then-decimation"

  def initialize(self, context):
    self.tracker = context.models["tracker"]
    self.head = context.models["head"]
    self.frame = 0
    self.last_time = -1.0
    self.last_motion = -1
    self.last_mode = -1
    self.past = np.zeros((1, (HISTORY - 1) * OBS_DIM), dtype=np.float32)
    self.prev = np.zeros((1, ACTION_DIM), dtype=np.float32)
    self.head_past = np.zeros((1, (HEAD_SPAN - 1) * 56), dtype=np.float32)
    self.head_filter = np.zeros((1, 4), dtype=np.float32)

  def _state(self, index):
    if index < 0 or index >= len(RESET_STATES):
      raise ValueError("motion index out of range")
    return ControllerInitialState(root_body_id="pelvis", **RESET_STATES[index])

  def initial_state(self):
    return self._state(0)

  def reset_state(self, commands):
    return self._state(int(float(commands["motion"][0])))

  def robot_state(self, data):
    positions = np.asarray(data.joint_positions, dtype=np.float64).reshape(-1)
    velocities = np.asarray(data.joint_velocities, dtype=np.float64).reshape(-1)
    root = positions[data.model.joint_slice(FREE_JOINT, velocity=False)]
    twist = velocities[data.model.joint_slice(FREE_JOINT, velocity=True)]
    if root.size != 7 or twist.size != 6:
      raise ValueError("native MuJoCo free-joint state required")
    q, qd = [], []
    for name in JOINT_NAMES:
      q.append(positions[data.model.joint_slice(name, velocity=False)][0])
      qd.append(velocities[data.model.joint_slice(name, velocity=True)][0])
    state = np.concatenate((root, twist, np.asarray(q), np.asarray(qd)))
    if not np.isfinite(state).all():
      raise ValueError("nonfinite generalized state")
    return state.astype(np.float32).reshape(1, 67)

  def step(self, step):
    data = step.sim_data
    motion = int(float(step.commands["motion"][0]))
    mode = 1 if float(step.commands["head_model"][0]) > 0.5 else 0
    if motion < 0 or motion >= len(RESET_STATES):
      raise ValueError("motion index out of range")
    time = float(data.simulation_time)
    reset = (
      step.policy_index == 0
      or time <= self.last_time
      or motion != self.last_motion
      or mode != self.last_mode
    )
    state = self.robot_state(data)
    if reset:
      self.frame = 0
      self.prev = np.zeros((1, ACTION_DIM), dtype=np.float32)
      self.head_filter = np.concatenate((state[:, 38:40], state[:, 38:40]), 1)
    # Neck view as in training: at zero and at rest.
    seen = state.copy()
    seen[0, 38:40] = 0.0
    seen[0, 65:67] = 0.0
    flag = np.asarray([[1.0 if reset else 0.0]], dtype=np.float32)
    out = self.tracker.run(
      {
        "robot_state": seen,
        "past_obs": self.past,
        "prev_action": self.prev,
        "reset": flag,
        "motion": np.asarray([motion], dtype=np.int64),
        "frame": np.asarray([self.frame], dtype=np.int64),
      }
    )
    target = np.asarray(out["position_targets"], dtype=np.float32).reshape(27).copy()
    action = np.asarray(out["action"], dtype=np.float32).reshape(1, ACTION_DIM)
    history = np.asarray(out["history"], dtype=np.float32).reshape(1, HISTORY * OBS_DIM)
    reference = np.asarray(out["reference"], dtype=np.float32).reshape(67)
    feeds = {"robot_state": state, "past": self.head_past, "filter_state": self.head_filter}
    feeds["reset"] = flag
    if HEAD_CODES:
      feeds["codes"] = np.asarray(out["fsq_codes"], dtype=np.float32).reshape(1, 16)
    h = self.head.run(feeds)
    head_target = np.asarray(h["position_targets"], dtype=np.float32).reshape(1, 2)
    buffer = np.asarray(h["buffer"], dtype=np.float32).reshape(1, HEAD_SPAN * 56)
    if not (np.isfinite(target).all() and np.isfinite(head_target).all()):
      raise ValueError("nonfinite policy output")
    target[25:27] = head_target[0] if mode == 1 else 0.0
    self.past = history[:, OBS_DIM:].copy()
    self.prev = action.copy()
    self.head_past = buffer[:, 56:].copy()
    self.head_filter = np.asarray(h["filter_state_out"], dtype=np.float32).reshape(1, 4).copy()
    self.last_time, self.last_motion, self.last_mode = time, motion, mode
    clip_frame = min(self.frame, LENGTHS[motion] - 1)
    self.frame += 1
    ref_head = REF_HEAD[motion][min(clip_frame // REF_HEAD_EVERY, len(REF_HEAD[motion]) - 1)]
    body_err = state[0, 13:38] - reference[13:38]
    return StepResult(
      actuation=target,
      metrics={
        "motion_index": float(motion),
        "head_model_on": float(mode),
        "reference_frame": float(clip_frame),
        "head_pan_target_rad": float(target[25]),
        "head_tilt_target_rad": float(target[26]),
        "head_pan_reference_rad": float(ref_head[0]),
        "head_tilt_reference_rad": float(ref_head[1]),
        "head_pan_rad": float(state[0, 38]),
        "head_tilt_rad": float(state[0, 39]),
        "pelvis_height_m": float(state[0, 2]),
        "pelvis_height_err_m": float(state[0, 2] - reference[2]),
        "body_joint_pos_rmse_rad": float(np.sqrt(np.mean(body_err * body_err))),
      },
    )
