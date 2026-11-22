# ruff: noqa: F821
# Miniverse controller template for the crouch CoLA policy. The exporter
# prepends constants (INITIAL_STATE, JOINT_NAMES, FREE_JOINT, OBS_DIM, ACTION_DIM, HISTORY,
# NUM_TOKENS, NUM_SEEDS); Miniverse supplies np, ControllerInitialState and
# StepResult. Not imported by the package.
#
# Each 50 Hz step runs the exported "policy" model once: the crouch-adapted
# prior samples four tokens from the current sensor frame with four uniforms
# drawn here, and the frozen decoder in the same graph maps the codes and the
# ten-frame history to joint targets. The selected sampler seed reseeds the
# uniforms at every episode start.


class Policy:
  physics_hz = 200
  policy_hz = 50
  publish_hz = 50
  control_loop = "policy-then-decimation"

  def initialize(self, context):
    self.model = context.models["policy"]
    self.last_time = -1.0
    self.last_seed = -1
    self.rng = np.random.default_rng(0)
    self.past = np.zeros((1, (HISTORY - 1) * OBS_DIM), dtype=np.float32)
    self.prev = np.zeros((1, ACTION_DIM), dtype=np.float32)
    self.last_uniform = np.zeros((1, NUM_TOKENS), dtype=np.float32)
    self.last_tokens = np.zeros((1, NUM_TOKENS), dtype=np.float32)

  def _seed(self, commands):
    value = int(float(commands["seed"][0]))
    if value < 0 or value >= NUM_SEEDS:
      raise ValueError("seed out of range")
    return value

  def initial_state(self):
    return ControllerInitialState(root_body_id="pelvis", **INITIAL_STATE)

  def reset_state(self, commands):
    return self.initial_state()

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
    seed = self._seed(step.commands)
    time = float(data.simulation_time)
    reset = step.policy_index == 0 or time <= self.last_time or seed != self.last_seed
    if reset:
      self.prev = np.zeros((1, ACTION_DIM), dtype=np.float32)
      self.rng = np.random.default_rng(seed)
    state = self.robot_state(data)
    uniform = self.rng.random((1, NUM_TOKENS)).astype(np.float32)
    outputs = self.model.run(
      {
        "robot_state": state,
        "past_obs": self.past,
        "prev_action": self.prev,
        "reset": np.asarray([[1.0 if reset else 0.0]], dtype=np.float32),
        "uniform": uniform,
      }
    )
    target = np.asarray(outputs["position_targets"], dtype=np.float32).reshape(27)
    action = np.asarray(outputs["action"], dtype=np.float32).reshape(1, ACTION_DIM)
    history = np.asarray(outputs["history"], dtype=np.float32).reshape(1, HISTORY * OBS_DIM)
    if not (np.isfinite(target).all() and np.isfinite(action).all()):
      raise ValueError("nonfinite policy output")
    self.past = history[:, OBS_DIM:].copy()
    self.prev = action.copy()
    self.last_uniform = uniform
    self.last_tokens = np.asarray(outputs["tokens"], dtype=np.float32).reshape(1, NUM_TOKENS)
    self.last_time, self.last_seed = time, seed
    return StepResult(
      actuation=target,
      metrics={
        "sampler_seed": float(seed),
        "pelvis_height_m": float(state[0, 2]),
        "action_rms": float(np.sqrt(np.mean(action * action))),
      },
    )
