# Stage 1 implementation record

This file records how `src/gpc_mjlab` implements the Stage 1 contract in
[gpc-mjlab-stage1-spec.md](gpc-mjlab-stage1-spec.md), the engineering choices
made where the papers and the specification are silent, and the validation
evidence. Values the spec selects (paper settings and accepted decisions) are
not repeated here except where an implementation detail depends on them.
Engineering choices are ours: they are not SuperMimic, Robo-GPC or BeyondMimic
paper values.

## Package map

| Module | Responsibility |
| --- | --- |
| `asset_zoo/robots/dollhouse_g1/dollhouse_g1_constants.py` | Pinned canonical asset, joint/action order, BeyondMimic actuation, default pose, tracked bodies, foot contact |
| `asset_zoo/robots/dollhouse_g1/restitution.py` | Foot-ground restitution calibration |
| `tasks/tracking/tracking_env_cfg.py`, `config/dollhouse_g1/` | MJLab environment composition and task registration |
| `tasks/tracking/mdp/kinematics.py` | Differentiable FK and link-origin velocities over the 67-scalar state |
| `tasks/tracking/mdp/{observations,rewards,commands,events,motion_library}.py` | Actor/encoder/critic features, reward and failure, motion clock and return sampler, physical randomization, reference library |
| `rl/{networks,replay,state_increments}.py` | FSQ tracker, world model, critic, replay and local increments |
| `tasks/tracking/rl/stage1*.py`, `real_env.py` | Trainer, real collection, evaluation, run lifecycle |
| `tasks/tracking/rl/export.py`, `miniverse_policy.py`, `telemetry.py` | ONNX inference graph, Miniverse bundle/controller, metrics and checkpoint publication |
| `scripts/{prepare_motions,train_stage1,evaluate_stage1}.py` | Thin CLIs |

MJLab owns the scene, MuJoCo Warp simulation, actuators, action application,
reset-mode randomization and the motion-command term. The environment declares
no MJLab reward, observation or termination terms and disables auto-reset: the
trainer evaluates the stateless `mdp` functions on the clean generalized state
after each step. Simulator collection and imagination therefore share one
implementation and one reward scale (MJLab's dt reward scaling is disabled).

## Data

| Item | Value |
| --- | --- |
| Corpus | `dollhouserobotics/bones-seed-50hrs-dollhouse-g1` (private) |
| Pinned revision | `7dae6da0c589375dd9e5d8d1a1c4bdc132333d8c` (HEAD when resolved); not the older `60927454` |
| Content | 24,155 clips (12,155 locomotion, 7,381 upper body, 4,619 turns; includes `_M` mirrors), 46.12 h at 30 Hz, shards `chunk_00..03.pt`; every file verified against `SHA256SUMS` by `gpc-prepare-motions` |
| Joint layout | `dps` is in canonical MJCF tree order (head pan/tilt after the waist); converted to canonical action order (neck last) by name |
| Root | `gts[:, 0]` is the pelvis origin, `grs` is XYZW; stored as WXYZ. FK from root and joints reproduces the stored body positions to 2.4e-7 m |
| Velocities | Stored body velocities do not equal link-origin velocities (errors up to several m/s or rad/s), so all velocities are re-derived from the resampled generalized coordinates |
| Resampling | 30 Hz to the 50 Hz policy rate: lerp for position/joints, slerp for orientation; central differences for linear/joint velocities and body-frame quaternion-log differences for angular velocity |
| Filtering | None: every manifest clip is retained (`excludedClips` is empty) |
| Split | Source-motion-disjoint: a clip and its `_M` mirror share a group; `sha256(group)[:8] mod 100 < 5` is validation. The converter fails if a group appears in both splits |

The prepared manifest written next to the converted arrays records the
revision, per-file checksums, layout, split rule, clip/hour totals per split
and the checksums of the converted arrays. Its exact values for the validation
run are recorded in the validation section below and on the Miniverse run.

## Robot and actuation

The canonical `g1_body25_head2` MJCF (`DollhouseRobotics/robots@3e5fc3b`,
sha256 `f90cf185…a863`) is loaded from the pinned `dollhouse-robots` package
and verified by hash. Its 27 placeholder actuators are replaced by one MJLab
position actuator per joint in canonical action order, with the BeyondMimic
nominal stiffness/damping/effort/armature formulas and action scales; the neck
uses the specification's provisional values.

Passive dynamics reconciliation: canonical joint damping (0.05) and friction
loss (0.2) are retained in both training and deployment; joint armature is
replaced by the BeyondMimic motor-group value. Collision geoms keep their
canonical shapes and contact bits; non-foot collision geoms use condim 1 and
foot capsules condim 3 with priority 1 (MJLab G1 convention), nominal friction
0.6 (randomized during training).

Restitution 0.5 (spec decision): MuJoCo has no restitution coefficient, so the
foot capsules' contact `solref` damping ratio is calibrated by
`restitution.py`. A single foot (canonical capsules and inertia, training
integrator/timestep/solver) is dropped flat at 1 m/s with gravity off and the
rebound/impact normal-velocity ratio is bisected to 0.5 at time constant 0.02
s. Result: damping ratio 0.2764. The soft contact makes the response speed
dependent: measured restitution 0.39 at 0.25 m/s, 0.32 at 0.5 m/s, 0.50 at
1 m/s, 0.61 at 2 m/s and 0.64 at 3 m/s; MuJoCo's default solref gives 0.12 at
1 m/s. The robot/ground combination uses the foot geom's solref through its
higher priority. This is an engineering mapping, not PhysX semantics.

Solver: dt 0.005 s, decimation 4 (50 Hz policy), implicitfast integrator,
pyramidal cone, 10 solver and 20 line-search iterations (MJLab tracking
defaults); per-world contact and constraint budgets of 64 and 512. Iteration
limit warnings are expected at these budgets; constraint overflow is logged
(`sim/max_nefc`, `sim/nefc_overflow_fraction`).

## Engineering choices

### Representation and features

- State: pelvis position (env-local), WXYZ quaternion, world link-origin
  linear velocity, body-frame angular velocity (the MuJoCo free-joint qvel),
  27 joint positions and velocities in action order (67). Body states for
  rewards come from differentiable FK; verified against MuJoCo to 1e-8 m in
  pose, 6e-6 in linear and 2e-7 in angular velocity.
- MJLab position actuators have no internal dynamic state, so generalized
  coordinates plus realized context are treated as Markov.
- Encoder window: torso features from one alignment transform frozen across
  +1..+10 frames, expressed relative to the actual torso in robot-yaw axes;
  orientation as the first two rotation-matrix columns. Yaw extraction uses
  the projected body x axis (no `atan2`), so the same function exports to ONNX.
- Actor observation: sensed joint position (true + calibration bias) minus
  default pose, joint velocity, pelvis gyro, projected gravity, previous
  executed normalized action. Uniform noise per spec is drawn outside the model.
- Action: the decoder output is clipped to ±5 normalized units in collection,
  imagination and deployment alike, purely as a numerical guard
  (`real/action_clip_fraction` and `actor/action_clip_fraction` are logged).
- Critic input: local state (pelvis height, gravity in pelvis frame, linear
  velocity in pelvis frame, gyro, joints), normalized context, previous action,
  the 690 encoder features, original-global torso anchor errors (6) and the
  remaining clip frames saturated at 500 and scaled to [0, 1].

### Networks and normalization

- Hidden activations: ELU for encoder, decoder and critic; SiLU with LayerNorm
  for the 3x2048 dynamics MLP. PyTorch default initialization; decoder output
  layer scaled by 0.01 so the initial policy commands the default pose.
- FSQ: `round(3 tanh(e))`, straight-through, decoder input codes/3, as the spec
  selects. Rounding is half-to-even built from Floor/compare operations,
  bit-identical to `torch.round` (checked on 10^7 values), because the
  Miniverse ONNX runtime allowlist rejects `Round`.
- Fixed input normalizers (mean/std, std floor 1e-2) fitted once on the 64-step
  initial replay fill for encoder features, decoder history (previous-action
  channels left unscaled), dynamics inputs, increments (std floor 1e-4),
  failure features and critic features (context and previous-action left
  unscaled). They are part of the checkpoint and the exported graph.
- Critic output is scaled by 100 (returns reach 500).
- Adam epsilons 1e-8, no weight decay, world-model and critic betas
  (0.9, 0.999) (PyTorch defaults); actor betas (0.9, 0.95) per spec.

### World model

- Dynamics predicts a 66-scalar local increment: pelvis displacement and
  linear-velocity change in heading axes, rotation increment as a body-frame
  rotation vector composed on the tangent space, angular-velocity change and
  joint changes. Inputs: local state, executed action and normalized context;
  no global XY or yaw.
- Loss: per-step mean squared error of the increment between the predicted
  and true next state, normalized by the increment std, summed over the
  8-step autoregressive window, plus the failure BCE. Rewards and observations
  are analytic, so they have no loss terms.
- Failure head: MLP (512, 256) on signed pelvis height and gravity-z
  differences to the original reference plus local state, trained with BCE
  on hard physical failures only.

### Imagination, critic and loop

- Imagined episodes stop at clip completion: the step that reaches the final
  clip frame has termination weight 1 and later steps are masked out of the
  critic loss. Artificial 10 s timeouts are not modeled; imagination continues
  while the clip lasts. Survival uses the learned failure probability.
- The actor loss is the negative mean imagined return divided by the horizon.
  Gradient flows through the frozen world model, the analytic reward, the
  sensor-noise-corrupted observation history and the FSQ straight-through
  estimator into both encoder and decoder.
- Critic targets: SM Eq. 3 lambda returns from the critic before fitting,
  fixed during 5 epochs of 4 shuffled minibatches over the 32x4096 imagined
  states.
- UTD 0.4 is implemented as alternating 2 and 3 collected vector steps per
  iteration (exactly 2.5 on average), an operational interpretation as the
  spec notes. All batch sizes are per GPU; this implementation is single-GPU.
- Return sampler (unpublished details): estimate of a bin is the EMA (rate
  0.25) of normalized discounted returns of episodes that started in it,
  normalized by the maximum discounted return over that episode's available
  horizon (10 s or remaining clip); unvisited bins start at 0 (hardest);
  start frames uniform within a bin; historical component accumulates the
  current-difficulty probabilities each iteration.
- Replay: per-env segment ids change at every reset and at every collection
  gap, so model windows and reconstructed imagination histories never cross a
  boundary. Imagination starts sample any stored state whose segment has at
  least one step; earlier history is reconstructed from the same segment with
  reset padding.
- The imagined policy step (encoder features, FSQ tracker, dynamics, reward,
  failure head, observation and critic features) is fused with
  `torch.compile`. On the RTX 5090 at the specification batch (4096 x 32) it
  takes 0.44 s per actor update instead of 7.06 s eager; actor gradients
  match eager to 1.0e-7 relative error and rewards to 3e-6. Compilation costs
  about 9 minutes once per process.
- Learning rate: cosine from 2e-4 to 6e-6 over 250,000 iterations, then
  constant, applied to all three optimizers.

### Evaluation, preservation and resume

- Evaluation uses a separate MJLab environment (training physics
  randomization and sensor noise, no reset perturbation, no action noise),
  starting every selected clip at frame 0 for up to 10 s. It forks the global
  RNG. The training environment, its episodes, clocks, histories, counters,
  randomized model fields and the sampler are never touched; a digest of all of
  them is compared before and after every evaluation and logged as
  `eval/training_state_preserved`.
- Evaluation clips: a deterministic half/half selection of validation and
  training clips longer than 1 s. Held-out world-model errors (1, 8 and 32
  steps) are measured on the evaluation rollouts, which never enter replay.
- Native resumable state (`resume.pt`) holds networks, normalizers, optimizers,
  sampler, replay and RNG. On resume, live simulator episodes are restarted
  with fresh segment ids; the replay sequence is broken across the gap.

### Export and Miniverse

- The ONNX graph contains the training functions themselves: torso FK,
  encoder features over a padded reference bank of the switcher clips, FSQ,
  decoder, history update with reset padding and the action-to-target map.
  The controller (`miniverse_policy.py`) only reads native MuJoCo state, keeps
  the 9 past observations and executed previous action, and counts frames.
- Deployment differences: nominal physics, no sensor noise, no calibration
  bias, no episode timeout or failure reset; motion clips play once and hold
  the final pose.
- The embodiment is the canonical MJCF edited only where training differs
  (solver options, armature, actuator gains/limits with unclipped targets,
  foot contact, condim). The builder asserts that every compiled geometry,
  contact, inertia, joint and actuator array equals MJLab's training entity.
- Each policy checkpoint is checked for native/ONNX Runtime parity (32 random
  inputs) and in a native-MuJoCo closed loop that runs the bundle's own
  `policy.py` and ONNX model for every switcher clip while recomputing the
  action with the training code; both are recorded in
  `exports/iter_*.json` and as `export/*` metrics.

## Validation plan (recorded before launch)

This is a finite validation of the Stage 1 implementation, not the 320,000
iteration training run.

| Item | Value |
| --- | --- |
| Host | One new Vast.ai RTX 5090 instance 59173213 from offer 52827180 (Nevada), billed at $0.7407/h including 200 GB disk (offer listed at $0.6685/h before storage) |
| Initial budget | 40 rental hours or $30, whichever comes first; extended only with a recorded reason |
| Disposition | Destroy the instance when the gates pass or a blocker makes more spending unproductive; durable evidence is kept on Miniverse and in the orb |
| Configuration | `Stage1Cfg` defaults (4096 envs, 64-step fill, specification batch sizes), seed 1, eval seed 12345; only `--iterations` set |
| Corpus | Full pinned 50-hour corpus prepared on the host by `gpc-prepare-motions` |

Commands (on the host, repository at the launch commit):

```bash
uv sync --extra cu130
uv run gpc-prepare-motions --source data/bones-seed-50h --output data/motions
uv run gpc-train-stage1 --motions data/motions --run-dir runs/stage1-val-5090 --iterations 20000
uv run gpc-evaluate-stage1 --motions data/motions --run-dir runs/stage1-val-5090 \
  --report runs/stage1-val-5090/preservation_report.json
uv run gpc-check-miniverse BUNDLE@REVISION --motions 6 --report runs/stage1-val-5090/check.json
```

Acceptance gates, measured on the validation run unless stated:

1. Mechanics: exactly 64 collection-only vector steps before the first update;
   no non-finite loss; resume from `resume.pt` continues the same Miniverse
   run and iteration count.
2. Telemetry: metrics flushed during training with no gap above 30 s and no
   unrecovered flush failure.
3. Checkpoints: every saved policy checkpoint has a ready Miniverse revision;
   native/ONNX parity at most 1e-4 on joint targets with zero FSQ code
   mismatches; the closed-loop exported action differs from the training-code
   action by at most 1e-4.
4. Preservation: `eval/training_state_preserved = 1` at every evaluation and
   the standalone `gpc-evaluate-stage1` report shows equal fingerprints and
   per-env episode state with nonzero progress; episode-length metrics show
   no drop to zero around evaluations.
5. World model: final held-out pelvis position error at most 0.03 m at 1 step
   and 0.10 m at 8 steps, each at least 50% below the first evaluation after
   the initial fill.
6. Real tracking: held-out validation-clip normalized return at least 0.25
   above iteration 0 and validation success (no physical failure within the
   evaluation window) of at least 50%; mean training episode length at least
   twice its initial value.
7. FSQ and actuators: encoder gradient norm above zero throughout; at least 3
   of 7 levels used per scalar on average; tanh saturation below 50%; mean
   actuator saturation below 20%.
8. Published checkpoint: `gpc-check-miniverse` passes on the final checkpoint
   revision and its switcher references survive longer than the untrained
   baseline (about 1 s).
