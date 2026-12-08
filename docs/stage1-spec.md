# super-adapter training specification

Status: accepted Stage 1 / Stage 1b formulation for `super-adapter`.
Last updated: 2026-12-06.

`super-adapter` is a fork of `gpc-mjlab` (branch
`t3/world-adapter-shoe-ablations` at `75625da`) that keeps its Stage 1
model-based tracker trainer, the Stage 1b world adapter (AnyAdapter), push
episodes and shoe randomization, and replaces one thing: the Robo-GPC 16x7 FSQ
bottleneck between the motion encoder and the decoder is replaced by
SuperMimic's native continuous latent (see "Policy representation"). The
purpose is an ablation of the representation with everything else held fixed.

Because there are no discrete codes, the GPC Stage 1.5 consolidation, Stage 2
token prior, CoLA tasks (joystick, crouch, safe-fall, get-down) and head
model of `gpc-mjlab` do not apply and were removed from this repository, with
their sections of this specification. They remain in `gpc-mjlab`.

No implementation or training run is authorized or started by this document.
Existing ProtoMotions/Newton recipes are reference material, not implicit
defaults for the new implementation.

## Sources and precedence

- **SM**: [SuperMimic, arXiv:2610.28480v1](https://arxiv.org/pdf/2610.28480v1),
  especially Sections 3.1 through 3.3, Appendix A, Tables A.1 and A.4,
  Algorithm A.1, Appendix D.1 and Table A.5.
- **RG**: [Robo-GPC, Compliant Robotic Control with Generative Pretrained
  Controllers, supplied ICLR 2027 manuscript](https://ampcode.com/user-content/attachments/9a3d32bc22a41600bbddfbe2b8e4597df680c6435112ac00d640953b4b6d6071-GPC_ROBO_-1.pdf),
  especially Sections 3.1 and 3.2, Equation 1 and Appendix A.3.
- **BM-code**: [BeyondMimic's original tracking configuration](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py),
  pinned at `9db915838b17785c6fec90c91fe80b95b147e1bd`, for restitution,
  the training timeout and
  [body-pose reference alignment](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py#L284-L294).
- **BM-actuation**: [BeyondMimic's G1 actuator configuration and action scales](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/whole_body_tracking/robots/g1.py),
  at the same pinned revision, for nominal body-joint PD gains and the
  action-scale rule.
- **MJLab-code**: [G1 tracking setup](https://github.com/mujocolab/mjlab/blob/dcdf6ce519abfd2ea45e9503ae6fb650b75bb869/src/mjlab/tasks/tracking/config/g1/env_cfgs.py)
  and [base tracking task](https://github.com/mujocolab/mjlab/blob/dcdf6ce519abfd2ea45e9503ae6fb650b75bb869/src/mjlab/tasks/tracking/tracking_env_cfg.py),
  pinned at `dcdf6ce519abfd2ea45e9503ae6fb650b75bb869`, for implementation
  defaults explicitly adopted here, not unpublished SuperMimic settings.
- **Robot asset**: [Dollhouse Robotics robots](https://github.com/DollhouseRobotics/robots),
  pinned at `62aebbf1bb3f8b2518aceef45ed39e8b475744cb`, for the canonical
  `g1_body25_head2` definition and colocated resources.
- **Miniverse SDK**: `miniverse-sdk` 0.9.2 from PyPI (the `miniverse` Python
  package and executable), pinned in `pyproject.toml`; follow its installed
  `miniverse agent-help` topics and the
  [miniverse skill](https://github.com/DollhouseRobotics/miniverse/tree/main/skills/miniverse).
  Versions 0.8 and earlier targeted a cloud training API that is retired.
- **ER**: [Extreme-RGMT, arXiv:2607.20110v1](https://arxiv.org/pdf/2607.20110v1),
  Table II, for the selected additional dynamics-randomization ranges, and
  Sections IV-C and V for Stage 1.5 stratification, PACE and STAR.
- **GPC-code**: [ProtoMotions original-GPC prior experiment](https://github.com/NVlabs/ProtoMotions/blob/b43fc6fcfebb4996eb651dda8ea8ce981c5433a6/examples/experiments/gpc/prior.py),
  pinned at `b43fc6fcfebb4996eb651dda8ea8ce981c5433a6`, together with its
  inherited [optimizer defaults](https://github.com/NVlabs/ProtoMotions/blob/b43fc6fcfebb4996eb651dda8ea8ce981c5433a6/protomotions/agents/base_agent/config.py),
  [supervised trainer](https://github.com/NVlabs/ProtoMotions/blob/b43fc6fcfebb4996eb651dda8ea8ce981c5433a6/protomotions/agents/supervised/agent.py),
  [shared training loop](https://github.com/NVlabs/ProtoMotions/blob/b43fc6fcfebb4996eb651dda8ea8ce981c5433a6/protomotions/agents/base_agent/agent.py)
  and [packaged SOMA runtime configuration](https://github.com/NVlabs/ProtoMotions/blob/b43fc6fcfebb4996eb651dda8ea8ce981c5433a6/data/pretrained_models/gpc_prior/soma_bones/resolved_configs.json).
  This is implementation evidence, not proof of historical paper-run settings;
  the packaged configuration was regenerated.
- **Decision**: an explicit choice made while building this specification.

For Stage 1, use published SuperMimic values wherever available, including
its policy representation (continuous 32-D tanh-bounded latent, SM Table A.4).
Explicit decisions in this file take precedence. If the paper does not
specify a detail, record it as unresolved rather than silently importing an
old recipe or framework default.

Decision (owner, 2026-12-05): `super-adapter` uses SuperMimic's native
continuous latent instead of `gpc-mjlab`'s Robo-GPC FSQ contract. `gpc-mjlab`
chose SuperMimic's model-based policy optimization with Robo-GPC's discrete
representation so that its tracker could teach a token prior; this repository
drops that requirement to measure what the discrete bottleneck costs or buys
for tracking, push recovery and shoe adaptation. Every other Stage 1 and
Stage 1b setting is unchanged from `gpc-mjlab` at `75625da`.

The first comparison (2026-12-06) re-ran the three Phase 6 push arms with only
`latent_dim = 32` changed (launch configs copied from the FSQ runs' `run.json`,
`probe_share = 0`). Results and evidence are in
[supermimic-latent-ablations.md](supermimic-latent-ablations.md). No metric
constant, reward or randomization setting changed.

## Confirmed method and teacher contract

| Item | Selected contract | Source |
| --- | --- | --- |
| Training method | Deterministic actor improved by backpropagation through time through a learned dynamics model; not PPO | SM, Decision |
| Collection policy | Current tracker with additive action noise; store the executed noisy action in replay | SM Section 3.1 |
| World-model training | Autoregressive prediction on logged replay windows and executed actions | SM Section 3.2 |
| Policy update | Critic-bootstrapped imagined return with differentiable survival weights | SM Section 3.3 |
| Critic training | Squared error to fixed, detached lambda-return targets from imagined transitions | SM Equation 3 |
| Model during actor update | Freeze model weights while retaining derivatives through model inputs and imagined state transitions | SM |
| Encoder and decoder | Train jointly through the imagined tracking objective; gradients pass through the continuous latent directly | SM |
| Reference encoder | Compress the future reference window into a 32-D latent bounded by tanh; no quantization | SM Table A.4 |
| Decoder | Consume the continuous latent and local proprioceptive history; no direct reference-motion, global trajectory or privileged-state bypass | SM (Appendix B, Eq. A.1), RG separation kept |
| Actor privilege restriction | Do not expose anchor or root position as decoder sensor inputs. Base linear velocity is exposed as a noisy state-estimate input (see Observations) | RG Section 3.2, amended by Decision |
| Privileged training inputs | World model and critic may use physical state and realized simulator context; these are not decoder inputs | SM, RG |
| Encoder/decoder separation | Decoder operates from local observations and the latent `z`; the encoder is the only consumer of reference frames | SM Eq. A.1 |

Use the BeyondMimic body-pose alignment specified below for the motion
reference. This explicit decision supersedes Robo-GPC Section 3.2's ambiguous
reanchoring description, including its reference-heading wording. Reference
features and actor observation conventions are specified below. The existing
repository is not an implicit authority for any other unselected setting.

## Policy representation and network sizes

| Component | Selected value | Source |
| --- | --- | --- |
| Latent | Continuous, `latent_dim = 32` (`Stage1Cfg.latent_dim`) | SM Table A.4 ("The latent z is 32-dimensional and bounded by tanh") |
| Latent bound | `z = tanh(enc(g))`, elementwise, in (-1, 1) | SM Table A.4 |
| Quantization | None (no FSQ, no codebook, no straight-through estimator) | SM |
| Latent regularization | None for the motion-tracking interface | SM: the only latent loss in the paper is the velocity encoder's alignment loss (Appendix G), which this repository does not train |
| Motion encoder hidden widths | 2048, 1024, 512, 256 | SM Table A.4 |
| Motion encoder output width | 32 | SM Table A.4 |
| Future-reference window | 10 policy samples at offsets 0, 5, ..., 45; at 50 Hz, 0 through 900 ms | CQ acceptance; SM public-code spacing (unchanged from gpc-mjlab) |
| Decoder hidden widths | 2048, 1024, 512, 256 | SM Table A.4 |
| Decoder inputs | `z` and the last 10 observations, oldest to newest | SM Table A.4; layout Decision (unchanged) |
| Decoder output width | 25 normalized joint-setpoint actions on the 25-DoF interface; mapping specified below | Target robot, Decision |
| Dynamics hidden widths | 2048, 2048, 2048 | SM Table A.4 |
| Critic hidden widths | 256, 128 | SM Table A.4 |
| Goal interfaces in this scope | Motion tracking only; no velocity interface or additional goal encoders | Decision, Stage 1 scope |

Our decisions, not SuperMimic settings, carried over unchanged from
`gpc-mjlab` so that only the latent differs between the two codebases:
activations (ELU in encoder/decoder), the fixed input normalizers, the decoder
output layer scaled by 0.01 with zero bias at initialization, the encoder kept
in FP32 outside bf16 autocast, the policy EMA, the actor learning-rate
multiplier and trigger, the CQ reward/contact recipe, and the Stage 1b adapter.
The encoder's last linear layer and the decoder's first linear layer change
shape (16 -> 32), so those two layers draw different initial weights from the
same seed; the world model and critic are initialized identically.

Metric replacement (Decision): FSQ code usage/saturation metrics are replaced
by `latent/*` statistics of the first imagined step's latents in each actor
update: mean |z|, fraction of entries with |z| > 0.99 (tanh saturation),
mean and minimum per-dimension standard deviation over the batch, the number
of dimensions with standard deviation above 0.05, and the participation ratio
of the batch covariance (`effective_dims`). The ONNX export's auxiliary
`fsq_codes` output is replaced by `latent` (32 floats); parity reports its
max absolute native/ONNX difference instead of code mismatches.

## Nominal body-joint actuation

Use BeyondMimic's nominal G1 PD gains and action scales for the 25 retained
body joints, mapped by joint name onto the Dollhouse asset. These values are
authoritative over incidental defaults in the current tracker. MJLab supplies
the actuator implementation; its unmodified 29-DoF robot configuration is not
the Dollhouse robot.

The joint target is the default pose plus the per-joint action scale times the
normalized action, not a residual added to the reference joint pose.
BeyondMimic defines the scale as 0.25 times nominal effort limit divided by
nominal proportional gain. Its gains use natural frequency 10 Hz and damping
ratio 2, with the motor-group armatures in BM-actuation. Preserve the source
constants and formulas rather than treating rounded table values as exact.

| Retained body-joint group | Nominal Kp | Nominal Kd | Nominal effort limit, N m | Action scale, rad per action unit |
| --- | --- | --- | --- | --- |
| Hip pitch/yaw and waist yaw | 40.179238 | 2.557890 | 88 | 0.547546 |
| Hip roll and knees | 99.098428 | 6.308802 | 139 | 0.350661 |
| Ankle pitch/roll and waist pitch/roll | 28.501246 | 1.814446 | 50 | 0.438577 |
| Shoulder axes, elbows and wrist roll | 14.250623 | 0.907223 | 25 | 0.438577 |

The selected PD-gain and motor-strength randomizers act around these nominal
parameters. Keep action scales fixed at their nominal values; do not
recalculate them from randomized gains or effort limits and thereby change
the action interface or cancel part of the intended randomization.

BeyondMimic's wrist pitch/yaw joints do not exist on Dollhouse and are omitted.
The two Dollhouse neck joints have no BeyondMimic counterpart. Use provisional
Dollhouse values Kp = 20, Kd = 1.068142, effort limit = 8 N m and nominal
angle = 0 for both joints, giving action scale = 0.1 rad. These follow the
current asset/robot configuration and require hardware identification; they
are not BeyondMimic parameters or validated deployment gains.

Use the canonical Dollhouse 27-actuator `g1_body25_head2` definition from
[`DollhouseRobotics/robots`, revision 62aebbf1bb3f8b2518aceef45ed39e8b475744cb](https://github.com/DollhouseRobotics/robots/blob/62aebbf1bb3f8b2518aceef45ed39e8b475744cb/src/dollhouse_robots/unitree_g1/g1_body25_head2.xml).
Its MJCF SHA-256 is
`f90cf1855b75c26f3a68f8384e9b809e30b5a7161b8239b9708d055b2600a863`.
This source supersedes the earlier `g1-gpc` asset copy. Resolve the pinned
definition and resources through the robot package, and keep project-specific
actuation/configuration in the robot-owned directory described in `AGENTS.md`.
Verify joint order, passive dynamics, meshes and runtime actuator semantics
against the selected training contract. Do not silently select the fixed-camera
variant, which has only 25 actuators despite its historical 27-DoF name.
Use BeyondMimic's knees-bent default joint pose on retained joints, zero for
otherwise unspecified joints and both neck axes. Materialize the joint-name
mapping explicitly rather than relying on source-library joint order.

Policy control is 50 Hz; physics is 200 Hz with four steps per action. Retain
effort saturation and physical joint constraints. Do not directly clamp PD
targets to joint-position limits: low-gain targets also request torque. Any
additional action bound must be broad, shared by real and imagined execution,
and validated with saturation metrics before selection; no numerical bound
has yet been chosen. Ported actuator and deployment parity must be checked.

## Observations, history and sensor noise

Use SuperMimic's proprioceptive observation and last-10-observation history,
adapted from the paper's 29 actuators to Dollhouse's 27. The motion encoder
receives 10 future reference frames. These are separate temporal inputs: the
decoder receives past/current robot observations and the continuous latent, not the
future reference frames directly.

| Per-frame observation | Dollhouse dimensions | Additive sensor-noise distribution | Source |
| --- | --- | --- | --- |
| Joint positions relative to the default pose | 27 | Uniform [-0.01, 0.01] rad per dimension | SM Table A.1, Decision |
| Joint velocities | 27 | Uniform [-0.5, 0.5] rad/s per dimension | SM Table A.1, Decision |
| Base angular velocity from the IMU | 3 | Uniform [-0.2, 0.2] rad/s per dimension | SM Table A.1, Decision |
| Gravity projected into the base frame | 3 | Uniform [-0.05, 0.05] per dimension | SM Table A.1, Decision |
| Previous normalized action | 27 | No additional sensor corruption | SM Table A.1, Decision |

Each observation has 87 scalars, in the table's order. The last 10
observations include the current observation and nine preceding observations,
each paired with its previous action. This gives 870 history scalars and, with
the selected 16D latent, 886 decoder inputs. These dimensions are derived; the
corresponding stock-G1 paper observation has 93 scalars per frame.

The frame has no base linear velocity and needs no state estimation, as in
Robo-GPC Section 3.2. This is our decision of 2026-11-16 and supersedes the
2026-11-05 decision that added the pelvis-frame base linear velocity (an
odometry estimate on the robot, BeyondMimic's `base_lin_vel` with ±0.5 m/s
noise) to make a 90-scalar frame. That term was added after the Stage 1
validation run without it drifted 0.4–0.6 m in 10 s while holding a single
standing pose; watch standing drift in the next run. The rewards are
unchanged. Checkpoints with the 90-scalar frame are not compatible with the
current code, including every Stage 1, 1.5 and 2 checkpoint and every
downstream policy trained from 2026-11-05 until this change.

The decoder does not receive absolute root or anchor position, privileged
simulator context or a direct reference-motion input. Position has no stable
origin in open-ended token generation, and odometry position drifts. Joint
positions are offsets from the default pose, not the absolute positions used
by the existing SuperMimic-style tracker.

Sensor noise is sampled outside the deterministic world model. Use the same
sensor-noise distributions for the actor in real collection and imagined
rollouts; the model supplies noise-free observations before actor corruption
as in SM Sections 3.1 through 3.3. Do not make the model learn the sensor-noise
realization. Sensor noise is separate from the Gaussian action noise used
during collection and from persistent joint-calibration randomization.

Use the asset's pelvis IMU frame for gyro and projected gravity, with an
explicit transform if the deployment IMU mounting differs. Joint observations
use the canonical 27-joint action order. Sample fresh, independent uniform
sensor noise per dimension and timestep; retain that sampled frame unchanged
when it moves into history. During imagination, carry the real seed history
and append newly predicted, corrupted observations rather than redrawing old
noise.

Flatten history oldest to newest. At reset, repeat the first sampled sensor
observation ten times with zero previous-action entries. Thereafter previous
action is the executed normalized command, including collection noise and any
selected action clipping, before joint scaling. Use that same action
convention for smoothness. Joint-calibration bias is specified separately in
the physical-randomization section.

### Fixed joints removed from the policy interface (owner, 2026-11-21)

Owner decision of 2026-11-21: future runs that hold joints fixed (in practice
`head_pan_joint` and `head_tilt_joint`) remove them from the learned models
entirely rather than masking them. This is our adaptation; neither paper has
fixed joints. Set `Stage1Cfg.fixed_joints`, with a corpus prepared with the
same `--zero-joints` (`ms-prepare-motions` records them as `zeroedJoints`, and
Stage 1 refuses a mismatch).
`observations.PolicyJoints` defines the controlled joints once, in canonical
order without the fixed joints, and every policy-facing width follows from it.
With two fixed joints:

- The action, decoder output and previous action are 25-wide. The actor
  frame has 25 joint offsets, 25 joint velocities, gyro, gravity and the
  previous action: 81 scalars, 810 in the ten-frame history. Sensor-noise
  scales and slices cover only these channels.
- Encoder frames keep only the controlled joints' reference positions and
  velocities: 65 scalars per frame, 650 in all.
- The world model receives a 60-scalar local state and the 25-wide action and
  predicts 31 velocity deltas: pelvis 6 plus 25 joints. State-error
  supervision has 62 channels. Analytic integration holds fixed joints at the
  default pose with zero velocity, because their PD targets stay at the
  default.
- Critic features, replay `obs`/`action` and the Stage 2 prior observation use
  the same widths. Physical context stays 113 (or wider with shoes).
- The robot, MJCF, corpus (qpos 34, qvel 33), the 67-scalar physical state,
  kinematics, tracked bodies, rewards and terminations stay 27-joint. At the
  environment boundary, in real collection and in the imagined step, a
  25-wide action expands to 27 normalized targets with zero at fixed joints,
  so their PD targets are the default pose. The action-rate term sums over
  controlled joints only, which equals the 27-wide sum with zeros.
- Stage 2 reads the teacher's interface from its stored Stage 1 or 1.5 cfg and
  records it as `controlled_joints` in the teacher record. CoLA tasks and
  every export read it from that record. A Stage 1.5 cfg must match its
  initializing Stage 1 interface.
- Exported graphs keep the 67-scalar `robot_state` input and the 27-wide
  `position_targets` output, with fixed joints at the default. `prev_action`,
  `action`, `past_obs` and `history` have the controlled widths, and
  controllers receive them as the `ACTION_DIM` and `OBS_DIM` constants.

The 25-DoF run of 2026-11-21 to 2026-11-22 predates this decision: it kept the
27-wide networks and zeroed the fixed joints' decoder outputs. That code was not
merged; its checkpoints load only with the branch bundle stored beside them
(`dollhouserobotics/G1-25-DOF-GPC`, `code/`). Without fixed joints every
width, state dict and ONNX contract is the full 27-joint one, unchanged.

## Motion-reference and reward alignment

Use BeyondMimic's body-pose reward alignment for the motion reference,
including the future window supplied to the encoder. Applying that alignment
to a future encoder window is our adaptation, not a published SuperMimic or
Robo-GPC implementation detail.

| Component | Selected contract | Source |
| --- | --- | --- |
| Anchor body | Dollhouse `torso_link`, distinct from the failure-check pelvis | BM-code, Decision |
| Horizontal anchor | Actual robot torso X and Y | BM-code, Decision |
| Vertical anchor | Current reference torso Z, not actual robot torso Z | BM-code, Decision |
| Heading alignment | Rotate reference body poses toward actual robot torso heading using the yaw-only component of robot-anchor orientation times inverse reference-anchor orientation | BM-code, Decision |
| Body positions and orientations | Apply the same rigid transform to both, preserving the reference body's configuration | BM-code, Decision |
| Global anchor rewards | Compare actual anchor position and orientation against the original, unaligned global reference | BM-code, Decision |
| Body velocity rewards | Retain world-frame reference linear and angular velocities, as in BeyondMimic | BM-code, Decision |

For the encoder window, compute one transform from the current robot and
current reference torso poses and apply it to all future reference poses.
Subtract the current reference torso position, rotate by the selected yaw-only
alignment, and translate to robot torso XY and current reference torso Z.
Do not independently recenter every future frame: that would erase the
reference's intended root displacement through the window. This extension to
future frames is an explicit implementation choice.

This alignment removes current horizontal displacement and heading mismatch
from the body-pose target while retaining reference height and roll/pitch
structure. Separate global anchor rewards retain the global tracking objective.
It does not authorize a direct reference or global-state input to the decoder.
After the selected alignment, express encoder torso positions relative to
the current actual torso position, with axes rotated by current robot yaw.
Express orientations and velocity vectors in those same yaw-local axes.
Rotate reference encoder velocities by the alignment rotation before this
coordinate conversion; reward velocities remain the original world-frame
targets, as already selected. The alignment is frozen across each future
window, not differentiated as a time-varying coordinate frame within it.

| Per-future-frame encoder feature | Scalars |
| --- | --- |
| Aligned torso position | 3 |
| Aligned torso orientation, first two rotation-matrix columns | 6 |
| Aligned torso linear velocity | 3 |
| Aligned torso angular velocity | 3 |
| Reference joint positions in canonical action order | 27 |
| Reference joint velocities in canonical action order | 27 |

Each frame has 69 scalars. Concatenate frames chronologically, +1 through
+10 policy steps, for 690 encoder inputs at 50 Hz. Joint reference positions
are absolute joint angles; the decoder's measured joint-position offsets
remain relative to its default pose. This complete feature/offset convention
is our explicit adaptation, not fully specified by either paper. Clip-end
padding is defined in the episode-boundary section below.

## Rewards

Use SuperMimic Table A.2's motion-tracking reward terms, weights, exponential
scales and reductions, with the previously selected BeyondMimic alignment.
Use the same objective for simulator collection and imagined policy returns;
compute rewards analytically from physical or predicted state as specified in
the world-model section below.

| Term | Weight | Kernel scale | Error or penalty |
| --- | --- | --- | --- |
| Body position | 1.0 | 0.3 m | Mean squared Euclidean position error across tracked bodies after the selected body-pose alignment |
| Body orientation | 1.0 | 0.4 rad | Mean squared rotation-angle error across tracked bodies after the selected body-pose alignment |
| Body linear velocity | 1.0 | 1.0 m/s | Mean squared Euclidean world-frame linear-velocity error across tracked bodies |
| Body angular velocity | 1.0 | 3.14 rad/s | Mean squared Euclidean world-frame angular-velocity error across tracked bodies |
| Global anchor position | 0.5 | 0.3 m | Squared Euclidean position error against the original global reference |
| Global anchor orientation | 0.5 | 0.4 rad | Squared rotation-angle error against the original global reference |
| Action smoothness | -0.1 | Not applicable | Squared Euclidean norm of current minus previous normalized action |
| Joint limits | -2.0 | Not applicable | Sum over joints of max(0, q - upper bound) + max(0, lower bound - q) |

For each tracking term, apply the exponential after reducing the squared
error: reward = weight times exp(-error / scale squared). Do not average
per-body exponentials instead. Orientation error is the magnitude of the
relative rotation's logarithm, not a difference between quaternion components.
The two regularizers are weighted penalties, not exponential rewards.

Decision (owner, 2026-11-19): CQ uses the pelvis for reward body-pose
alignment and the two global anchor terms. Encoder alignment stays torso-based.
Real collection receives 0.02 times the base tracking reward. Imagination
receives 0.02 times the sum of that base reward and the contact bonus below.
The return sampler and actor-LR trigger use the unscaled torso diagnostic
reward, without the contact bonus, so their units remain unchanged.

The imagination-only contact bonus has weight 0.25. Each reference foot's
contact flag is calibrated separately on each complete clip: ankle height
below its fifth percentile plus 0.015 m and planar speed below 0.5 m/s. Predicted
contact is sigmoid((0.045 - ankle height) / 0.005). The bonus is the mean over
feet of `0.25 * (1 - (predicted_contact - reference_contact)^2 +
reference_contact * exp(-planar_speed^2 / 0.3^2))`. This is a BlinkMimic-derived
training term, not the contact/flight success scorer. Keep that scorer's
torso alignment and prototype constants unchanged.
Track the following 15 link origins, adapting BeyondMimic's 14 semantic bodies
to Dollhouse and adding its head. Use link-origin velocities, not COM
velocities, consistently in references, simulator and differentiable kinematics:

- `pelvis`, `torso_link`, `head_tilt_link`.
- Left and right `hip_roll_link`, `knee_link`, `ankle_roll_link`.
- Left and right `shoulder_roll_link`, `elbow_link`, `wrist_hand_link`.

Use a soft-limit interval centered on each physical joint range with 0.9
times its width, following MJLab's G1 default, and apply the selected -2
penalty outside that interval. Physical hard limits remain unchanged. The
0.9 factor is an explicit implementation choice, not stated in SuperMimic.

Remove contact/self-collision reward penalties. Apart from the accepted CQ
imagination contact bonus, do not add energy, torque or alive terms. Physical
contact and joint constraints remain enabled.

Decision (2026-11-05): an Extreme-RGMT foot-slip penalty (weight -0.1) was
added after the full union run drifted in the standing evaluation, then
removed once the drift was traced to underdamped foot contact (see
Restitution below). Do not add a foot-slip term.
SuperMimic explains the collision-penalty removal as eliminating a stochastic
action-noise exploit that has no payoff in deterministic imagined rollouts; it
does not explain the reduction of joint-limit weight from -10 to -2.

Use the weighted Table A.2 sum per policy step, without an additional control
dt multiplier. SuperMimic does not state that overall scaling; this is our
explicit choice at the selected 50 Hz rate. Use the executed normalized action
for smoothness, with a zero previous action at reset. Keep reward units
consistent between simulator, replay targets, imagination, critic and motion
sampling. The maximum unpenalized tracking reward is 5 per step; do not use a
different reward scale when normalizing sampler returns.

## Terminations and training timeout

Use SuperMimic's hard failure conditions during real simulator collection,
with BeyondMimic's 10-second training time limit. The failure-check body is the
pelvis, distinct from the torso used for motion alignment. Map it explicitly
to the Dollhouse asset rather than inheriting MJLab's torso termination anchor.

| Condition | Selected contract | Source |
| --- | --- | --- |
| Height failure | Absolute difference between actual and original reference pelvis world Z exceeds 0.25 m | SM Appendix A, Decision |
| Tilt failure | Absolute difference between the Z components of unit world gravity expressed in reference and actual pelvis frames exceeds 0.8 | SM Appendix A, Decision |
| Combined failure | Terminate if either height or tilt failure is true | SM Appendix A |
| End-effector deviation | No termination check | SM Appendix A, Decision |
| Horizontal drift or yaw error | No additional hard termination check | SM Appendix A, Decision |
| Training timeout | Truncate an episode after 10 seconds of elapsed episode time, measured from its reset rather than from reference-clip time | BM-code, Decision |

Compute failure checks from clean simulator state and the matching reference,
not noisy actor observations. The tilt threshold is dimensionless, not 0.8
radians; for an upright reference it corresponds to about 78 degrees. It
compares against reference tilt rather than requiring an upright robot.

Keep physical failure and time-limit truncation distinct in replay and reset
bookkeeping. A healthy 10-second timeout must not be labeled as a physical
failure. Break replay windows at every reset; no model-fitting sequence may
cross into a new episode.

Decision (owner, 2026-11-17): use BlinkMimic's analytic soft failure probability
before the experiments, replacing the learned failure head and its BCE loss.
For absolute pelvis height error dz and gravity-Z error dg, survival is
`(1 - sigmoid((dz - 0.25) / 0.02)) * (1 - sigmoid((dg - 0.8) / 0.04))`.
Failure probability is one minus survival. Keep cumulative differentiable
survival weights in imagined actor/critic rollouts; real collection keeps the
hard conditions above. Timeouts and clip completion remain separate boundaries.

Decision (owner, 2026-11-17): the success of motions produced by a Stage 1
tracker is measured with the contact-aware quality metric
(`rl/contact_quality.py`, [report](contact-quality-evaluation.md)): torso-aligned
body and pelvis-height tracking times agreement of key-body floor contacts and
visible ballistic flights, passing at quality ≥ 0.5. The SuperMimic check above
remains the training termination and is no longer a success measure by itself.
Stage 1.5 stratification still uses the SuperMimic success rule; switching it
is a separate decision.

## Initialization and episode boundaries

Reset to the selected motion/start time with the reference joint pose, base
pose and matching velocities. Then apply independent uniform BeyondMimic-style
reset perturbations using the following ranges; these are not mid-episode
pushes. Do not add an RGMT fall-recovery reset or assistance curriculum.

| Reset perturbation | Range |
| --- | --- |
| Base position X/Y | [-0.05, 0.05] m each |
| Base position Z | [-0.01, 0.01] m |
| Base roll/pitch | [-0.1, 0.1] rad each |
| Base yaw | [-0.2, 0.2] rad |
| Joint position | [-0.1, 0.1] rad per joint, limited to physical joint bounds |
| Base linear velocity X/Y | [-0.5, 0.5] m/s each |
| Base linear velocity Z | [-0.2, 0.2] m/s |
| Base angular velocity roll/pitch | [-0.52, 0.52] rad/s each |
| Base angular velocity yaw | [-0.78, 0.78] rad/s |

Treat the 10-second cap as artificial truncation. Bootstrap from the final
pre-reset state and its continuing reference, never from the next episode's
reset observation. Stop real and imagined trajectories at actual motion-clip
completion, treat that boundary as finite-task terminal with zero value tail,
and keep it distinct from physical-failure labels. If failure and timeout
coincide, physical failure takes precedence. Do not wrap or replace the robot
state at a motion boundary without ending the replay sequence.

For encoder lookups past clip end, hold the final pose and use zero reference
velocities in padded frames. This stationary extension is only for fixed-size
encoder lookups; it does not extend the actual task beyond clip completion.
Mask return targets at that completion boundary. Seeded imagined trajectories
can continue across an artificial timeout only while the same clip remains
available; they must not imagine a reset discontinuity.

## World model and privileged critic

Use pelvis position, orientation, linear/angular velocity and all 27 joint
positions/velocities as physical state. This is 67 stored scalars with a
quaternion orientation. Use an explicit WXYZ quaternion storage convention
and joint-name order, independent of the previous XYZW implementation.
Normalize rotations and integrate orientation with an exponential-map rotation,
not componentwise quaternion additions.

Decision (owner, 2026-11-17): match official SuperMimic's generalized-coordinate
prediction before experiments. Predict only 33 velocity deltas: pelvis linear
and angular velocity changes in the current pelvis frame, followed by 27 joint
velocity changes. Integrate root position, quaternion and joint position
analytically with the current velocity plus 0.625 of the delta at dt=0.02 s.
The coefficient is (decimation+1)/(2*decimation) for our four physics substeps.
Transport angular velocity into the next pelvis frame when storing it. Do not
learn pose corrections. This replaces the previous 66-output predictor.

| Component | Selected contract |
| --- | --- |
| Dynamics | Deterministic 33-output local-frame velocity-delta predictor with analytic pose integration, conditioned on executed action and realized physical context |
| Kinematics | Differentiable forward kinematics from generalized state; derive tracked link poses and link-origin velocities rather than predicting each link independently |
| Observation head | Analytic clean observations from state, previous action and calibration context; add sensor noise outside the model |
| Reward head | Analytic selected reward from state/reference/action, using the same reductions and scale as the simulator |
| Termination | Analytic BlinkMimic soft failure probability from predicted pelvis height/tilt errors; no failure network or BCE loss |
| Critic | Privileged state, realized context, previous action, future reference window, explicit original-global anchor tracking errors, and clip-boundary information |

Keep absolute pelvis pose available for global rewards, but encode dynamics
features/increments in a local frame to avoid making flat-ground physics
depend on arbitrary global XY or yaw. Apply deterministic coordinate and
normalization transforms consistently in real and imagined paths. Carry
actor observation history and calibration context through imagination; do not
replace them with privileged observations. If the chosen MJLab actuator has
internal dynamical state, include that state in replay/model inputs rather
than assuming generalized coordinates alone are Markov.

Fit dynamics on the selected 8-step autoregressive windows, supervising all
66 pose/velocity error channels after analytic integration. Fit separate fixed
standard deviations for the 33 velocity-delta outputs and the 66 full-state
errors from the initial replay fill, with the existing 1e-4 floor. This retains
our existing state-loss units rather than importing SuperMimic's Bryson scales.
Analytic observation/reward/termination heads have no learned head losses.
Older world-model and optimizer checkpoints are incompatible; start these
experiments from scratch. Tracker inference dimensions remain unchanged.
Retain SM's frozen-model-weight BPTT, 32-step imagination and
imagined lambda-return critic fitting. Exact feature/target normalization and
relative state-loss scaling remain implementation details to specify and
validate, not silently inherited paper values.

## Optimizers and learning-rate schedule

| Hyperparameter | Selected value | Source |
| --- | --- | --- |
| World-model optimizer | Muon on hidden linear weights, Adam on all other parameters | CQ; BlinkMimic-derived |
| Actor optimizer | Muon on hidden linear weights of encoder and decoder, Adam on all other parameters | CQ; BlinkMimic-derived |
| Actor Adam betas | 0.9, 0.95 | SM Table A.5 |
| Critic optimizer | Adam | SM Table A.5 |
| Initial LR, one GPU | 4e-4 base; actor starts at 4 times base, 1.6e-3 | CQ acceptance |
| Actor multiplier decay | Linear 4 to 1 over 300 updates, triggered at diagnostic episode normalized return ≥ 0.75 or update 1400, whichever comes first | CQ acceptance |
| LR schedule | Cosine decay to 0.03 times initial LR over 250,000 iterations, then constant | SM Table A.5 |
| Base LR floor, one GPU | 1.2e-5 | Derived from CQ |
| World-model gradient clipping | Global norm 1.0 | SM Table A.5 |
| Actor gradient clipping | Global norm 1.0, then elementwise clipping to [-0.1, 0.1] | SM Table A.5 |
| Critic gradient clipping | Global norm 1.0 | SM Table A.5 |
| Discount | 0.99 | SM Table A.5 |
| Lambda-return parameter | 0.95 | SM Table A.5 |
| Critic target-network EMA | None | SM Section 3.3 |
| Policy EMA | Decay 0.995, every policy update; use for inference, exports and downstream teachers | CQ acceptance |

PPO ratio clipping, PPO epochs, policy-distribution entropy regularization,
adaptive-KL learning rates are not part of this selected actor update.
Collection action noise is not a learned PPO policy standard deviation.

Muon excludes each MLP's first and last linear weight, uses no weight decay
and PyTorch's `match_rms_adamw` LR scaling. Its momentum is 0.95 with Nesterov
and five Newton-Schulz steps. Adam uses epsilon 1e-8, no weight decay, actor
betas 0.9/0.95 and world/critic betas 0.9/0.999. These are CQ implementation
choices, not claims about SuperMimic's paper. The accepted recipe was measured
on one GPU; multi-GPU LR/batch scaling remains unvalidated. The older
paper-only recipe used Adam and a 2e-4 base LR and is superseded for Stage 1.

## Replay, batch sizes and training loop

| Hyperparameter | Selected value | Source |
| --- | --- | --- |
| Real simulator environments | 4096 per GPU by default | SM Table A.5, Decision |
| Replay capacity | 1000 steps per environment, FIFO replacement | SM Sections 3.1 and D.2 |
| Initial replay fill | 64 vector steps | Decision; not specified in SM |
| Model-only warm-up | None; 0 iterations | Decision; SM does not document a separate warm-up phase |
| Model training window | 8 control steps | SM Table A.5 |
| Model batches per update | 10 batches | SM Table A.5 |
| Model batch size | 2048 replay windows | SM Table A.5 |
| Policy updates per world-model update | 1 | SM Table A.5 |
| Actor batch size | 4096 imagined rollouts per update | SM Table A.5 |
| Imagination horizon | 32 control steps | SM Table A.5 |
| Critic fitting | 5 epochs, each over 4 shuffled minibatches | SM Table A.5 |
| Collection action noise | Independent zero-mean Gaussian, standard deviation 0.1 per action dimension | SM Table A.5 |
| Update-to-data ratio | 0.4 | SM Table A.5 |
| Training length | 320,000 iterations | SM Table A.5 |
| Multi-GPU training | Data parallel, gradients averaged across GPUs | SM Table A.5 |

A vector step advances every active simulator environment once. At the default
4096 environments per GPU, the initial fill therefore collects 262,144
transitions per GPU. The 64-step initial fill is not the 1000-step replay
capacity, an imagination horizon, or a policy history length. After this
collection-only fill, begin the normal collect/model-fit/actor/critic loop
immediately. There is no intervening model-only training phase.

The paper explicitly gives environments per GPU, but does not fully resolve
whether every model/actor batch is global or per GPU. Do not treat 4096 real
environments and 4096 imagined rollouts as the same setting. Multi-GPU effective
batch scope and the operational definition of UTD 0.4 must be settled before
implementation. In particular, alternating two and three collection steps is
an existing-code interpretation, not a confirmed paper-exact requirement.

### Stage 1 throughput decisions (2026-11-07)

Carlos asked to bring the Stage 1 trainer to the speed of the SuperMimic
derivatives BlinkMimic, InstantTrack and XMimic. These are our engineering
adaptations, not SuperMimic settings:

- Training updates replay from CUDA graphs. The calculation does not change.
- The decoder and dynamics MLPs train under bf16 autocast. The encoder, latent,
  critic, analytic termination, kinematics, rewards and all inference stay FP32.
- Policy-checkpoint export and its checks run in background processes.
- Evaluation runs every 500 iterations and the resumable save every 1000.

Decision (owner, 2026-11-19): hard-cut Stage 1 over to the winning CQ recipe.
The tables above include its accepted LR, optimizer, EMA and reward changes.
Keep the 3 x 2048 world model, ten model batches and 4096 imagined rollouts.
Do not retain the experiment registry, alternative combined recipes, reduced
world widths, optimizer selector or actuator-randomization ablation switch.
Mirror augmentation and stale-policy stream overlap are not adopted.

CQ's three final EMA policies averaged 97.95% contact-aware quality passes
across 456 fixed starts on 152 in-corpus clips per seed. The 216 crawl starts
all passed. Only five unique visible-flight windows existed, four clips per
seed; CQ passed nine of their 15 seed-window cases. This supports the owner's
choice, not a held-out generalization or significance claim. Four reconstructed
reference clips have hashes differing from training; their numerical
differences remain unmeasured. See the
[complete contact/flight evaluation](https://ampcode.com/artifacts/stage-1-contact-flight-evaluation-d878df13-5041-4abc-8a72-6b24c272417c).

## Motion and reset-start sampling

Use SuperMimic's return-based reset sampler as CQ's base. This selects reference
motions and start points for real simulator episodes; it does not specify replay-window
sampling for model fitting or replay-state sampling for imagination.

| Setting | Selected contract | Source |
| --- | --- | --- |
| Sampling unit | 1-second bins along the motion timelines | SM Appendix D.1, Decision |
| Difficulty statistic | Running estimate of discounted return from each bin, updated from the training policy's own rollouts | SM Appendix D.1 |
| Return normalization | Divide by the largest attainable discounted return | SM Appendix D.1 |
| Current-difficulty distribution | Softmax across bins of negative normalized return multiplied by 25 | SM Appendix D.1 |
| Uniform component | 50% probability, uniform over bins | SM Appendix D.1 |
| Current-difficulty component | 40% probability, drawn from the current-difficulty distribution | SM Appendix D.1 |
| Historical-difficulty component | 10% probability, proportional to each bin's past difficulty-softmax weight | SM Appendix D.1 |

Low return raises sampling priority even without a binary fall. The uniform
component is uniform over bins, not over motion clips. Longer clips have more
bins and therefore receive more of that component's probability mass.

CQ then mixes 30% recent-failure focus into that base, followed by 15%
EMA-probe focus into the result. With nonempty focus this yields 59.5% base,
25.5% recent and 15% probe. Empty focus falls back to its input distribution.
Recent failure rates fade by 0.999 per nonempty ending batch, update observed
bins with 0.9 old + 0.1 mean(failed), and shift sampling one bin earlier
without crossing clips. Record successful endings too; average duplicate bins.
Probe counts fade by 0.7 per completed sweep and spread failure weight over
the failure bin and ten preceding bins of that clip.

Start probe sweeps at update 1000 and every 125 updates thereafter. Use one
tile per 300 reference frames, a random lead of 200 through 450 frames, a
frozen EMA snapshot, clean nominal physics and a separate environment. Advance
20 side steps per training update and apply statistics only after the sweep
finishes. Complete pending sweeps before resumable saves. Preserve training
episodes and RNG. Keep focus RNG and counts in resumable state.

Owner decision, 2026-11-19: the full run on the 15h basic, advanced, floor
and getups union (24,467 clips, 55.8 h) disables the probe
(`probe_share=0`). One tile per 300 frames gives 45,150 probe worlds, 11
times the training environment. That exhausted a 32 GB RTX 5090 at the
first sweep and would slow training about two to three times. The 10-hour
campaign corpus needed about 10k worlds. Recent-failure focus is kept, so
the mix is 70% base and 30% recent. In the 5,000-update confirmation arms,
probe-only focus scored 74.6% contact-quality pass against 74.6% for the
baseline.

## Physical domain randomization

Use the selected combination below, rather than inheriting any source's entire
randomization configuration. Sensor noise and collection action noise remain
the separate choices specified earlier. These ranges change physical contact
or robot dynamics; they are not reset-pose perturbations or reference-command
corruption.

| Parameter | Selected distribution or range | Source |
| --- | --- | --- |
| Friction coefficient | Uniform [0.3, 1.2] | SM Table A.3, Decision |
| Joint calibration / motor-zero offset | Uniform [-0.01, 0.01] rad | SM Table A.3, Decision |
| Torso/base COM offset, x | Uniform [-0.025, 0.025] m | SM Table A.3, Decision |
| Torso/base COM offset, y | Uniform [-0.05, 0.05] m | SM Table A.3, Decision |
| Torso/base COM offset, z | Uniform [-0.05, 0.05] m | SM Table A.3, Decision |
| Restitution | Not targeted; MuJoCo's default critically damped foot contact (solref time constant 0.02 s, damping ratio 1) | Decision 2026-11-05, replacing the earlier fixed target 0.5 |
| Added base mass | Additive offset in [-3, 6] kg; not a total mass or a multiplier | ER Table II, Decision |
| Motor-strength scale | [0.8, 1.2] | ER Table II, Decision |
| PD-gain scale | [0.8, 1.2] | ER Table II, Decision |
| Joint-armature scale | [1.0, 1.05] | ER Table II, Decision |
| Mid-episode velocity pushes | Disabled throughout Stage 1 training | SM Appendix A, Decision |

Joint calibration and motor-zero offset name the same selected randomizer,
not two independently sampled offsets. Draw one persistent bias per joint;
positive bias means sensed position is physical position plus bias. Use it
once in position sensing and in the PD position error, not again as a separate
target offset. Rewards, physical-failure checks and physical-state replay use
true simulator coordinates. Do not bias velocity with a constant position
offset. Do not import Extreme-RGMT's broader
friction range, pushes or command perturbations along with its four selected
additional dynamics ranges.

Decision (owner, 2026-11-17): match BlinkMimic's randomization lifetimes before
the Stage 1 experiments. Draw friction and torso COM independently and
uniformly once per world at environment construction and retain them across
episode resets. Draw calibration bias, added torso mass, motor strength,
PD gain and armature independently and uniformly at each episode reset,
keeping them fixed throughout that episode. Friction and torso mass/COM use
per-env draws; calibration, motor strength, PD gain and armature use
per-actuator draws. Use one common scale for an actuator's Kp and Kd. A new
simulator on native resume gets new startup draws, consistent with restarting
live episodes rather than restoring them. This supersedes the previous
all-per-episode lifetime; ranges and context layout are unchanged.

Keep motor strength, PD gain and armature randomization in the default.
The rejected switch disabling them is not part of CQ.

Keep nominal action scales fixed. Apply the randomized PD gain to the PD
calculation, clip its torque to nominal effort limits, then multiply by the
motor-strength scale. Available effort therefore scales by the same strength
factor. Strength, gain and action scale must not cancel one another.

Apply added mass and COM offsets to `torso_link`, with COM offsets in its
local body axes. Scale its nominal central inertia by new mass divided by
nominal mass, retaining the nominal inertia orientation. Validate positive
mass and physically valid inertia throughout the selected ranges. These
rules are our porting choices, not a complete published ER inertia recipe.

Extend SuperMimic's simulator context to describe all selected realized
physical parameters, including the added dynamics and contact parameters.
The world model and privileged critic receive this context; the decoder does
not. Replay must retain the context associated with each physical transition,
and imagination must use the matching context. Do not introduce hidden
parameter changes within a modeled trajectory. Adding these randomizers is
an adaptation beyond SuperMimic's published three-parameter-group recipe.

BeyondMimic's original restitution is a PhysX material coefficient with no
MuJoCo equivalent. The earlier decision mapped a fixed target of 0.5 onto the
foot contacts' `solref` damping ratio (0.2764, calibrated by a single-foot
drop). MuJoCo soft contacts only rebound when underdamped, and this one made
standing feet chatter: with a checkpoint-12000 policy holding five quiet poses
for 10 s, the foot normal force varied 318 ± 144 N, about 10% of contact
samples sat on the friction cone and the pelvis slid 0.60–0.72 m. The same
policy with damping ratio 1 varied 318 ± 30 N and drifted 0.004–0.039 m;
more solver iterations, an elliptic cone or a no-slip pass did not help.
Decision (2026-11-05): drop the restitution target and use MuJoCo's default
critically damped foot contact (0.02 s, 1.0); its 1 m/s drop restitution is
about 0.12.

### Shoe randomization (experiment, 2026-11-11)

Our adaptation, not part of SuperMimic or Robo-GPC; the zero-shot evaluation
and the fine-tune results are in `docs/shoe-zero-shot-evaluation.md`. It is
off by default (`shoe_probability` 0, `shoe_context` false) and the defaults
leave training unchanged.

- With probability `shoe_probability` per reset both feet wear one parametric
  shoe pair (`asset_zoo/robots/dollhouse_g1/shoes.py`): sole, drop, toe and
  heel extension, width and added mass drawn uniformly from `shoes.RANGES`,
  which are placeholders until real sneakers are measured. The seven foot
  capsules per foot keep their count and move per world (`geom_pos`,
  `geom_quat`, `geom_size`, bounds); the foot inertials add a uniform-box shoe.
  Friction keeps the selected friction draw above and the contact time
  constant stays 0.02 s; softer contact is evaluated, not trained.
- `shoe_context` appends the six realized shoe parameters to the world-model
  and critic context (bare is all zeros), normalized over [0, range maximum].
  The decoder does not receive it, as for the other context.
- Rewards, the SuperMimic failure check, analytic soft termination and reset
  starts use the reference with its root raised by the shoe's flat-standing
  ankle raise, in real collection and imagination alike. The encoder keeps
  the unchanged reference, as on hardware.
- Fine-tune start (`init_from`): a resumable state without replay. Tracker,
  world model, critic, normalizers, Adam moments, sampler and iteration
  counter are loaded; new context inputs get zero weights, zero Adam moments
  and identity normalization, so the loaded networks compute exactly what the
  source computed. Replay refills from the 64-step collection-only start (a
  deviation from resuming with replay, forced by the 6 GB replay); the RNG
  restarts from `seed`. The learning-rate schedule continues from the loaded
  iteration.
- Checkpoints in Git (owner, 2026-11-13): the 183,061 baseline tracker and the
  shoe-adapted 203,061 tracker are committed with Git LFS under
  `models/stage1/`; other run outputs stay out of Git.

### Push-recovery episodes (owner, 2026-12-04)

Our adaptation, not part of SuperMimic or Robo-GPC, and on by default. It is
the "slide-only" recipe selected after the push-recovery ablations in the
private `DollhouseRobotics/push-mimic` repository (`docs/results-2026-11-23.md`,
`docs/push-mimic-spec.md`): pushes plus a foot-slide cost reached the same
touchdowns (about 2.5 at 250 N, against 5.5 without pushes), foot slide and
clean tracking as recipes with touchdown, capture-point, tilt and settle terms,
and reproduced at a second seed. Code: `tasks/tracking/mdp/push.py`,
evaluation `tasks/tracking/rl/push_eval.py` (`ms-evaluate-push`).
`push_share=0` turns it off and keeps the CQ network widths and replay.

- Share and start state: a share of training resets, rising from
  `push_share_start` 5% to `push_share` 20% over `push_share_ramp` 3,000
  updates, start from a standing frame of the training motions (both
  calibrated reference feet planted for ten frames, pelvis planar speed below
  0.3 m/s). The reference holds that frame with zero velocity. Push episodes
  are excluded from the return sampler and focus statistics.
- Push: horizontal force on `torso_link` at its centre of mass, direction
  uniform in 360°, onset 0.3–1.0 s, duration 0.1–0.3 s, magnitude uniform from
  50 N to a curriculum maximum that starts at 100 N and rises by 25 N up to
  250 N whenever at least 80% of the last 200 or more push episodes within
  25 N of the maximum end without a failure. The actor never sees the push.
  The episode ends 1 s after the re-anchoring window.
- Re-anchoring: from the push start until 1.5 s after it ends, the held
  reference follows the robot's root position and heading, then stays there,
  so tracking resumes where the robot recovered instead of pulling it back.
  Rewards, the CQ contact bonus and the SuperMimic termination are otherwise
  unchanged, in push and tracking episodes alike.
- Foot slide: −w · Σ_feet gate · |v_xy|² per step, gate 1 when the lowest of the
  heel, centre and toe sole probes is within 1 cm of the floor, fading to 0 at
  3 cm. w = 1.2 in push episodes and 0.5 in tracking episodes, before
  `reward_scale` (tracking is at most 5 per step); calibrated by replaying a
  policy trained without the term.
- Event state: each environment carries a 12-scalar push state (schedule,
  reference anchor, stance, window touchdowns). Replay stores it, so
  imagination advances the same pure function (`push.advance`) on imagined
  states. The world model receives the acting force in the pelvis frame
  (3 inputs, per 100 N); the critic gets 6 privileged push features (push
  episode, force acting, window, phase, force in the heading frame). Both are
  zero for tracking episodes. A Stage 1.5 run from a push-trained checkpoint
  keeps these inputs at zero.
- Configurations stored before push episodes have no `push_share`; loading
  them defaults it to 0, as they were trained.

## Training-state preservation

Evaluation, recording and other side rollouts must preserve in-progress
training episodes. Snapshot physics and motion IDs/times, restore them in a
`finally` block, disable training-sampler side effects during the side rollout,
and leave episode counters and sampler slots unchanged. Break replay sequences
across the gap; do not reset training environments or zero episode counters.
Carry this invariant into the new trainer and demonstrate it with runtime
validation, not committed unit-test code. Seed nonzero episode progress,
motion clocks and counters, invoke the side rollout, and record before/after
state showing preservation. Follow the evidence policy in `AGENTS.md`.

## Training data and quick-run validation

Use the private Dollhouse Robotics 50-hour basic motion corpus,
[`dollhouserobotics/bones-seed-50hrs-dollhouse-g1`](https://huggingface.co/datasets/dollhouserobotics/bones-seed-50hrs-dollhouse-g1),
for Stage 1 validation training. Resolve and pin its revision before download;
verify the manifest, checksums, retarget joint mapping, rate and usable duration.
Do not substitute a smaller corpus or add advanced/floor/get-up datasets without
recording an explicit change of scope.

Recorded change of scope, 2026-11-05: the first full Stage 1 training run uses
the union of five private datasets, as Carlos requested, instead of the
50-hour corpus. `ms-prepare-motions --datasets` pins them:
- `dollhouse-g1-bones-15hrs-basic` at `fe408321`
- `dollhouse-g1-bones-advanced` at `831bfecf`
- `dollhouse-g1-bones-floor` at `7f05f58f`
- `dollhouse-g1-getups` at `0079f8ca`
- `dollhouse-g1-crawl` at `f13d344d`

Decision (owner, 2026-11-07): remove erratic motion and retargeting snaps
from the corpus for every stage from here on. The
[motion-quality audit](motion-quality-audit.md) identified 380 clips, all of
which are removed: involuntary convulsing, acted shaking and one-frame joint
snaps of at least 1.5 rad. Its 1.0-1.5 rad review tier is kept. The new
revisions pinned by `ms-prepare-motions` are:
- basic at `940f7173`, with 29 clips removed
- advanced at `230a5580`, with 313 clips removed
- floor at `164c84a2`, with 38 clips removed

Getups and crawl are unchanged. Runs before this decision used the
revisions listed above.

The 15-hour basic set is a byte-identical subset of the 50-hour corpus. The
advanced set excludes the 50-hour and floor clips, and floor excludes the four
clips it shared with the basic set. Clip names must be unique across the
union. All five store the same packed 30 Hz, 27-joint, tree-order layout as
the 50-hour corpus.

Decision (owner, 2026-11-17): the completed Stage 1 comparison used one
fixed 10-hour sample from the basic, advanced, floor, getups and crawl datasets
above, at the current quality-cleaned pinned revisions. Use the same selected
clips for every arm and seed. Record the exact clip/duration manifest before
launch. This changes the campaign corpus, not the default preparation CLI.
Reference-relative orientation and reference-action skip are excluded so all
decoder reference information still passes through the encoder latent.

CQ was selected from completed comparisons at seeds 1, 2 and 3 and 20,000
combined-recipe updates per seed. The campaign scripts and alternative recipe
definitions are not included in the accepted implementation. The 10-hour
selection remains reproducible with `ms-prepare-motions --subset-10h`; its
conversion caches the per-clip reference contact flags used by CQ. Other
prepared datasets calibrate missing contacts once at trainer construction.

Decision (owner, 2026-11-06): from here on, every stage trains on all of the
data, with no held-out split. Evaluation clips and starting states come from
the training corpus. Runs before this decision (Stage 1, Stage 1.5
`stage15-contact-8000-con1` and the Stage 2 width-512 and width-1024 runs) used
a 5% source-group validation split. Since 2026-11-07, `prepare_motions.py`
sets `VAL_PERCENT = 0`, so newly prepared corpora mark every clip `train`.
Evaluation clips and Miniverse switcher references then come from the
training clips.

The code applies that decision from 2026-11-07: `VAL_PERCENT` is 0. Without
validation clips, evaluation, switcher references and standing poses come from
the training clips, and the world-model error is measured on all evaluation
rollouts, which never enter replay.

Recorded change of scope, 2026-11-07: the next Stage 1 run trains on the union
of four datasets, as Carlos requested: `bones-15h-basic`, `bones-floor`,
`g1-getups` and `g1-crawl`, at the revisions pinned then (15h basic `fe408321…`,
floor `7f05f58f…`, before the later corpus cleanup). The advanced set is
not included. Training uses all 11,324 clips (31.6 h) with no held-out split.

Record source IDs, retargeting, filtering and retained clips in a versioned
manifest. The dataset revision and filtering thresholds remain to be recorded.

Before a full run, check model prediction error on real transitions from
fresh rollouts, including multi-step windows, then check that policy updates
improve tracking in the real simulator rather than only in imagination. Measure latent usage,
saturation and gradients through the encoder/decoder, alongside actuator
saturation and failure rates. Verify coordinate transforms and real/imagined
reward parity on matched states. Exercise timeout, clip-end and physical-failure
boundaries separately. The evaluation-state preservation regression above is
mandatory runtime validation; do not implement it as a committed unit test.
Numeric acceptance gates and the quick-run budget remain open.

## Miniverse metrics and checkpoint telemetry

**Owner exception, 2026-11-18:** Disable all Miniverse integration for the
remaining Stage 1 ablation campaign, including run creation, metric uploads,
source bundles and checkpoint publication. Use `--no-miniverse`, persist that
mode in `offline.json`, and retain local metrics, provenance, preservation
records and native policy/resume checkpoints. Preserve existing remote-run
bindings and undelivered spools without retrying them. Miniverse availability
or metric acknowledgements must not gate this campaign's completion or the
combined recipes. Training configurations, seeds and evaluation stay frozen.

These requirements apply to every stage and every training run, including
smoke, quick-validation and comparison runs. Implement them with the
`miniverse` package (`miniverse.init`, `run.log`, `run.checkpoint`,
`run.finish`). Each run's directory is its Miniverse run directory, based on
the run's source bundle; resume continues the same run from the same
directory and base. Serve runs with `miniverse serve` while training so the
user can watch them, and push a run to a private Dollhouse Robotics run on
miniverse.bot (`miniverse push`) only on request.

Log scalar metrics with explicit training steps and units throughout training.
Metrics stream to the run's Rerun metric files as they are logged, so
monitoring can distinguish a live run from stalled telemetry. Keep local logs
too. Record the resolved configuration, seeds, hardware, code/dependency
revisions, dataset manifest and robot asset identity in the run directory.

| Stage | Required metric coverage | Checkpoint Miniverse |
| --- | --- | --- |
| Stage 1 | Real tracking errors/returns, failure and episode-length statistics, one-step/multi-step model error on fresh real rollouts, actor/critic/model losses, latent usage/saturation (`latent/*`), actuator saturation, joint-target jitter and standing-in-place drift, and throughput | Exact tracker encoder/latent/decoder inference path, selected robot and a working switcher over several named example references |

For every saved policy checkpoint, publish a corresponding Miniverse training
checkpoint at the same step, replacing the run's declared inference models
with that checkpoint's ONNX exports. Pin the robot/controller, sensor history,
latent width, actuation and small representative reference bank in the source
bundle. Export all models needed to run the policy, including frozen companion
models when applicable. Do not upload the full private training corpus or
unneeded world-model/optimizer data into an inference demonstration.

Native resumable checkpoints remain required. Keep optimizer, replay, sampler,
RNG, normalization and other training state in native storage; Miniverse
inference models are not a replacement. Associate native checkpoint/export
identities, step and the published `checkpoints/step-<N>/` directory in the
publication ledger. Make failed publications visible, retain them for retry on
resume and do not declare a checkpoint published until its `checkpoint.json`
is written.

Joint-target jitter is measured on physical position targets in rad/s, not on
normalized actions. Report the total target rate and the rate after a 5 Hz
second-order Butterworth high-pass, which isolates rapid command oscillation
from intended motion. Also report the fast-power fraction and the worst joint.
Measure them in the deterministic evaluation rollouts with sensor noise and
without exploration noise, excluding 0.5 s after each reset. At every policy
checkpoint, also hold five quiet upright validation poses for 10 s in native
MuJoCo, clean and with sensor noise. Report falls, pelvis and foot drift,
joint error and the same target rates. These are diagnostics, not rewards or
acceptance thresholds. The Miniverse controller reports the same total and
fast target rates live.

Validate native/export inference parity, then exercise the exact published
checkpoint in the served training view, including its task controls and
representative rollouts. Videos and static previews may supplement this but do
not replace the interactive checkpoint. Do not demonstrate different, stale or
placeholder weights. Any recording attached as evidence must match the
checkpoint.
Preserve in-progress training episodes during all export/evaluation/recording
side rollouts under the invariant above. Keep bundles and checkpoints private
unless public sharing is separately authorized, and never commit credentials.

## Stage 1 remaining implementation details

- Dataset revision/filter manifest and the unpublished sampler-estimator,
  historical-weight, within-bin and distributed-statistic details listed above.
- World-model feature normalization, state-loss scaling, simulator-context
  encoding and actuator-state requirements.
- Unpublished optimizer/network details, effective multi-GPU batch scope and
  the operational UTD accounting noted above.
- Any additional broad action clipping, actuator/deployment parity and hardware
  validation of the provisional neck parameters.
- Checkpoint/resume/export contracts, numeric validation gates and quick-run
  budget.

Do not resolve these gaps by copying the existing tracker wholesale. Record
implementation choices separately from paper values.

The Stage 1 implementation's resolution of these details (dataset revision
and manifest, sampler estimator, normalization, losses, UTD accounting,
foot contact parameters, action clipping, checkpoint/export contracts, validation
gates and budget) is recorded as engineering choices, not paper values, in
[stage1-implementation.md](stage1-implementation.md).

## Stage 1a/1b World Adapter for shoe and dynamics transfer (2026-12-02)

Decision (owner, 2026-12-02): explore replacing single-stage domain
randomization with a two-stage SuperMimic × Any2Track × SHOES architecture on
the 25-DoF policy interface (`fixed_joints = head_pan_joint, head_tilt_joint`)
using the four-dataset union (`bones-15h-basic`, `bones-advanced`,
`bones-floor`, `g1-getups`; `probe_share = 0`). The immediate deployment target
is a Stage 1 tracker that stands stably in real sneakers with zero
state-estimation observations. (In `gpc-mjlab` it also had to stay drop-in
compatible with Stage 2 prior training; that requirement does not apply here.)

| Component | Selected contract | Provenance |
| --- | --- | --- |
| Stage 1a base | Train `Tracker` (encoder, continuous 32-D latent, decoder) in clean nominal physics (`nominal_physics = true`, bare feet, sensor noise and reset perturbations on) | Any2Track Stage 1 adapted to SuperMimic CQ |
| Frozen base boundary | Freeze the complete Stage 1a `Tracker` (encoder, latent, decoder, normalizers) in Stage 1b; only the decoder is modulated | Decision (kept from gpc-mjlab, where it served Robo-GPC token compatibility) |
| History encoder `φ` | 1D temporal ConvMLP over `H` frames (default 80 = 1.60 s at 50 Hz) of pure proprioception (`q - q_def, q̇, ω, g, a_prev`; no state estimation) → `e_t ∈ ℝ^128` | Any2Track `ConvMLP` |
| Dynamics proxy `W_id` | Train-only autoregressive velocity-delta `WorldModel` (`[512, 512, 256, 256, 128]`) conditioned only on `e_t` over `N = 16` steps (`L_wm_id`), with reset-padded history | Any2Track proxy + SuperMimic `SI.compose` |
| BPTT world model `W_priv` | Privileged `3 × 2048` `WorldModel(ctx_n)` drives 32-step differentiable BPTT for the decoder adapter while updating rolling `H`-frame history and `e_t` online | Adaptation (ablated against unified `W_id`, BPTT-only and RMA) |
| Decoder adapter `ξ` | Zero-/identity-initialized modulation attached strictly to the frozen decoder; candidates ablated: `anyadapter` (Any2Track), `shoes_film` / `shoes_film_obs` (SHOES bounded FiLM + `e_t`-conditioned action linear adapter), `lora` (low-rank + multi-layer `e_t`), and `action_residual` | Any2Track + SHOES adaptation |
| Expanded Stage 1b domains | Parametric sneakers (`shoe_probability = 0.5–0.75`), foot contact compliance (`geom_solref ∈ [0.02, 0.08]` s), actuator `dof_frictionloss`/`dof_damping` `[0.5, 2.0]×`, per-episode action delay (`0–2` ticks), and mid-episode XY velocity pushes (`0.6 m/s`) | Adaptation (ablated progressively D0 → D3) |

Defaults in `Stage1Cfg` keep existing Stage 1 behavior unchanged (`adapter_type = ""`, `nominal_physics = false`, `shoe_solref = false`, `actuator_friction = false`, `action_delay_max = 0`, `push_vel_max = 0`). Checkpoints save through private Hugging Face storage (`gpc-mjlab` used `dollhouserobotics/dollhouse-g1-25dof-world-adapter`; `super-adapter` uses `dollhouserobotics/super-adapter`, lean `resume_noreplay.pt` per `saving-training-artifacts`) alongside local Miniverse runs.

### Rocker-sole shoe ranges (experiment, 2026-12-04)

`Stage1Cfg.shoe_ranges` overrides `shoes.RANGES` per key for training shoes. The default `{}`
keeps the ranges above. Negative `toe_m` shortens the flat sole ahead of the ankle, as a proxy
for rocker and toe-spring sneakers. Context normalization keeps the `shoes.RANGES` bounds, so
overridden values extrapolate in `shoe_context`.

This is our adaptation, not a SHOES paper or public-code setting. It comes from the g1-2 sneaker
stutter of 2026-12-04: the foot rolled over its front edge while the champion held 13–19 Nm of
ankle torque. Native sim with toe −20 mm and drop 10–16 mm reproduces that behaviour.

The deployment candidate `p5-ft-rocker45` fine-tunes the Stage 1b champion with
`shoe_ranges = {toe_m: [−0.045, 0.04], drop_m: [0, 0.020]}`. Results are in
`docs/world-adapter-shoe-ablations.md` (Phase 5). The range is not yet an accepted default: that
needs owner acceptance after the robot test.

### Shoe profile randomization (experiment, 2026-12-04)

Decision (owner, 2026-12-04): cover shoe shapes the flat parametric sole cannot represent
(rocker soles, toe spring, heel bevel, soft midsoles) using published shoe data instead of
measuring pairs, for the child US 4Y–5Y sneakers the robot wears. This is our adaptation, not a
SHOES paper or public-code setting. It is off by default (`shoe_profile = false`).

Geometry (`shoes.profile_segments`; the seven foot capsules per foot keep their count and are
re-posed per world, as MJWarp requires):

- A flat section along both lateral edges (±`width`) runs from the end of a central heel bevel
  to the rocker apex at `BARE_X_FRONT + toe_m`.
- From the apex to the tip at `BARE_X_FRONT + tip_m`, each edge follows a two-chord parabola
  that rises `0.5 · L · tan(rocker_rad)` at the tip, with `L = max(tip_m − toe_m, 5 mm)`. When
  `tip_m ≤ toe_m` the sole ends abruptly at the apex, which is the legacy edge shoe.
- The central capsule bevels the heel up by `heel_bevel_m` over 25 mm.
- `soft_m` widens the contact `solimp` transition, a soft midsole.
- Stack (`sole_m`), drop, heel extension, width and added mass act as in the flat shoe.

`shoe_context` appends the four profile parameters after the six flat ones (10 values,
normalized over `[min(0, lo), hi]` of `shoes.PROFILE_RANGES`). `init_from` from a six-value
shoe checkpoint inserts the four new inputs after the existing shoe columns with zero weights.

Ranges (`shoes.PROFILE_RANGES`). Published adult values are scaled to a 4Y–5Y foot
(222–232 mm long, a shoe about 240–250 mm) on the robot's 186 mm bare foot (0.054 m behind to
0.132 m ahead of the ankle):

| Parameter | Range | Basis |
| --- | --- | --- |
| `toe_m` (apex) | −75 to +20 mm | Rocker apex at 52–65% of shoe length from the heel, forefoot rockers further back (Chapman et al.; PolyU rocker angle × apex study) |
| `rocker_rad` | 0.05–0.35 | Toe spring 7–30° in rocker-shoe reviews, 10–40° in the commercial shoes modelled by Sichting et al. 2020 |
| `tip_m` | 25–60 mm | Shoe longer than the foot by 15–25 mm, tip beyond the robot's bare toe |
| `heel_bevel_m` | 0–8 mm | Heel bevel 7–15° over the rear 25 mm |
| `sole_m`, `drop_m` | 8–28 mm, 0–20 mm | Stack heights and drops in RunRepeat lab measurements (heel at 12% and forefoot at 75% of shoe length), scaled down for youth shoes |
| `soft_m` | 0–8 mm | Soft to firm midsoles (no direct published mapping to MuJoCo `solimp`) |
| `width_m`, `mass_kg`, `friction` | 5–25 mm, 0.12–0.35 kg, 0.6–1.2 | Youth sneaker widths and pair masses |

Sources: [Chapman et al., rocker apex and angle](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4101361/);
[rocker angle × apex location (PolyU)](https://research.polyu.edu.hk/en/publications/the-interaction-effects-of-rocker-angle-and-apex-location-in-rock/);
[Sichting et al. 2020, toe springs](https://pmc.ncbi.nlm.nih.gov/articles/PMC7499201);
[RunRepeat testing methodology](https://runrepeat.com/testing-methodology). The RunRepeat
dataset itself is not used, only its published ranges.

Named gauntlet shoes (`shoes.profile_gauntlet_shoes`): `flat_court`, `everyday_trainer`,
`hw_size4_fit` (the g1-2 size-4 sneaker of 2026-12-04, fitted to its standing logs in sim),
`soft_walker`, `cushioned_rocker` and `extreme_rocker_ood` (outside the training ranges). They
are in `ms-evaluate-stress` (with a 1-tick delay), `ms-evaluate-contact-quality --shoe` and
`ms-evaluate-push --shoe`.

The default `tip_m` range has no abrupt sole ends. `p6-ft-profile` lost rocker45's robustness on
the abrupt-edge hardware shoe (Phase 6 in `docs/world-adapter-shoe-ablations.md`). The Phase 6
runs after that finding use `shoe_ranges = {tip_m: [−0.045, 0.06]}` (`EDGE_TIPS`): about 25% of
shoes end at the apex and about 45% keep a rocker longer than 40 mm. `p6-ft-mix` (two seeds)
restores the edge-sole robustness. In the gauntlet it is on par with rocker45, not better.
`p6-push-adapter-profile` (pushes + profile shoes with `EDGE_TIPS` on the push-trained tracker)
is the only Phase 6 arm good under both pushes and sneakers. Neither range is an accepted
default; that needs owner acceptance after robot tests.
