# gpc-mjlab

Generative Pretrained Controller training for Dollhouse Robotics' custom
27-actuator G1, built as a downstream project of
[MJLab](https://github.com/mujocolab/mjlab). MJLab supplies the manager-based
environment and MuJoCo Warp simulation; this project owns the robot-specific
task and learning algorithms. It is not a fork of MJLab or a port of the
existing ProtoMotions trainer wholesale.

## Specification

The implementation reference is
[docs/gpc-mjlab-stage1-spec.md](docs/gpc-mjlab-stage1-spec.md). Despite its
historical filename, it covers Stage 1, Stage 1.5 and Stage 2, with sources,
accepted decisions and unresolved details recorded separately.

Stage 1 tracker training is implemented in `src/gpc_mjlab`. Implementation
choices that the specification leaves open, and the validation evidence, are
recorded in [docs/stage1-implementation.md](docs/stage1-implementation.md).
Stage 1.5 refinement code (stratification, acquisition/consolidation training,
evaluation and checkpoint publication) is implemented but has not been run on
an accepted Stage 1 teacher. Its commands, engineering choices and the required
uncalibrated `consolidation_weight` are recorded in
[docs/stage15-implementation.md](docs/stage15-implementation.md).
Stage 2 prior training (expert collection from a frozen teacher, supervised
token training at width 1024, held-out and closed-loop generation
evaluation, resume and Miniverse checkpoints with start-pose and sampler-seed
controls) is implemented. It has been checked only mechanically, against a
random smoke teacher. It has not been trained on an accepted Stage 1.5 teacher. See
[docs/stage2-implementation.md](docs/stage2-implementation.md).

## Stage 1 quick start

On a bare CUDA image, first install the EGL/GL libraries MuJoCo imports and the
Python headers PyTorch's Triton kernels compile against:
`apt-get install libegl1 libgl1 libglu1-mesa python3.12-dev build-essential`.

```bash
uv sync --extra cu130        # or --extra cpu
export HF_TOKEN=...
uv run gpc-prepare-motions --source data/bones-seed-50h --output data/motions
uv run gpc-train-stage1 --motions data/motions --run-dir runs/<job> --iterations <N>
uv run gpc-evaluate-stage1 --motions data/motions --run-dir runs/<job> \
  --report runs/<job>/preservation_report.json
```

Re-running `gpc-train-stage1` with the same `--run-dir` resumes the native
state and the same Miniverse run. Every policy checkpoint is exported, checked
for parity and published into the run directory as a Miniverse checkpoint with
a motion switcher over held-out example references. Watch metrics and run
checkpoints in the browser with `uv run miniverse serve runs` (in an orb, as a
supervised service with a portal; see [AGENTS.md](AGENTS.md)).

## Training stages

- **Stage 1: tracker training.** Combine SuperMimic's learned-dynamics and
  differentiable imagined-return training with Robo-GPC's encoder, 16-scalar
  seven-level FSQ bottleneck and sensor-conditioned action decoder.
- **Stage 1.5: skill refinement.** Adapt Extreme-RGMT's challenging/mastered
  motion split and acquisition/consolidation scheme to SuperMimic. Improve
  difficult motions while preserving mastered behavior through action matching
  against the frozen Stage 1 tracker. Validate the baseline before adding STAR.
- **Stage 2: generative prior.** Freeze the refined tracker and learn a
  proprioception-conditioned autoregressive distribution over grouped FSQ
  codes. Follow Robo-GPC, use pinned original-GPC code defaults for missing
  settings, use transformer width 1024, and generate with
  nucleus sampling at top-p 0.9 and temperature 1.0.

Joystick RLFT (CoLA command adapters on the frozen Stage 2 prior) is
implemented; see [docs/rlft-implementation.md](docs/rlft-implementation.md).
A crouch CoLA on the same prior (`gpc-train-crouch`) is recorded in
[docs/crouch-implementation.md](docs/crouch-implementation.md).

Robo-GPC's Safe-Fall task (CoLA adapters that lower the robot to a settled
lying pose with limited floor impacts) is implemented on the same frozen
prior; see [docs/safe-fall-implementation.md](docs/safe-fall-implementation.md).
A get-down CoLA (`gpc-train-get-down`) lowers the robot onto its back slowly
from wherever it is, with an AMP style reward on a floor-dataset reference
clip, a pelvis-height reward and the Safe-Fall impact terms; see
[docs/get-down-implementation.md](docs/get-down-implementation.md).
Finite validation budgets, datasets and remaining porting decisions must be
settled before launching training. A short validation run must establish
correctness before full training.

## Metrics and checkpoint Miniverses

All training runs, including quick validation runs, log metrics and publish
checkpoints with the `miniverse` package from
[`miniverse-sdk`](https://pypi.org/project/miniverse-sdk/) 0.9. Each `--run-dir`
is a local Miniverse run directory that `miniverse serve` shows live, with
metric graphs and checkpoints that run in the browser. Resume keeps the same
run, and the run directory records code, configuration, dataset and robot
revisions. `miniverse push` can mirror a run to a private miniverse.bot run on
request. The cloud training API used by `miniverse-sdk` 0.8 and earlier is
retired.

Every saved policy checkpoint must have a corresponding Miniverse checkpoint
with the exact exported policy and an interactive demonstration suited to its
task. Stage 1 trackers need a motion switcher with several example references;
Stage 1.5 should include mastered and challenging examples. A future
joystick-conditioned policy needs working joystick controls. A video or a
Miniverse running different weights is not a checkpoint demonstration.

Keep native resumable training checkpoints as well. Validate exported-policy
parity and the checkpoint Miniverse, and report publication failures rather
than silently dropping telemetry. Pushing to miniverse.bot does not authorize
making private models or datasets public.

## Working on this project

Read [AGENTS.md](AGENTS.md) for the planned MJLab-aligned package layout,
ownership boundaries and validation policy. Do not add or commit unit tests.
Validate through reproducible execution and short training/evaluation runs
whenever practical, and provide commands, configurations, metrics and artifacts
that support each correctness claim. Report unavailable checks honestly.
