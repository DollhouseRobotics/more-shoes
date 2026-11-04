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

This repository currently contains the specification and contributor guidance
only. Training code, robot assets and datasets have not been added, and no
validation or full-training run has been performed for this implementation.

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
  settings, compare both selected transformer widths, and generate with
  nucleus sampling at top-p 0.9 and temperature 1.0.

Downstream task adaptation is not part of the current implementation scope.
Finite validation budgets, datasets and remaining porting decisions must be
settled before launching training. A short validation run must establish
correctness before full training.

## Working on this project

Read [AGENTS.md](AGENTS.md) for the planned MJLab-aligned package layout,
ownership boundaries and validation policy. Do not add or commit unit tests.
Validate through reproducible execution and short training/evaluation runs
whenever practical, and provide commands, configurations, metrics and artifacts
that support each correctness claim. Report unavailable checks honestly.
