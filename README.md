# super-adapter

Stage 1 motion-tracker training and the Stage 1b world adapter (AnyAdapter)
for Dollhouse Robotics' G1, built downstream of
[MJLab](https://github.com/mujocolab/mjlab), with **SuperMimic's native policy
representation**: a continuous 32-D tanh-bounded latent between the motion
encoder and the decoder.

This repository is a fork of `gpc-mjlab` (branch
`t3/world-adapter-shoe-ablations` at `75625da`). `gpc-mjlab` combines
SuperMimic's model-based training with Robo-GPC's 16-scalar, seven-level FSQ
bottleneck so its tracker can teach a token prior. Here the FSQ bottleneck is
replaced by SuperMimic's continuous latent (SuperMimic, arXiv:2610.28480v1,
Table A.4) and everything else is kept: the model-based BPTT optimizer, world
model, critic, CQ rewards, push-recovery episodes, the AnyAdapter Stage 1b
adapter and shoe domain randomization. The comparison isolates the
representation.

The GPC Stage 1.5, Stage 2 token prior, CoLA tasks and head model need
discrete codes and are not part of this repository.

## Specification and results

- [docs/stage1-spec.md](docs/stage1-spec.md): the training specification. The
  "Policy representation and network sizes" section records which values are
  SuperMimic paper settings and which are our decisions.
- [docs/supermimic-latent-ablations.md](docs/supermimic-latent-ablations.md):
  the SuperMimic-latent re-run of the Phase 6 push and shoe ablations, compared
  with the FSQ arms.
- [docs/world-adapter-shoe-ablations.md](docs/world-adapter-shoe-ablations.md)
  and [docs/stage1-implementation.md](docs/stage1-implementation.md):
  historical `gpc-mjlab` (FSQ) records, kept as the baseline and for the
  engineering choices this repository inherits.
- [docs/contact-quality-evaluation.md](docs/contact-quality-evaluation.md): the
  Stage 1 tracker success metric.

## Quick start

On a bare CUDA image, first install the EGL/GL libraries MuJoCo imports and the
Python headers PyTorch's Triton kernels compile against:
`apt-get install libegl1 libgl1 libglu1-mesa python3.12-dev build-essential`.

```bash
uv sync --extra cu130        # or --extra cpu
export HF_TOKEN=...
uv run ms-prepare-motions --source data/src --output data/motions \
  --datasets bones-15h-basic bones-advanced bones-floor g1-getups \
  --zero-joints head_pan_joint head_tilt_joint
uv run ms-train-stage1 --motions data/motions --run-dir runs/<job> --iterations <N> \
  --set fixed_joints=head_pan_joint,head_tilt_joint
```

A Stage 1b adapter run adds `adapter_type=anyadapter base_checkpoint=<tracker
resume_noreplay.pt>` and the adapter settings; see the results document for the
exact launch configurations.

Evaluation entry points: `ms-evaluate-stage1`, `ms-evaluate-stress`,
`ms-evaluate-contact-quality`, `ms-evaluate-push` and
`ms-render-adapter-video`.

Re-running `ms-train-stage1` with the same `--run-dir` resumes the native
state and the same Miniverse run. Every policy checkpoint is exported, checked
for parity and published into the run directory as a Miniverse checkpoint with
a motion switcher over example references. Watch runs with
`uv run miniverse serve runs` (loopback only; see [AGENTS.md](AGENTS.md)).

## Working on this project

Read [AGENTS.md](AGENTS.md) for the package layout, ownership boundaries and
validation policy. Do not add or commit unit tests. Validate through
reproducible execution and short training/evaluation runs, and report
unavailable checks honestly.
