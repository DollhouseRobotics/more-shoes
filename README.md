# more-shoes

Stage 1 motion-tracker training for Dollhouse Robotics' G1 with shoe domain
randomization, built downstream of [MJLab](https://github.com/mujocolab/mjlab).

The tracker is SuperMimic's: a motion encoder, a continuous 32-D tanh-bounded
latent and a decoder (SuperMimic, arXiv:2610.28480v1, Table A.4), trained with
model-based BPTT through a learned world model, a privileged critic, the CQ
rewards and push-recovery episodes. Training can put randomized sneakers on the
robot: flat parametric soles or profile shoes with rockers, toe spring, heel
bevels and soft midsoles, together with contact compliance, actuator friction,
action delay and velocity kicks.

A plain tracker trained this way stands and tracks in sneakers about as well
as, or better than, a tracker with a learned world adapter
([docs/shoe-randomization-results.md](docs/shoe-randomization-results.md)).
The Stage 1b world-adapter work and its history are in
[DollhouseRobotics/super-adapter](https://github.com/DollhouseRobotics/super-adapter).

## Documents

- [docs/stage1-spec.md](docs/stage1-spec.md): the training specification,
  including the shoe randomization and push-recovery sections. "Policy
  representation and network sizes" records which values are SuperMimic paper
  settings and which are our decisions.
- [docs/shoe-randomization-results.md](docs/shoe-randomization-results.md):
  barefoot against shoe-randomized trackers in simulation.
- [docs/contact-quality-evaluation.md](docs/contact-quality-evaluation.md): the
  tracker success metric.
- [docs/stage1-implementation.md](docs/stage1-implementation.md) and
  [docs/shoe-zero-shot-evaluation.md](docs/shoe-zero-shot-evaluation.md):
  historical `gpc-mjlab` (FSQ latent) records for the engineering choices this
  repository inherits.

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

`--set` takes `Stage1Cfg` fields as `key=json`. `fixed_joints` and
`example_clips` take comma-separated names. Re-running `ms-train-stage1` with
the same `--run-dir` resumes the native state and the same Miniverse run; the
stored `config.json` is authoritative, and tracker run directories written by
super-adapter resume too. Every policy checkpoint is exported, checked for
parity and published into the run directory as a Miniverse checkpoint with a
motion switcher over example references. Watch runs with
`uv run miniverse serve runs` (loopback only; see [AGENTS.md](AGENTS.md)).

Runs upload no checkpoints to Hugging Face unless `hf_repo` is set. Use
`hf_repo="dollhouserobotics/more-shoes"`: a private repository that does not
exist yet and must be created first, following the `saving-training-artifacts`
skill. Earlier runs are in `dollhouserobotics/super-adapter` (continuous latent)
and `dollhouserobotics/dollhouse-g1-25dof-world-adapter` (`gpc-mjlab`, FSQ).

## Shoe tracker recipe

The robot-tested shoe tracker is `p7-push-tracker-shoedr`: 20,000 iterations,
seed 1, trained in `gpc-mjlab` at `8154492` with the FSQ latent
(`dollhouserobotics/dollhouse-g1-25dof-world-adapter`, branch
`run/p7-push-tracker-shoedr`). On this repository's continuous latent the same
recipe is:

```bash
uv run ms-train-stage1 --motions data/motions --run-dir runs/shoe-tracker --iterations 20000 \
  --set seed=1 fixed_joints=head_pan_joint,head_tilt_joint probe_share=0 \
    shoe_probability=0.75 shoe_context=true shoe_solref=true shoe_profile=true \
    'shoe_ranges={"tip_m":[-0.045,0.06]}' \
    actuator_friction=true action_delay_max=2 push_interval_s=5 push_vel_max=0.6
```

with `data/motions` prepared from all four datasets as in the quick start.
Push episodes (`push_share` 0.2 and the rest of the push curriculum) and
`nominal_physics=false` are the defaults. Apart from the removed world-adapter
fields, the resolved configuration differs from `p7-push-tracker-shoedr`'s only
in `latent_dim` (32, the continuous latent), `resume_interval` (1000 instead of
500; no effect on training) and the Hugging Face target. Add
`hf_repo=...` for durable checkpoints on rented GPUs.

**This continuous-latent variant has not been trained yet.** Only a short
smoke run of it exists; its numbers say nothing about the final policy. The
results in [docs/shoe-randomization-results.md](docs/shoe-randomization-results.md)
are for the FSQ-latent `p7-push-tracker-shoedr`.

## Evaluation

- `ms-evaluate-contact-quality`: the tracker success metric on reference
  windows, barefoot or in a named shoe (`--shoe hw_size4_fit`).
- `ms-evaluate-stress`: standing and tracking under shoes, the profile-shoe
  gauntlet, contact compliance, delay, payload and pushes.
- `ms-evaluate-push`: push recovery from standing poses, barefoot or shod.
- `ms-evaluate-stage1`: training-state preservation, standing and zero-shot
  shoe evaluations of a run directory.
- `ms-render-shoe-video`: side-by-side rollout videos of trackers in a stress
  condition.

## Working on this project

Read [AGENTS.md](AGENTS.md) for the package layout, ownership boundaries and
validation policy. Do not add or commit unit tests. Validate through
reproducible execution and short training/evaluation runs, and report
unavailable checks honestly.
