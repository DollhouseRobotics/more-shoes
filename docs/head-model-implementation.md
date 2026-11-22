# Head model implementation record

This file records how `src/gpc_mjlab` implements the head model for the
25-DoF GPC (spec, "Head model for the 25-DoF GPC"). It covers engineering
choices, commands and the 2026-11-21 runs. The full results, model files,
per-window evidence and renders are in the private HF model repo
`dollhouserobotics/G1-25-DOF-GPC` under `head/` (commit `009b79f7`, `head/README.md`).

## Package map

| Module | Responsibility |
| --- | --- |
| `rl/head.py` | Onboard body frame (56), `HeadModel` (MLP or 1D conv, optional codes), deployment filter `postprocess`, exported single step `HeadGraph` |
| `tasks/tracking/rl/head_data.py` | Dataset from a head-intact prepared corpus: body frames, reference head targets, tracker FSQ codes, group split, motion types; loading the 25-DoF tracker (neck removed) |
| `tasks/tracking/rl/head_train.py` | `HeadCfg`, training loop, held-out R²/MAE/jerk evaluation, Miniverse run with the tracker + head base bundle |
| `tasks/tracking/rl/head_export.py`, `miniverse_head_policy.py` | Head ONNX, bundle with models `tracker` and `head`, motion switcher and neck on/off command |
| `tasks/tracking/rl/head_rollout.py` | Native-MuJoCo 25-DoF tracker rollouts with the neck fixed or driven by a head model |
| `scripts/train_head.py`, `scripts/evaluate_head.py` | `gpc-train-head` (`--build-data`, training) and `gpc-evaluate-head` (`baselines`, `score`, `collect`, `closed-loop`, `render`) |

## Engineering choices

- **Inputs.** Each frame holds the 25 body joint positions minus the default
  pose, their velocities, the pelvis gyro and the projected gravity. These are
  the actor-observation channels without the neck and without the previous
  action. The history is 10 frames 0.1 s apart. On reset the buffer is filled
  with the current frame. The model never reads the head, so the body policy
  needs no head observation. The code variants add the 16 integer codes / 3.
- **Codes for training.** The 25-DoF tracker's EMA encoder runs on the
  reference with both neck channels zeroed (the corpus it trained on), with
  the robot placed on the reference.
- **Tracker interface.** The results below came from checkpoint 88000 of the
  first 25-DoF run, which kept 27-wide networks with the neck actions masked.
  That run predates the decision to remove fixed joints from the policy
  interface, so its checkpoints load only with its own code (the HF `code/`
  bundle, branch `g1-25dof`). On main, `load_tracker` builds the tracker from
  the checkpoint's `fixed_joints` and requires exactly both neck joints to be
  removed; the rollouts and exports use the tracker's 25-wide actions and
  expand them to the 27 position targets with the neck at zero. The numbers
  below have not been reproduced with such a tracker yet.
- **Filter.** The plan's single one-pole 4 Hz stage left the filtered tilt
  jerk at 1.4–2.1 times the reference head's on held-out clips. Two cascaded
  4 Hz stages bring it to 0.5–0.8 times, for about 0.02 pan R²; the rate
  limit stays at 3 rad/s and the clamp at the MJCF limits.
  Its state is (first stage, target). The controller resets it to the
  measured head.
- **Rollout mix (the plan's second pass).** The tracker rolls out with the neck
  fixed over every held-out group and a 20 % hash share
  (`sha256("rollout/"+group)`) of the training groups. Each training batch is
  half reference frames and half rollout frames, with the reference head as
  target and the tracker's codes on the robot state.
- **Bundle.** Miniverse 0.3 contracts need one `actuatorTargets` output that
  covers every actuator. The neck-only head model therefore has no contract;
  its interface is in the ONNX metadata key `com.dollhouserobotics.gpc.head_model`.
  The controller sends the tracker the robot state with the neck at 0 and at
  rest, as it was in training, and merges the head's two targets into the
  tracker's 27 position targets.
- **Corpus hash.** On an AVX-512 host, numpy 2.5.4 resampling gives qpos
  `fa6e6922…` (differences of at most 6e-8). With `NPY_DISABLE_CPU_FEATURES=X86_V4`
  the preparation reproduces the recorded `56d9ad14…`/`0b876f0e…` exactly.

## Commands

```bash
NPY_DISABLE_CPU_FEATURES=X86_V4 uv run gpc-prepare-motions --source data/src --output data/motions-head \
  --datasets bones-15h-basic bones-advanced bones-floor g1-getups
uv run gpc-train-head --build-data data/head --motions data/motions-head --tracker tracker.pt --val-percent 10
uv run gpc-evaluate-head collect --data data/head/dataset.pt --motions data/motions-head \
  --tracker tracker.pt --out data/head-rollout
uv run gpc-train-head --data data/head/dataset.pt --motions data/motions-head --tracker tracker.pt \
  --rollout data/head-rollout/dataset.pt --run-dir runs/head-body-mix --set steps=100000 rollout_share=0.5
uv run gpc-evaluate-head baselines --data data/head/dataset.pt --out runs/head-eval
uv run gpc-evaluate-head closed-loop --data data/head/dataset.pt --motions data/motions-head \
  --tracker tracker.pt --out runs/head-eval/closed-loop --head runs/*/head_0100000.pt --include ...
MUJOCO_GL=egl uv run gpc-evaluate-head render --out runs/head-eval/closed-loop --mode head-body-mix \
  --video-dir runs/head-eval/renders --keys turn_run_270_R_003__A348:0 ...
```

Variants: `head-body` (defaults), `head-codes` (`codes=true`), `head-codes-2s`
(`codes=true frames=20`), `head-conv-codes` (`codes=true arch="conv" frames=50
stride=1`, 30k steps), `head-body-mix` and `head-codes-mix` (`rollout_share=0.5`).
All use seed 1, 100k AdamW steps, batch 4096 and SM Table A.1 sensor noise.
They ran on one RTX 3090 (Vast), about 8 minutes each, five at a time.

## Results (2026-11-21)

Held-out R² pan / tilt on reference frames (2,471 clips, 1,815 groups):

| Model | all | turns | locomotion | floor + getups | upper body |
| --- | --- | --- | --- | --- | --- |
| constant median | 0.00 / -0.03 | 0.00 / -0.03 | 0.00 / -0.06 | 0.00 / -0.17 | 0.00 / 0.00 |
| linear, 1 s history | 0.64 / 0.45 | 0.13 / -0.05 | 0.30 / 0.02 | 0.73 / 0.59 | 0.27 / -0.02 |
| MLP, 1 s history | 0.83 / 0.72 | 0.57 / 0.42 | 0.63 / 0.39 | 0.90 / 0.84 | 0.53 / 0.36 |
| MLP + codes | 0.83 / 0.73 | 0.61 / 0.46 | 0.61 / 0.35 | 0.90 / 0.85 | 0.51 / 0.36 |
| MLP, rollout mix (chosen) | 0.80 / 0.69 | 0.60 / 0.34 | 0.55 / 0.30 | 0.87 / 0.82 | 0.47 / 0.31 |

Closed loop with the tracker (483 held-out 10 s windows, native MuJoCo):

| Neck | Contact-quality pass | Head target R² pan / tilt | turns | floor + getups | Jerk pan / tilt (ref 414 / 386) |
| --- | --- | --- | --- | --- | --- |
| fixed | 0.934 | -0.18 / -2.56 | | | 0 / 0 |
| MLP, 1 s history | 0.934 | 0.47 / 0.39 | 0.18 / 0.07 | 0.49 / 0.55 | 125 / 345 |
| MLP + codes | 0.934 | 0.46 / 0.40 | 0.24 / 0.06 | 0.48 / 0.55 | 137 / 378 |
| MLP, rollout mix (chosen) | 0.934 | 0.57 / 0.50 | 0.31 / 0.11 | 0.65 / 0.69 | 120 / 281 |
| MLP + codes, rollout mix | 0.934 | 0.53 / 0.53 | 0.36 / 0.13 | 0.67 / 0.71 | 156 / 361 |

No window changed contact-quality pass/fail with the head moving, in any
variant, and the mean quality changed by at most 0.0003. On reference frames
the codes help turns (pan 0.57 → 0.61), but closed-loop locomotion gets worse
(codes-mix pan R² -0.01 against 0.37 for body-mix). The rollout mix gives the
largest closed-loop gain. Body-mix is chosen because it is the best overall,
the smoothest and needs no prior onboard. It reaches the acceptance targets
(above the linear baseline on turns and floor, jerk below the reference
head's, no measured tracker cost).

## Limitations

- The closed loop covers only the Stage 1 tracker. The Stage 2 prior and the
  CoLAs are untrained, and code variants saw tracker codes, not prior samples.
- The published checkpoints ran in the served view, with a working motion
  switcher and neck toggle. Its RRD recording failed because miniverse-sdk
  0.9.2 does not serve `viewer/assets/wasm/miniverse_rrd.js`.
- Evaluation uses nominal physics and clean observations.
- In closed loop, locomotion tilt R² is negative for every variant.
