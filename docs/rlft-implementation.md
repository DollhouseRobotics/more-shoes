# Joystick RLFT (CoLA) implementation record

This file records how `src/gpc_mjlab` implements joystick RLFT on the frozen
Stage 2 prior (spec, "Joystick RLFT (CoLA) on the Stage 2 prior"), the
engineering choices the spec leaves open, and the validation evidence.
Commands, rewards, adapter and PPO settings come from the G1 gpc steering
implementation (`DollhouseRobotics/g1-gpc@774eba3`,
`src/dollhouse_g1/steering.py`, `steering_policy.py`, `steering_training.py`,
`steering_env.py`) and are not repeated here.

## Package map

| Module | Responsibility |
| --- | --- |
| `rl/cola.py` | `DoRA` command adapter, `ColaPolicy` (frozen prior + decoder, explicit post-LN blocks, key/value-cached sampling, teacher-forced logits), full-support categorical draw and statistics |
| `tasks/steering/mdp.py` | `SteeringCommands` (facing anchor, resampling) and `steering_reward` |
| `tasks/steering/steering_env_cfg.py` | MJLab steering env: tracking scene/robot/actuation/randomization, standing reset with uniform yaw, non-foot contact sensor |
| `tasks/steering/rl/cola_cfg.py` | `ColaCfg`: G1 gpc settings and our choices |
| `tasks/steering/rl/cola_env.py` | `SteeringEnv`: Stage 1 sensing/history, reward, termination, timeout, diagnostics |
| `tasks/steering/rl/cola.py` | `ColaTrainer`: rollout, GAE, PPO, evaluation with preservation fingerprints, native state |
| `tasks/steering/rl/cola_run.py`, `cola_export.py`, `miniverse_cola_policy.py` | Run directory, Miniverse run and checkpoints, fused ONNX step, joystick bundle/controller, parity and closed-loop checks |
| `scripts/train_rlft.py`, `scripts/check_miniverse_rlft.py` | Thin CLIs |

## Engineering choices

### Policy

- Prior input is the newest frame of the decoder history: the noisy
  90-scalar Stage 1 frame with calibration bias and the executed previous
  normalized action, exactly what Stage 2 trained on. The Miniverse graph uses
  the clean frame without bias, as the Stage 2 export does.
- Adapters: one DoRA per transformer layer on that layer's input, FiLM
  (gamma, beta) from the raw 4-D command, `m = 0` at start (exact base
  equivalence, checked to 0.0 logit difference), `A ~ N(0, 1/d)`,
  `B ~ N(0, 1e-8)`. Only adapter parameters are optimized; the observation
  encoder, statistics, embeddings, head and decoder never change
  (`eval/frozen_unchanged`).
- Sampling: full-support temperature-1 categorical by inverting the
  vocabulary-order CDF with an explicit uniform, so the controller owns the
  randomness and the export reproduces training draws.
- The transformer is evaluated by explicit post-LN blocks with
  matmul/softmax attention instead of `nn.TransformerEncoderLayer`. In FP32
  they are within 3.6e-5 of a float64 reference, the same as the stock layer
  with its fast path disabled. The stock eval fast path is 3.5e-2 away.
- Rollout sampling uses a per-layer key/value cache. Base logits from the
  rollout are kept and reused in PPO, since the base is frozen and sees the
  same inputs.

### Task

- Reset: MJLab default standing pose at 0.76 m, uniform yaw, uniform ±0.02 rad
  joint offsets, zero velocity, Stage 1 physical randomization per episode.
  No reset pose/velocity perturbation and no pushes.
- Heading and velocity use the pelvis free joint (the source used its root).
- Action-rate term: L2 of `(a_t - a_{t-1}) * action_scale`, the physical
  joint-target change, with a zero previous action at reset.
- Joint-limit term: MJLab's 0.9 soft limits (the source's 0.9 fraction of the
  physical range); termination at 1 rad beyond the hard range.
- Undesired contact: count of non-foot bodies whose MJLab net contact force
  exceeds 1 N after the step.
- Critic input: prior-normalized clean frame, command, local planar base
  velocity, vertical velocity, pelvis height, fallen-step fraction and command
  clock (G1 gpc layout, our frame).
- Evaluation: separate 128-env MJLab environment, 400 steps from fresh resets
  with seeded commands and sampler draws, the G1 gpc success thresholds; the
  base prior is evaluated with the same seeds at iteration 0. Training
  environment, RNG streams, adapters, critic and frozen weights are
  fingerprinted around each evaluation (`preservation.jsonl`).

### Optimization and throughput

- Single GPU, 4096 envs, minibatch 4096, no microbatching. The source's
  update-KL early stop and gradient clipping are kept. TF32 for all
  transformer matmuls in rollout and PPO; simulator-side code and decoder stay
  FP32.
- Measured on one RTX 4090 (Vast 59443744), 4096 envs × 32 steps:

| Change | Collect (s) | PPO (s) | Iteration (s) |
| --- | --- | --- | --- |
| Straight port (full recompute per token, stock layers) | 5.55 | 7.92 | 13.5 |
| Key/value-cached sampling, rollout base logits reused in PPO | 4.28 | 5.72 | 10.0 |
| Explicit matmul attention (PyTorch's FP32 memory-efficient kernel took 53% of rollout GPU time on these ≤4-position sequences) | 2.64 | 4.02 | 6.7 |

  `torch.compile` was tried and not adopted at the time: the compiled rollout
  step was slower (80 vs 55 ms) and the compiled PPO step (44 vs 58 ms) would
  put rollout and replay log-probabilities on different numeric paths. The
  2026-11-20 `compile` option compiles only PPO's logits and statistics, with
  the rollout step replayed from a CUDA graph; the measured log-ratio noise is
  under "Speed experiments".
- With TF32 the cached sampler's adapted logits differ from teacher-forced
  logits by at most 5e-3 (1.4e-5 in FP32), which bounds the rollout/replay
  log-ratio noise far inside the 0.2 PPO clip.

### Checkpoints and Miniverse

- Every `checkpoint_interval` (100) iterations and at the stop: `resume.pt`
  (adapters, critic, both AdamW states, counters, RNG, sampler, shuffle and
  command generators) and the inference state; numbered `policy_*.pt` every
  500. Live episodes restart on resume, as in Stage 2.
- Each saved policy is exported in a background process, parity-checked on
  32 random inputs, latency-measured and run in native MuJoCo through a
  scripted joystick sequence with the bundle's own `policy.py`, then
  published with idempotency key `<job>:policy:<step>`.
- Bundle: one fused `policy` model (state, history, previous action, reset,
  four uniforms, command → targets), a `movement` joystick (UI [right,
  forward] → [forward, left] m/s, clipped to 1.5 m/s) and a `facing` scalar,
  each with gamepad bindings, and the default standing start.

## Validation evidence

See "Runs" below for the commands. Hardware: Vast 59443744, 1 × RTX 4090,
driver 595.58.03, torch 2.14.1+cu130.

| Check | Result |
| --- | --- |
| Base equivalence at start | Adapted (m = 0) vs base logits: 0.0; base path vs Stage 2 `CodePrior` (unfused): 3.6e-5 vs float64 for both |
| Cached sampler | FP32 1.4e-5 / TF32 5e-3 max logit difference to teacher-forced; base path bitwise equal |
| Export (nonzero random adapters) | 32 parity samples: 0 token mismatches, targets 1.3e-6; native-MuJoCo closed loop 500 steps: 0 token mismatches, action difference 3.8e-6; strict `model validate` and `bundle validate` clean |
| Smoke run and resume | `runs/rlft-smoke` (256 envs), Miniverse run `trn_242a673be3ff4951ad7e45baf9a83e0d`: checkpoints 2, 3 ready; resumed at 3 into the same run, checkpoint 4 ready (`brv_f95f4066…`); preservation 1 at 0, 2, 3, 4; actor and critic updates and KL to base nonzero from iteration 1 |
| Base prior from the standing reset | 256 randomized MJLab episodes: 3% fall below 0.45 m within 10 s, none within 2 s. Exported step-3 bundle in native MuJoCo, 16 sampler seeds: all stand 5 s |
| Miniverse controls | `gpc-check-miniverse-rlft` on the step-2 revision passed and the joystick and facing commands were applied (`effectiveCommands`), but the robot fell at 1.78 s |

### Open issue: Miniverse inference differs from the exported graph

Miniverse serves these checkpoints through a TensorRT plan
(`backend: tensorrt_plan`, no CPU fallback). From the same start, the step-0
actuation in Miniverse equals the local controller's; from step 1 on it does
not. Isolated, with the step-2 revision:

- Physics: from Miniverse's own step-0 state and actuation, native MuJoCo
  reproduces its step-1 state to 3.5e-8 (qpos) and 8.8e-7 (qvel).
- Controller randomness: the Miniverse sandbox's
  `np.random.default_rng(0)` yields the same draws as local NumPy.
- Model: on Miniverse's exact step-1 state, ONNX Runtime and a local
  TensorRT 11.4 engine (TF32 on and off) agree on all 66 tested inputs
  (tokens equal, targets within 1.1e-6), yet both differ from the actuation
  Miniverse applied by 0.21. Zeroed or misrouted carried history, previous
  action, reset flag or uniform draws do not reproduce Miniverse's value either.

So the server-side compiled model (TensorRT-RTX or a different TensorRT
build) evaluates this graph differently. Training is unaffected; the
Miniverse viewer currently does not reproduce the trained policy exactly.
The Stage 2 prior bundle uses the same sampler/controller pattern and has
not been checked this way.

## Full run (launched 2026-11-06)

| Item | Value |
| --- | --- |
| Host | Vast 59443744 (offer 59328127): 1 × RTX 4090, EPYC 7302, 125 GB RAM, about 800/830 Mb/s, $0.37/h; cheapest verified 4090/5090 with ≥500/200 Mb/s at launch |
| Code | Local `e21d2e8` plus the telemetry fix `b5d247c`, pushed after rebasing as `67e38f5` and `b681b3d` |
| Prior | Stage 2 width-1024 run `stage2-w1024-s15c3000` numbered checkpoint 19000 (`policy_0019000.pt`, sha256 `ad532d0b…ec3a`; held-out CE 2.44, generation survival 0.875 at 19000); its teacher is Stage 1.5 `stage15-contact-8000-con1` checkpoint 3000 |
| Miniverse | Run `trn_8616b05455464f0e9ad7c10275f9e425` |
| Budget | G1 gpc 500 M transitions: stops at iteration 3814 (`--iterations 4000`) |
| Throughput | 6.65 s per iteration, about 7 h |

```bash
gpc-train-rlft --prior /root/priors/stage2_w1024_policy_0019000.pt \
  --run-dir runs/rlft-cola-s2w1024-19000-b --iterations 4000 --device cuda:0
```

The first launch (`runs/rlft-cola-s2w1024-19000`, Miniverse
`trn_df0e13e5c22049c2afab38b50051428f`, now `stopped`) was stopped at about
iteration 35. Every third iteration took 13–16 s because `Telemetry.log`
waited on the lock held by a 6–10 s flush from this host. With the fix, `log`
queues samples and the flusher journals them before uploading. The relaunch
then holds 6.6–7.4 s per iteration with no flush failures. One relaunch
attempt also failed before training: the host lost DNS while creating the
Miniverse run, after uploading source revision 1. The retry uploaded revision
2 (`brv_ab552a151af446448d7cb0e44aba02fb`), which the run pins. Revision 1 is
unused.

Frozen-prior baseline (iteration 0 of the relaunch, evaluation seeds): task
reward 1.273 per step, success 0.070, survival 0.992 over 8 s, velocity error
0.87 m/s, facing error 1.33 rad, training state preserved. The first launch
measured 1.316, 0.023, 1.0, 0.86 m/s and 1.28 rad.

Iteration 100: task reward 1.751, success 0.031, survival 0.992, velocity
error 0.98 m/s, facing error 0.83 rad, KL to the base 0.28, training state
preserved. Checkpoint 100 is ready as `tck_1c53133405774368a4c89abd88030ec1`
(revision `brv_7127bd0d6a6b4c9bb9ab50034510f03b`).

### Outcome (stopped at iteration 3802)

The run crashed at 02:11 UTC on 2026-11-07, at iteration 3802 of 3814. The
export worker's parity check for checkpoint 3800 could not create ONNX
Runtime threads (`pthread_create` error 11). The container limits it to 1792
processes and threads. Metric flush failures also rose near the end (20 in
total), which suggests threads accumulated during the run; this was not
confirmed. `drain_exports` re-raises export errors, so one failed export
stopped training. Both causes are addressed for the next run (below).
The owner chose not to resume. The run was marked `stopped` after confirming
that all 3879 metric samples were acknowledged. The host was destroyed, so
`resume.pt` and the native checkpoints at 3500 and 3800 are gone.

| Evaluation | Iteration 0 | Iteration 3800 |
| --- | --- | --- |
| Task reward per step | 1.273 | 2.528 |
| Success rate | 0.070 | 0.516 (0.48–0.59 from 2600 to 3800) |
| Survival over 8 s | 0.992 | 1.0 |
| Velocity error | 0.87 m/s | 0.37 m/s |
| Facing error | 1.33 rad | 0.23 rad |
| KL to the base | 0 | 1.11 |

Most of the gain came by about iteration 1900 (training task reward 2.50). Training-episode
falls stayed near 0.1%, the value function explained about 92% of the return
variance, and actuator saturation was about 0.1%. Every side evaluation
preserved the training state. Iterations slowed from 6.7 s to 7.2 s over the
run. All 37 published checkpoints (100–3700) are ready. The final checkpoint is
3700, `tck_7b901ca1199b41389f89ccc8ceeea546` (revision
`brv_27b9c949bbc2440891796d86bf9e20bc`), and the last numbered checkpoint is
3500, `tck_7c8f4a92019542c6b9d9ea06d8b1e4da`.

## Run on the no-advanced Stage 2 prior (launched 2026-11-08)

The owner asked for a new run on the Stage 2 checkpoint that had just
finished: width-1024 run `stage2-w1024-noadv` (all data with no held-out
split, without bones-advanced; Miniverse `trn_0e4f34acecad44f89aa269692456828b`),
numbered checkpoint 23000. Its teacher and decoder are the same Stage 1.5
checkpoint 3000 as before (tracker digest `1c19ed013153ff92`).

| Item | Value |
| --- | --- |
| Host | Vast 59644976 (offer 58648391): 1 × RTX 4090, 16 cores, 125 GB RAM, about 790/770 Mb/s, $0.37/h; cheapest verified 4090/5090 with ≥500/200 Mb/s, reliability above 0.98 |
| Code | Local `1f73e3c`, pushed after rebasing as `1551ff1`. The pushed tree also has the Stage 2 thread's publisher retry change in `telemetry.py`, which this run did not use |
| Prior | `policy_0023000.pt`, sha256 `6619dfc65c73ca7ca007779cb2973e028bbb31e485b74b6f49747dd5618ea811`, prior digest `fc046db098852438` |
| Miniverse | Run `trn_355d82295d924404962a0689db96ce1f` |
| Budget | Same as before: stops at iteration 3814 |
| Throughput | 6.6 s per iteration, about 7 h |

```bash
gpc-train-rlft --prior /root/priors/stage2_w1024_noadv_policy_0023000.pt \
  --run-dir runs/rlft-cola-s2noadv-23000 --iterations 4000 --device cuda:0
```

Changes since the first run:

- `load_prior` keeps only the configuration fields this checkout defines. The
  new prior's configuration adds `quality_interval` and `quality_seeds` from
  unpushed Stage 2 code, which `Stage2Cfg.from_dict` would reject.
- After every metric flush, telemetry calls
  `rerun_bindings.flush_and_cleanup_orphaned_recordings()`. miniverse-sdk
  0.7.1 opens a rerun recording per flush, and its two threads outlive
  `disconnect()`. The Stage 1 throughput work found this leak, which is the
  likely cause of the first run's `pthread_create` failure.
- Each export ends with `gc.collect()`, so ONNX Runtime sessions held in
  reference cycles release their threads.
- A failed export is logged and counted as `export/failures`. The native
  checkpoint stays on disk and training continues. A broken export pool is
  replaced. A scratch probe confirmed both paths: an export that raised and a
  worker that exited, followed by a successful export.

Host setup on `nvidia/cuda:13.0.1-devel-ubuntu24.04` also needs `libegl1`,
for the MuJoCo import, and `python3.12-dev`, for Triton's CUDA helper. The
first launch attempt stopped on the missing headers during the baseline
evaluation, before logging any metrics, and the relaunch reused its run
directory and Miniverse run.

Frozen-prior baseline (iteration 0, evaluation seeds): task reward 1.237 per
step, success 0.023, survival 1.0 over 8 s, velocity error 0.85 m/s, facing
error 1.33 rad, training state preserved.

Iteration 100: task reward 1.625, success 0.008, survival 0.992, velocity
error 1.02 m/s, facing error 1.05 rad, KL to the base 0.19, training state
preserved. Checkpoint 100 is ready as `tck_78831c58d12f4ded995a3c1c961a31f2`
(revision `brv_e8f645b5c9504bd38119164b82c6f737`). Thread counts stayed flat
after startup: the trainer had 65 threads at 29 flushes and 63 at 36, the
export worker 41 at both, and the container 117 then 115 tasks of 1792.
Without the rerun cleanup, the trainer would have gained about two threads
per flush.

### Outcome (stopped at plateau, iteration 2527)

The hourly monitor found a plateau at iteration 2400: compared with the five
evaluations from 1500 to 1900, the means of the five from 2000 to 2400 gained
0.93% in task reward (2.442 → 2.464), and velocity error and facing error fell
by only 0.015 m/s and 0.016 rad. The plateau thresholds are 1%, 0.02 m/s and
0.02 rad. After checkpoint 2500 was ready on Miniverse, the trainer received
SIGINT at 06:08 UTC on 2026-11-08 and stopped at iteration 2527 with no
pending exports or publishes. All 2579 metric samples were acknowledged
before the run was marked `stopped`.

| Evaluation | Iteration 0 | Iteration 2500 | First run, 2500 | First run, 3800 |
| --- | --- | --- | --- | --- |
| Task reward per step | 1.237 | 2.475 | 2.493 | 2.528 |
| Success rate | 0.023 | 0.477 | 0.539 | 0.516 |
| Survival over 8 s | 1.0 | 1.0 | 1.0 | 1.0 |
| Velocity error | 0.85 m/s | 0.41 m/s | 0.40 m/s | 0.37 m/s |
| Facing error | 1.33 rad | 0.27 rad | 0.25 rad | 0.23 rad |
| KL to the base | 0 | 1.21 | 1.16 | 1.11 |

Over the last 100 training iterations, falls were 0.13%, the value function
explained 92% of the return variance and actuator saturation was 0.07%.
Iterations averaged 7.0 s. Every side evaluation preserved the training
state. There were no metric flush failures, export failures or publish
failures, and the trainer stayed at 63–65 threads with the container at about
115 of 1792 tasks for the whole run. All 25 published checkpoints (100–2500)
are ready. The final and last numbered checkpoint is 2500,
`tck_20a3ae07db9e49099e8308548e32941e` (revision
`brv_d4ebc119e9cb479e9bd4565cdf675e3b`).

The native checkpoints (`latest.pt`, `policy_0000500.pt` through
`policy_0002500.pt`), `resume.pt`, the ledgers, metrics, export reports and the
filtered log are in `runs/rlft-cola-s2noadv-23000-records/` on the orb of the
joystick RLFT thread, sha256-verified against the host (`records.sha256`).
They are not in Git. Host 59644976 was destroyed after about 5.2 h, about
$2 of compute.

## Idle gaze run (offline, launched 2026-11-10)

The owner chose the gaze-command approach for idle behaviour (spec section
"Idle gaze extension"). While the commanded speed is zero, the robot should
stand still and look at sampled targets. The command adds gaze direction and
pitch. An idle gaze reward is computed on the head link's forward axis. There
is also an idle stillness reward and a foot-slip penalty, both gated on the
facing being settled. The owner then said not to use Miniverse, because
Miniverse bundle uploads failed with "Modal bundle job returned HTTP 404". The
run used `gpc-train-rlft --offline`. It built the same bundles and exports
with their parity and closed-loop checks, but it created no Miniverse run and
published nothing. `miniverse.json` records `offline: true` and
`run_id: null`.

- Host: Vast 60106335, 1× RTX 4090, 32 cores, $0.56/h with storage. It ran
  18:23 UTC on 2026-11-10 to 03:28 UTC on 2026-11-11, about 9.1 h and $5,
  including setup, the smoke and the render.
- Code: training ran local commit `9f01e75` (clean tree, recorded in
  `miniverse.json`). The render used the script fixes `d2a00d2` and `31f076a`,
  which change only `render_rlft.py`.
- Prior: `stage2_w1024_noadv_policy_0023000.pt`, sha256 `6619dfc6…a811`,
  frozen teacher `stage15_policy_0003000.pt`. Seeds: train 1729, eval 99173.
- Smoke: an offline run of 4 iterations, then a resume to 6. Every side
  evaluation preserved the training state. The export at iteration 4 had 0
  parity token mismatches, and its closed loop had 0 token mismatches and no
  fall.

The run went to its normal end at iteration 3814. The plateau monitor never
fired. Its last check, at iteration 3300, compared the five evaluations from
2900 to 3300 with the five before them and found a task-reward gain of 1.47%,
above the 1% threshold. The trainer exited cleanly after exporting iteration
3814, with no traceback. Iterations averaged 7.7 s. The trainer stayed at 164
threads for the whole run. There were 0 export failures, and every one of
the side evaluations preserved the training state.

| Evaluation | Iteration 0 (frozen prior) | Iteration 3814 |
| --- | --- | --- |
| Task reward per step | 1.304 | 3.260 |
| Success rate | 0.086 | 0.633 |
| Survival over 8 s | 0.992 | 0.992 |
| Velocity error | 0.73 m/s | 0.34 m/s |
| Facing error | 1.36 rad | 0.20 rad |
| Idle gaze error | 1.49 rad | 0.31 rad |
| Idle head yaw from pelvis | 0.12 rad | 0.06 rad |
| Idle pelvis speed | 0.34 m/s | 0.10 m/s |
| Idle ankle speed | 0.69 m/s | 0.17 m/s |
| KL to the base | 0 | 1.70 |

The policy learned to stand still but not to look around. Idle pelvis and
ankle speed fell to about a third of the prior's. The gaze error fell from
1.49 to 0.31 rad, but most of that drop comes from not drifting or turning
away. A head held level along the commanded facing would score about 0.23 rad
under this target distribution; that figure is from a scratch simulation of
the sampler. The trained head turns only 0.06 rad from the pelvis on average.
The closed-loop render tells the same story. Its idle segments had sampled
targets spanning 26–60°, but waist yaw plus head pan moved over only 4°, 12°
and 12°. In the video the robot stands in place, with no fall, through all
three idle segments and walks the forward and right segments. Its torso and
head barely follow the gaze ray. It also holds its forearms raised in front of
its chest, both idle and walking; the prior keeps its arms down. Likely next
steps are to make gaze tracking matter more than stillness: a larger gaze
weight or wider kernel, scoring gaze relative to the pelvis, and checking that
the head-pan and waist-yaw tokens are reachable under the KL budget.

Final export (iteration 3814): native `policy_0003814.pt`, sha256
`3e010bb8…d80f`, ONNX `a31baca7…135d`. Export parity had 0 token mismatches
over 32 samples, with a maximum action difference of 3.3e-6. The 700-step
closed loop had 0 token mismatches and no fall. The 2250-step render of the
same export had no fall and a maximum action difference of 3.1e-6. Two of its
steps differed by a token between ONNX and native inference, consistent with
FSQ rounding near a bin edge. `checkpoints/latest.pt` holds iteration 3800,
because the final stop wrote only the numbered checkpoint.

The native checkpoints (`latest.pt`, `policy_0000500.pt` through
`policy_0003814.pt`), `resume.pt`, the ledgers, metrics, export reports, the
final bundle `exports/iter_0003814/`, the filtered log and the render with its
log are in `runs/rlft-gaze-s2noadv-23000-records/` on the orb of the joystick
RLFT thread. All 91 files were sha256-verified against the host
(`records.sha256`). They are not in Git. The video is
`.amp/in/artifacts/idle-gaze-after-it3814.mp4`. The video before training,
from the iteration-4 smoke checkpoint, is `idle-gaze-before-it4.mp4` in the
same directory.

## Idle gaze, second iteration (offline, 2026-11-11)

The owner asked to fix the first run's missing gaze, review rollout videos,
change the task and relaunch runs as needed, and keep going until a joystick
CoLA shows a good idle gaze. Miniverse stayed off (`--offline`).

Reward-only attempt (commit `c277725`, runs `rlft-gaze2-kl01` and
`rlft-gaze2-kl003`, KL weights 0.1 and 0.03). Gaze was scored in the pelvis
frame with a wider kernel, at twice the weight, plus an arm-posture penalty.
At iteration 400, both runs still had the prior's 0.63 rad off-centre look
error. A probe of the frozen decoder over idle standing histories showed the
cause. With any tokens, including tokens optimized for the joint, its
head-pan target stays within −0.08 to +0.15 rad. The corpus does contain neck
motion (see the spec's "Idle gaze extension" for the per-dataset check), but
standing clips turn the head only slightly, and the tracking reward sees the
head as one of 15 body orientations. Both runs were stopped at about iteration 555. Their small records
are in `runs/rlft-gaze2-*-records/`.

Neck-controlled attempt (commits `170d40f`, `204ff56` and `2ecde45`; spec
"Idle gaze extension"):

- The neck follows the gaze command through an exact pan/tilt solve, both in
  training and in the exported model. It accounts for the pelvis orientation
  and the waist yaw, roll and pitch joints. Over 300 random poses checked
  against MuJoCo forward kinematics, the largest pointing error was 1.4e-5°.
- The CoLA sees the neck at the pose its own neck action commanded, so the
  prior never sees neck angles absent from its corpus.
- The gaze command slews at 1.5 rad/s. The CoLA learns stillness, planted
  feet, arm posture and walking.

Two runs were launched at 05:31 UTC. Both had the same configuration except
the KL weight, and each ran on its own Vast RTX 4090 host.
At the iteration-700 video review, both stood still with their arms down and
their heads on the gaze ray. `rlft-gaze3-kl01` (KL 0.1) was kept: its KL was
1.1 against 2.1, and it walked forward at 1.00 m/s against 0.75 m/s in the
render. The eval differences were within noise. `rlft-gaze3-kl003` was
stopped at iteration 780. Its records, including the iteration-700 video,
are in `runs/rlft-gaze3-kl003-records/` (15 files, sha256-verified).

The kept run plateaued at the iteration-2000 check. Its last five
evaluations gained 0.8% in task reward over the five before. Velocity,
facing, off-centre look and idle pelvis speed improved by 0.015 m/s,
0.010 rad, 0.0003 rad and 0.006 m/s. After the iteration-2100 export
finished, the trainer received SIGINT and stopped at iteration 2110. The one
traceback in its log is that `KeyboardInterrupt`. Iterations averaged 8.0 s.
Every side evaluation preserved the training state, and there were no
export failures.

| Evaluation | Frozen prior + neck (iteration 0) | First gaze run, 3814 | Iteration 2100 |
| --- | --- | --- | --- |
| Task reward per step | 1.883 | 3.260* | 3.503 |
| Success rate | 0.047 | 0.633 | 0.727 |
| Survival over 8 s | 0.992 | 0.992 | 1.0 |
| Velocity error | 0.67 m/s | 0.34 m/s | 0.31 m/s |
| Facing error | 1.18 rad | 0.20 rad | 0.22 rad |
| Idle gaze error | 0.36 rad | 0.31 rad | 0.047 rad |
| Off-centre gaze error (world) | 0.33 rad | n/a | 0.028 rad |
| Idle arm offset | 1.44 rad | n/a | 0.62 rad |
| Idle pelvis speed | 0.27 m/s | 0.10 m/s | 0.086 m/s |
| Idle ankle speed | 0.51 m/s | 0.17 m/s | 0.15 m/s |
| KL to the base | 0 | 1.70 | 1.15 |

\* The first run's reward has different gaze terms; compare it only loosely.

Final export (iteration 2100): native `latest.pt`, sha256 `e2702730…7b17`,
ONNX `67ef9dd6…7b0b`. Export parity had 0 token mismatches over 32 samples,
with a maximum action difference of 3.6e-6. The 700-step closed loop had no
fall and one token mismatch. The 45 s render
(`.amp/in/artifacts/idle-gaze-final-it2100.mp4`) ran the exported controller
and ONNX model. It had no fall, and 5 of 2250 steps differed by a token, with
actions matching to 2.9e-6. During the three idle segments the pelvis moved
under 0.001 m/s, the head followed the gaze ray, and the neck plus waist yaw
spanned 0.49, 1.67 and 2.09 rad. The arms hang relaxed. Forward walking
reached 0.82 m/s against the 1.0 m/s command (0.97 m/s at iteration 1500),
and the 0.6 m/s sideways walk reached 0.58 m/s. Remaining limitations: the
torso stays square to the facing, so looking is head-only, and after walking
the robot stops with one foot ahead of the other.

The checkpoints (`latest.pt` = iteration 2100, `policy_0000500.pt` to
`policy_0002000.pt`), `resume.pt`, metrics, ledgers, export reports, the
final bundle `exports/iter_0002100/`, the filtered log and the render with
its log are in `runs/rlft-gaze3-kl01-records/`. All 69 files were
sha256-verified against the host. They are not in Git.

The final checkpoint is committed with Git LFS (owner request 2026-11-13) as
`models/joystick/joystick_gaze_s2noadv_23000_policy_0002100.pt` (sha256
`e2702730547b6ba6a9d8defaaf6cd5d0a375abfb6463a7080c95e0e5fa337b17`, next to
it in `.sha256`). It is a copy of `latest.pt`, trained at `2ecde45` on the
Stage 2 prior `stage2_w1024_noadv_policy_0023000.pt` (sha256 `6619dfc6…a811`),
and is self-contained: adapters, frozen prior and tracker, loadable with
`cola_run._policy_from_state`. Re-exported with the code merged onto upstream's
shared CoLA trainer, it matches the original export (parity 2.1e-6 on actions,
identical closed-loop segment velocities and look ranges over 700 steps).
Run `git lfs pull` after cloning to fetch it.

Hosts: Vast 60160865 ran 03:51–10:28 UTC at $0.48/h, about $3.2. Vast
60161232 ran 04:00–07:20 UTC at $0.51/h, about $1.7. A third rental,
60160870, refused SSH and was destroyed within minutes. The total was
about $5. All three hosts are destroyed.

## Speed experiments (2026-11-20)

The owner asked how to make joystick RLFT training much faster, using the
newest Stage 2 checkpoint rather than the committed 23000 prior.

- Prior: `stage2-full-4ds-20261120` numbered checkpoint 17000
  (`policy_0017000.pt`, sha256 `8481e0d1…1c56`). Width 1024, four-dataset
  union with bones-advanced, `bf16_linears`, fused attention, trained at
  `e5daaa4` on the CQ Stage 1 tracker. That run was still training, so this is
  not a plateaued prior.
- Code: `6489b43` plus the uncommitted throughput options below. Each run
  directory recorded its working-tree diff (`code.patch`). The `opt-*` runs
  predate `compile` and the CUDA graphs.
- Task: the idle-gaze joystick task with its default rewards, seed 1729
  unless noted (`seed=2`), and the usual evaluation (128 envs, 400 steps, seed
  99173, every 100 iterations).
- Hosts: Vast 61700574 (1 × RTX 4090, EPYC 7742, $0.37/h), 61700577 and
  61705246 (1 × RTX 5090 each, Ryzen 7800X3D, $0.49/h), and 61704494
  (4 × RTX 5090, EPYC 7742, $2.12/h), which ran four runs side by side, so its
  s/iteration figures are slower than on a dedicated GPU. Miniverse ran
  locally on each host (`miniverse serve`, tunnelled to orb portals). All four
  hosts are destroyed; small records (configs, metrics, ledgers, export
  reports, logs, sha256) are kept outside Git.

### Where the time went

Original code, RTX 5090 (61705246), 4096 envs × 32 steps: 5.11 s/iteration,
of which collection took 2.37 s and PPO 2.74 s. The breakdown:

- PPO: the teacher-forced logits are 64 % of it. The TF32 transformer Linears
  are the largest kernels.
- Collection: one step costs 28.5 ms of host time. Of that, 12.3 ms is the
  MJLab step and 10.0 ms is the Python forward-kinematics loop, about 700
  launches of tiny kernels. The policy pass, plus a second teacher-forced
  pass for the base logits, costs about 42 ms per step.

### Throughput options

All three are on by default for every CoLA task (`RlftCfg`, owner decision
2026-11-20). Stored configurations that predate them resume with them off
(`RlftCfg.stored_defaults`).

| Option | Change |
| --- | --- |
| `fused_base` | The rollout draws adapted tokens and evaluates the frozen base in the same key/value-cached pass: both share the first block, and later blocks run the adapted and base rows as one batch. PPO reuses the stored first-block output instead of recomputing it |
| `bf16_prior` | The frozen transformer and head Linears run from BF16 weight copies with FP32 accumulation and FP32 output, in rollout and PPO alike. The feed-forward hidden activation is BF16. LayerNorm, attention scores and values, residuals, embeddings, adapters, critic and decoder stay FP32. Export and parity checks build an FP32 policy (`__getstate__` drops the copies) |
| `compile` | `torch.compile` of PPO's teacher-forced logits and of the token statistics. The BF16 GEMM is a `torch.library` custom op, because Inductor cannot lower `addmm` with `out_dtype` |

These are always on:

- The CUDA policy step (sampling, base, statistics, decode) and the
  gaze-body kinematics are each replayed from a CUDA graph. Scratch probes
  found the graph outputs bitwise equal to eager execution after in-place
  adapter updates, and the kinematics bitwise equal too.
- The base log-probabilities are stored once instead of the base logits.
- The entropy's backward is skipped while `entropy_coefficient` is 0.

| Original code → change (5090, 4096 × 32) | s/iteration |
| --- | --- |
| `6489b43` | 5.11 |
| + `fused_base` | 4.61 |
| + `bf16_prior` | 3.77 |
| + CUDA graphs | 3.42 |
| + `compile` | 2.94 |

That is 1.74× per transition. On the 4090 (61700574) the same options gave
4.27 s/iteration, against 7.75 s for the original code.

Numerics: a scratch probe used real steering inputs with nonzero adapters.
Rollout-to-replay log-ratio noise was:

| Precision | Mean | Max |
| --- | --- | --- |
| TF32 | 9.6e-4 | 6.3e-3 |
| TF32 with `fused_base` | 2.2e-4 | 2.1e-3 |
| BF16 | 7.3e-3 | 3.9e-2 |
| BF16 with `fused_base` | 3.2e-3 | 3.0e-2 |
| BF16, compiled replay | 4.4e-3 | 4.0e-2 |

The compiled case's approximate update KL was 1.6e-5, against the 0.03
early stop. The actor-gradient error against FP32 was 0.7 % for TF32 and
2.3 % for BF16. Splitting the batch in half changes the gradient by about
200 %, so both errors are far below sampling noise.

### Optimization settings

Speed per iteration was only half the gain. Under the source recipe the
adapters moved slowly: `approx_update_kl` was about 0.002 and the clip
fraction about 1 %, against the 0.03 early-stop target. All runs below used
the throughput options. The reference used neither the options nor the
setting changes.

| Run | Changes from the source recipe | Wall s/iteration | Eval reward ≥ 2.75 | ≥ 3.0 | ≥ 3.5 | Last eval: reward, success, velocity error, facing error |
| --- | --- | --- | --- | --- | --- | --- |
| `ref-base` (4090, original code) | none | 7.98 | it 400, 53 min | – | – | it 500: 2.770, 0.469, 0.57 m/s, 0.21 rad |
| `opt-base` | none | 3.96* | it 400, 26 min | – | – | it 400: 2.750, 0.453, 0.57, 0.25 |
| `opt-lr3e-4` | actor LR 3e-4 | 3.92* | it 200 | it 300 | – | it 300: 3.010, 0.469, 0.51, 0.25 |
| `opt-lr1e-3` | actor LR 1e-3 | 3.97* | it 100 | it 200 | it 600, 39 min | it 600: 3.510, 0.656, 0.34, 0.24 |
| `fast-lr3e-3` | actor LR 3e-3 | 3.08 | it 100 | it 200 | it 600, 31 min | it 700: 3.532, 0.641, 0.33, 0.24 |
| **`fast-lr1e-3-r16`** | **actor LR 1e-3, 16-step rollouts, minibatch 2048** | **1.61** | **it 200, 5 min** | **it 300, 8 min** | **it 900, 24 min** | **it 1500: 3.548, 0.680, 0.31, 0.23** |
| `fast-lr1e-3-r16-s2` | same, seed 2 | 1.83* | it 100 | it 300 | – (3.49 at 800) | it 800: 3.493, 0.609, 0.35, 0.24 |
| `fast-lr3e-3-r16` | actor LR 3e-3, 16 steps, minibatch 2048 | 1.87* | it 100 | it 200 | – (3.50 at 800) | it 800: 3.495, 0.609, 0.34, 0.25 |
| `fast-lr3e-3-r16-s2` | same, seed 2 | 1.78* | it 100 | it 200 | stopped at 482 | it 400: 3.411, 0.516, 0.40, 0.29 |
| `fast-lr1e-3-r8` | actor LR 1e-3, 8 steps, minibatch 1024 | 1.35* | it 200 | it 300 | stopped at 484; 3.19 at 400 | |
| `opt-ep1` | 1 PPO epoch | 3.00* | – | – | stopped at 164 | |
| `fast-lr2e-3-r16-ep1` | actor LR 2e-3, 16 steps, 1 epoch | 1.33* | it 200 | – | stopped at 260 | it 200: 2.771, 0.438 |
| `opt-e2048`, `opt-lr1e-3-e2048` | 2048 envs (LR 1e-4 / 1e-3) | 1.98 / 2.62* | – / it 200 | – / it 300 | stopped at 522 / 448 | |

\* On the shared 4 × 5090 host or with more host contention; compare these
speeds only with each other.

Evaluation survival was at least 0.984 everywhere. After iteration 150, no
iteration had more than 0.05 % of its finished training episodes end in a
fall, counting only iterations with at least 50 episodes ending. Every one of
the 90 side evaluations preserved the training state. All 75 exports passed:
at most 1 of 32 parity samples differed by a token, actions differed by at
most 2.6e-5, and no 700-step native-MuJoCo closed loop fell. KL to the base settled at 1.2 for every
high-LR run. The source-recipe reference reached 0.57 by iteration 500.

At equal iterations, LR 1e-3 makes about 3× the progress of 1e-4. Its update
KL is about 0.005 and its clip fraction about 6 %, so it stays inside the
trust region. Halving the rollout to 16 steps halves the iteration time and
costs little per iteration. The update-KL early stop fired in only 4
iterations across all runs, all at LR ≥ 1e-3 (twice in the main run, at 1246
and 1250). Eight steps is too short for these
100–500-step commands. One epoch and 2048 envs were worse at matched wall
time. LR 3e-3 gets to 3.0 a little sooner, but it plateaus no higher than
1e-3, and its update KL (about 0.007) sits closer to the early stop.

Closed loop of the exported controller in native MuJoCo (`gpc-render-rlft`,
2250 steps). The table gives the mean (forward, left) body velocity over the
second half of each segment:

| Segment | `ref-base`, it 500 | `fast-lr1e-3-r16`, it 500 | `fast-lr1e-3-r16`, it 1500 |
| --- | --- | --- | --- |
| Walk forward 1.0 m/s | (0.00, 0.00) | (0.87, −0.04) | (0.89, −0.13) |
| Walk right 0.6 m/s | (0.00, 0.00) | (0.48, −0.09): walks forward instead | (−0.08, −0.65) |
| Idle look yaw range, 3 segments | 0.58, 1.61, 2.44 rad | 0.53, 1.69, 2.22 rad | 0.47, 1.62, 2.14 rad |
| Idle pelvis speed | 0.00 | 0.00 | 0.00 |

None fell. Token mismatches between ONNX and native inference occurred on
3, 2 and 1 of the 2250 steps. At iteration 500 the reference only stands and
looks. The fast run walks forward but not yet sideways, and by iteration
1500 it follows both commands.

Cost: the fast recipe runs at 2.14 s/iteration on the 4090 ($0.37/h) and
about 1.5 s on the 5090 ($0.49/h), roughly the same cost per iteration. The
5090 finishes sooner.

Decision (owner, 2026-11-20): `bf16_prior=true fused_base=true compile=true
actor_lr=1e-3 rollout_steps=16 minibatch_size=2048` is the default for the
joystick task and, from the same day, for crouch, Safe-Fall and get-down
(`RlftCfg`; their results are in each task's implementation document). Run
it on one 5090 and stop at plateau, about 1000 iterations or 25–30 minutes
for the joystick task. On these seeds that matches the plateau of the
earlier multi-hour runs. The
evaluation has 128 envs, so differences under about 0.05 in success rate
are noise.

Validation of the default: `gpc-train-rlft --prior …policy_0017000.pt
--run-dir runs/joy-default --iterations 1500` with no overrides, at `d3750e1`
plus the `ColaCfg` defaults, on one GPU of Vast 61714600 (4 × RTX 5090,
shared with three other runs). It ran at 1.71 s/iteration and was stopped
at iteration 878, after the iteration-800 checkpoint, to free the GPU:

| Eval iteration | Minutes | Reward | Success | Velocity error | Facing error |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 1.893 | 0.06 | 0.69 m/s | 1.37 rad |
| 100 | 2.9 | 2.771 | 0.44 | 0.56 m/s | 0.26 rad |
| 200 | 6.0 | 3.001 | 0.48 | 0.51 m/s | 0.27 rad |
| 500 | 15.0 | 3.414 | 0.59 | 0.40 m/s | 0.30 rad |
| 800 | 24.0 | 3.494 | 0.62 | 0.35 m/s | 0.24 rad |

That reproduces `fast-lr1e-3-r16`. Survival was 1.0 at every evaluation,
which also preserved the training state every time. Exports 100–800 were
published, with at most 1 of 32 parity samples differing by a token, and no
closed loop fell. The training reward dips for one iteration every 62.5
iterations, the 1000-step episode length over 16-step rollouts: almost no
episode ends early, so the environments time out together and restart from
standing. The dip is not an instability.

Not verified:

- Training past 1500 iterations.
- The recipe on the committed 23000 prior.

## Floor starts and upright reward (2026-11-21)

Owner request: make the joystick CoLA get up from the floor reliably, also
with the stick idle. Options and contract: spec "Floor starts and upright
reward (proposed)". Code: commit `bda539c` (options off by default).

| Item | Value |
| --- | --- |
| Prior | `stage2-full-4ds-20261120` checkpoint 26000 (`run/cq-4ds-prior-cbcb`, sha256 `7cd923c0…bbc4bb`) |
| Motion archive | `gpc-prepare-motions --datasets bones-15h-basic bones-advanced bones-floor g1-getups`; floor pool 200,000 frames, pelvis height p10/p50/p90 0.12/0.20/0.43 m |
| Host | Vast 61870815, 1 × RTX 5090, $0.72/h; 1.57 s/iteration (unchanged by the options) |
| Command | `gpc-train-rlft --prior …policy_0026000.pt --motions /root/data/motions --run-dir runs/joystick-upright-cq4ds-26000 --iterations 2000 --set floor_start_fraction=0.25 upright_weight=1.0`, seed 1729 |
| Control | `joystick-cola-cq4ds-4c49` checkpoint 1200 (same prior, seed and recipe, options off), evaluated on the same seeded floor starts with a scratch script |
| Storage | HF `dollhouserobotics/dollhouse-g1-gpc` branch `run/joystick-upright-cq4ds-07d7`, checkpoints 500/1000/1500, latest 1500 (payload `b6c27e2d…`), renders under `evaluation/`; its export replaced `cola-joystick/export/` on `main` (commit `6a822d96…`, 2026-11-22) |
| Robot | Deployed to g1-2 as release `dollhouse-runtime-7db370c783-cola26k-up1500-jetson-r36.4` (TensorRT fp32 matched ONNX on 200/200 token rows, 8.67 ms p50); not yet tested on hardware at the time of writing |

Stopped with SIGINT at iteration 1500 after the plateau rule held (1200–1400:
reward within 0.6%, success within 0.03, get-up rate within 0.01).

| Evaluation (128 envs, seed 99173) | Frozen prior | Control, 1200 | Upright, 700 | Upright, 1500 |
| --- | --- | --- | --- | --- |
| Get-up rate, fallen start, held stop, 8 s | 0.09 | 0.25 | 0.99 | 1.00 |
| Time to first upright | 2.6 s | 2.4 s | 1.3 s | 1.08 s |
| Standing success rate | 0.07 | 0.65 | 0.60 | 0.69 |
| Velocity error | 0.78 m/s | 0.33 m/s | 0.39 m/s | 0.33 m/s |
| Survival | 0.99 | 1.0 | 1.0 | 1.0 |

The task reward is not comparable between the runs (the upright term adds
about 1 per step). Every evaluation preserved the training state; export 1500
matched native inference on 32 of 32 parity samples.

Native MuJoCo, the bundle's own controller with the stick idle, five named
floor poses from the pool (scratch `render_floor.py`): the control stays down
from all five; checkpoint 1500 is upright after 1.18 s (on back), 1.5 s (face
down), 1.28 s (on side), 1.04 s (sitting) and 0.76 s (kneeling) and stays
standing (pelvis 0.78 m). The on-back get-up sits up, tucks the feet and rises
from a deep squat; face down it pushes up on the hands. The standing closed
loop (`gpc-render-rlft`) walks 0.99 m/s at a 1.0 m/s command and 0.52 m/s at a
0.6 m/s sideways command with no fall, 2 of 2250 steps with a token mismatch.

Actuator saturation over the last 100 iterations: 0.06% of actuator steps
(control 0.04%); 0.03% in both standing evaluations.

Not verified:

- Saturation, joint torques and impact forces during the get-ups themselves
  (the training figure averages over all environments); hardware safety of
  the fast get-ups.
- Get-up from states outside the motion archive (for example a Safe-Fall
  landing) and on non-flat ground.
- Floor starts in the Miniverse demo controller (it starts standing).
- Resuming from the uploaded checkpoints.

## No state estimation (2026-11-22)

Decision and contract: spec, "No state estimation in CoLA inputs". Audit of
every CoLA policy input at gpc-mjlab `b7628b3`:

- Frozen prior and tracker: the Stage 1 actor frame (joint positions and
  velocities, gyro, gravity, previous action). No state estimation.
- Joystick: the command (velocity, facing, gaze) and the past-command input.
  No state estimation.
- Crouch: a constant task input. No state estimation.
- Safe-Fall and get-down: the task frame held torso, pelvis and head heights
  and pelvis linear velocity. Changed in `8d29b26`; see
  `safe-fall-implementation.md` and `get-down-implementation.md`, "Run without
  state-estimated inputs".

Validation (scratch probe, not committed): build each export graph, feed a
random `robot_state`, then shift base position by (3.1, −2.4, −0.6) m and
base linear velocity by (1.3, −0.9, 0.7) m/s, and compare all outputs
bitwise; a 0.5 rad/s gyro shift is the control that must change them.

| Graph | `b7628b3` invariant | `8d29b26` invariant | Gyro changes output |
| --- | --- | --- | --- |
| Joystick | yes | yes | yes |
| Crouch | yes | yes | yes |
| Safe-Fall / get-down (random adapters) | no | yes | yes |
| Trained Safe-Fall 1000, get-down 700 | — | yes | yes |
