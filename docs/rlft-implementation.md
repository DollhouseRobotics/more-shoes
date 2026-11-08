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

  `torch.compile` was tried and not adopted: the compiled rollout step was
  slower (80 vs 55 ms) and the compiled PPO step (44 vs 58 ms) would put
  rollout and replay log-probabilities on different numeric paths.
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
