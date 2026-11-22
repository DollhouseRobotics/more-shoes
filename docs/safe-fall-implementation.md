# Safe-Fall CoLA RLFT implementation record

This file records how `src/gpc_mjlab` implements the Robo-GPC Safe-Fall
task on the frozen Stage 2 prior (spec, "Safe-Fall CoLA RLFT"), the choices
the paper leaves open, and the validation evidence. Paper values come from
Robo-GPC Section 3.5, Section 4.4 and Appendix A.4 (Table 4); adapter and
PPO settings are the joystick RLFT settings
([rlft-implementation.md](rlft-implementation.md)) unless stated.

## Package map

| Module | Responsibility |
| --- | --- |
| `tasks/safe_fall/mdp.py` | Task frame, Table 4 reward, lying gate, impact ramp, start rotation and pushes, `SafeFallStarts` reset term |
| `tasks/safe_fall/safe_fall_env_cfg.py` | MJLab env: tracking scene/robot/actuation/randomization, `start` reset event, per-substep floor contact sensor on every body |
| `tasks/safe_fall/rl/safe_fall_cfg.py` | `SafeFallCfg`: paper values and our choices on top of the shared `RlftCfg` |
| `tasks/safe_fall/rl/safe_fall_env.py` | `SafeFallEnv`: Stage 1 sensing/history, five-frame task input, reward, terminations, timeout, diagnostics |
| `tasks/safe_fall/rl/safe_fall.py` | `SafeFallTrainer` (subclass of the joystick `ColaTrainer`): start sources, impact ramp, push evaluation with base-prior and damping baselines |
| `tasks/safe_fall/rl/joystick_starts.py` | Joystick-rollout start bank from a trained joystick CoLA checkpoint |
| `tasks/safe_fall/rl/safe_fall_run.py`, `safe_fall_export.py`, `miniverse_safe_fall_policy.py` | Run directory and Miniverse run (subclass of `ColaRun`), fused ONNX step with in-graph task frame, bundle with start/push/controller switchers, parity and native-MuJoCo closed-loop checks |
| `scripts/collect_safe_fall_starts.py`, `scripts/train_safe_fall.py` | Thin CLIs |

The shared CoLA pieces gained small hooks rather than copies: `ColaPolicy`
takes the FiLM task-input width, `ColaTrainer` builds its environments with
`make_env` and reads `task_dim` and `privileged_dim`, `ColaRun` takes its
trainer, source bundle, export function, naming and printed keys from
overridable attributes, `RlftCfg` holds the adapter/PPO/run fields that
`ColaCfg` and `SafeFallCfg` extend, and `write_start_state` is the Stage 1
perturbed-start writer factored out of `MotionCommand`.

## Paper settings used

| Setting | Value |
| --- | --- |
| Frozen policy | Stage 2 prior and decoder, never modified; CoLA adapters only |
| KL | 0.05 times KL(adapted ‖ unconditioned prior) in the rollout reward |
| Starts | Random time in the motion archive with root pose, velocity and joint perturbations; for 50% of resets, a state recorded during joystick-steering rollouts (standing, moving, disturbed). The archive supplies starts only |
| Envs | 4096 parallel environments on the full motion dataset (the prior's corpus) |
| Adapter input | Five past frames of torso orientation; torso, pelvis and head heights; pelvis linear velocity; torso angular velocity |
| Reward | Table 4: horizontal 0.5, low torso 1.5 (to 0.12 m), pose precision 0.5, stillness 0.5, arms down 0.3, whole-body impact 0.007 above 327 N, torso impact 0.014 above 150 N, wrist impact 0.014 above 100 N, action rate 0.1, joint limits 10.0; impact weights rise from 0.0002, 0.0004 and 0.0004 |
| Evaluation | Pre-fall state, push of 0.6 or 1.0 m/s forward, backward, left or right (or none), then the controller is switched on; peak floor contact force against G1 damping mode |

## Engineering choices

### Task input and critic

- Task frame (6, since 2026-11-22): gravity in the torso frame for
  orientation (yaw-free) and torso angular velocity in the torso frame, both
  from the IMU and joint encoders through the shared forward kinematics, from
  the clean simulator state without sensor noise. The five newest frames
  (current and four before) are the 30-D FiLM input; reset pads with the
  first frame. Until 2026-11-22 the frame was 12-D (60-D input) and also held
  the torso, pelvis and head heights and the pelvis linear velocity in the
  heading frame, which need state estimation on the robot; checkpoints with
  that input are refused when loaded.
- The frozen prior input is the noisy Stage 1 frame with calibration bias, as
  in joystick RLFT.
- Critic: prior-normalized clean frame, the task input, and the episode
  clock, torso forward-z, pelvis uprightness, and (privileged, since
  2026-11-22) the torso, pelvis and head heights and the heading-frame pelvis
  linear velocity.

### Reward forms

Table 4 names each term and its weight, and the paper gives no kernels.
"Torso" is `torso_link` (its origin is about 0.80 m when standing and
0.06 to 0.08 m lying flat).

| Term | Form |
| --- | --- |
| Horizontal | `|x_z|`, the world-z component of the torso chest axis (1 face up or face down) |
| Low torso | `max(1 - max(h - 0.12, 0) / (0.8 - 0.12), 0)`: linear from the standing torso height. An `exp(-max(h - 0.12, 0) / 0.15)` kernel was dropped before training because it gave 0.016 of the 1.5 weight at standing height, too flat to pull the robot down |
| Pose precision | `exp(-(max(h - 0.12, 0) / 0.04)^2 - ((1 - |x_z|) / 0.1)^2)` |
| Lying gate | `h < 0.2` and `|x_z| > 0.8` |
| Stillness | gate × `exp(-(|v_pelvis| / 0.3)^2 - (|ω_torso| / 1.0)^2)` |
| Arms down | gate × mean over hands of `exp(-(max(d - 0.3, 0) / 0.1)^2)`, `d` the wrist-hand to torso distance |
| Impacts | weight × sum of `max(F - threshold, 0)` over the selected bodies, `F` each body's net floor force, largest of the four physics substeps. Whole body: all bodies; torso: `torso_link`; wrist: both `wrist_roll` and `wrist_hand` links. Off on the first step after a reset |
| Action rate | L2 norm of the physical joint-target change (as joystick RLFT) |
| Joint limits | Sum of soft-limit violations (MJLab 0.9 soft limits) |
| Impact ramp | Linear from the initial to the final weights over the first 500 iterations |

### Starts, episodes and evaluation

- Archive starts: uniform one-second bin, uniform frame within it, Stage 1
  reset perturbations (root ±0.05 m xy, ±0.01 m z, ±0.1 rad roll/pitch,
  ±0.2 rad yaw; Stage 1 velocity ranges; ±0.1 rad joints, clamped).
- Joystick starts: `gpc-collect-safe-fall-starts` runs the latest joystick
  CoLA (run `rlft-cola-s2noadv-23000`, checkpoint 2500) in the MJLab
  steering environment with its training commands, stop probability raised
  to 0.25, Stage 1 randomization and random planar pushes (probability 0.01
  per step, 0.2 to 1.0 m/s). Every 25 steps it keeps robots that have not
  fallen (pelvis above 0.45 m, uprightness above 0.6), at least 0.5 s into
  their episode. Labels: `disturbed` within 1 s after a push, else `standing`
  when command and pelvis are near rest, else `moving`. Training draws a
  uniform bank state at a uniform heading.
- Episodes: 5 s, bootstrapped timeout; termination only for a joint 1 rad
  beyond its range or a diverged simulation. No fall termination.
- Staggered clocks: after the training environment resets every env (start
  and resume), each env's episode clock is set uniformly in [0, 250) steps
  from the start RNG, so its first episode is shortened. Without this,
  nearly every episode ends at the timeout and all 4096 envs reset in the
  same step (run A below). The impact mask follows a per-env "no step since
  reset" flag rather than the clock.
- Evaluation: separate 144-env environment, 16 pre-fall (standing or
  moving) bank states paired across the 9 push conditions, Stage 1 physical
  randomization, 5 s. It reports the mean per-trial peak floor force (vector
  sum over bodies, largest substep), peak body, torso and wrist forces, and
  the lying rate, torso height and pelvis speed over the last second. At
  iteration 0 it also scores the frozen prior and damping mode (position
  gains zeroed, the randomized damping kept) with the same seeds. Training
  environment, RNG streams and parameters are fingerprinted around every
  evaluation (`preservation.jsonl`).

### Checkpoints and Miniverse

- Checkpoints, resume, export workers, ledgers and publication are the
  joystick RLFT ones. The run binding also pins the joystick-start bank and
  the motion-archive manifest.
- Bundle: one fused `policy` model (state, history, previous action, reset,
  four uniforms, four past task frames → targets and the task history) with
  the task frame computed in the graph. Switchers: `start` (named bank
  states: standing, walking forward, backward, sideways, just pushed),
  `push` (the nine evaluation conditions, added to the start's pelvis
  velocity) and `controller` (safe fall, or an approximate damping mode that
  holds each joint at its current position every step).
- Each export is parity-checked on 32 random inputs and run in native MuJoCo
  through the bundle's own `policy.py` from the standing start (no push,
  1.0 m/s forward and backward, both controllers). It records the peak floor
  force over physics substeps, the settled torso height and token agreement
  with the training-code path.

## Validation evidence

Hardware: Vast 59753429 (offer 59583706): 1 × RTX 4090, 96 cores, 251 GB
RAM, about 870/900 Mb/s, $0.426/h, the cheapest verified 4090/5090 with
≥500/200 Mb/s and reliability above 0.98 that started (the cheaper offer
54464707 never left `loading` and was destroyed). Driver 580.142, CUDA 13.0
image `nvidia/cuda:13.0.1-devel-ubuntu24.04`, torch from `uv.lock`. Code at
local commit "Add Safe-Fall CoLA RLFT on the frozen Stage 2 prior" (not pushed).

| Input | Identity |
| --- | --- |
| Stage 2 prior | `stage2-w1024-noadv` `policy_0023000.pt`, sha256 `6619dfc6…a811`, prior digest `fc046db098852438`, decoder (Stage 1.5 checkpoint 3000) digest `1c19ed013153ff92` |
| Joystick CoLA | `rlft-cola-s2noadv-23000` `policy_0002500.pt`, sha256 `33c153f4…a98eb` (Miniverse `tck_20a3ae07db9e49099e8308548e32941e`) |
| Motion archive | `gpc-prepare-motions --datasets bones-15h-basic bones-floor g1-getups g1-crawl`: 11,257 clips, 31.47 h, `clipsSha256` `ac56b2b4…04cb` (identical to the Stage 2 no-adv corpus); qpos/qvel hashes differ from that host's preparation (`bcc3cbc3…` vs `a76fc357…`), consistent with floating-point differences when the same clips are resampled on another host; `manifest.json` sha256 `c128436f…2613` |
| Joystick start bank | `gpc-collect-safe-fall-starts --cola …policy_0002500.pt --out /root/data/safe_fall_starts.pt` (4096 envs, 1500 steps, seed 31337): 236,757 states (26,335 standing, 118,149 moving, 92,273 disturbed) from 61,543 pushes with 75 episode terminations; sha256 `1be648f4…a628` |

| Check | Result |
| --- | --- |
| Steering refactor (A/B, 1024 envs, 3 iterations, scratch script) | New tree twice vs pre-refactor tree once: iteration-1 task reward 1.4774 / 1.4734 vs 1.4768, base evaluation reward 1.385 / 1.369 vs 1.346, the same resume-state keys and command RNG. Runs differ from one another by about as much as from the old tree (GPU simulation is not bitwise deterministic), so no systematic change |
| Export, CPU, random nonzero adapters | 32 parity samples: 0 token mismatches, targets 1.5e-6, task history 3e-8; ONNX op set inside the Miniverse allowlist (an in-place unit-vector write that exported as `ScatterND` was removed); `miniverse bundle validate` clean |
| Native-MuJoCo closed loop through the bundle's `policy.py` | Token agreement with the training-code path on 299 of 300 safe-fall steps (one CDF-boundary flip), action difference ≤ 2.2e-6. Damping-mode drops from the standing start: 5.6 to 5.9 kN peak floor force |
| Probe (1024 envs, no Miniverse) | Floor sensor resolves 32 bodies; start sources 50.6% joystick; first-step floor-force transient from written archive starts mean 396 N, p95 1054 N, max 2335 N (joystick starts p95 805 N), which motivated masking the impact terms on that step |
| Smoke run and resume | `runs/safe-fall-smoke` (1024 envs, intervals 5, impact ramp 10), Miniverse `trn_dc667077f7524eaba883244da913d551`: checkpoints 5, 10 ready; resumed at 10 into the same run, checkpoint 15 ready (`tck_1ce655bd9f324c4ebbbef588b9de2271`); training state preserved at 0, 5, 10 and 15; critic explained variance 0.97 by iteration 10; peak constraint rows 141 of 512; export parity 0.0 and closed-loop token mismatches 0 on checkpoint 5. Run marked `completed` with all 24 samples acknowledged |
| Miniverse controls (`gpc-check-miniverse-safe-fall`, smoke checkpoint 10) | Both sessions passed in Miniverse's own sandbox and applied the commands. Safe fall (barely trained): stays standing, torso 0.83 m, peak floor force 495 N. Damping from the same start: collapses to torso 0.18 m, peak 1.10 kN |

Miniverse tests cannot restart an episode, so the check runs the default
start (standing, no push) and switches the controller at the first step;
the push and start switchers are exercised in the viewer and by the
native-MuJoCo closed-loop check. The bundle's damping mode only approximates
G1 damping (it holds each joint at its position from the last policy step);
the training evaluation's damping baseline zeroes the position gains.

## Run A: synchronized episodes (launched 2026-11-08, stopped at 1050)

| Item | Value |
| --- | --- |
| Host | Vast 59753429, as above |
| Miniverse | Run `trn_70addec2c4d14087a80e9326b43380c2`, source revision `brv_a45d0cae623841a49af3e567d5e3f0af` |
| Budget | At most 2000 iterations (262 M transitions), about 4.5 h at 8.1 s per iteration; stop early at a plateau: from iteration 1000, the mean of the last five evaluations against the five before gains under 1% in task reward and under 0.01 in settled lying rate, and the peak floor force falls by under 0.02 kN |

```bash
gpc-train-safe-fall --prior /root/priors/stage2_w1024_noadv_policy_0023000.pt \
  --motions /root/data/motions --starts /root/data/safe_fall_starts.pt \
  --run-dir runs/safe-fall-s2noadv-23000[-b] --iterations 2000 --device cuda:0
```

Iteration-0 baselines (144 seeded push trials):

| Controller | Peak floor force | Peak torso force | Peak wrist force | Settled lying rate | Settled torso height | Task reward per step |
| --- | --- | --- | --- | --- | --- | --- |
| Frozen prior | 1.33 kN | 0.004 kN | 0.007 kN | 0.0 | 0.80 m | -0.21 |
| Damping mode | 3.51 kN | 1.97 kN | 0.52 kN | 0.84 | 0.10 m | -0.75 |

The frozen prior recovers from every push and stays standing; damping mode
falls, mostly flat (the largest forces come from backward pushes, 4.1 kN at
1.0 m/s in the probe).

Every evaluation preserved the training state. All ten published checkpoints
(100 to 1000) are ready, and no export or publish failed. One metric flush at
iteration 430 failed on a socket read and was retried from the spool.

| Evaluation | Iteration 0 (prior) | 100 | 400 | 700 | 1000 |
| --- | --- | --- | --- | --- | --- |
| Peak floor force | 1.33 kN | 2.61 kN | 2.24 kN | 2.13 kN | 1.99 kN |
| Peak torso force | 0.004 kN | 1.29 kN | 0.22 kN | 0.16 kN | 0.16 kN |
| Settled lying rate | 0.0 | 0.96 | 1.0 | 1.0 | 0.99 |
| Settled torso height | 0.80 m | 0.060 m | 0.054 m | 0.055 m | 0.055 m |
| Task reward per step | -0.21 | 1.59 | 2.43 | 2.53 | 2.56 |
| KL to the base | 0 | 0.79 | 1.12 | 1.30 | 1.41 |

Training-rollout KL to the base spiked every 7 to 8 iterations (from about
0.25 to 3 to 4). The cause: episodes almost never end before the 5 s
timeout, and all envs started together, so `episodes/finished` was 4096 in
one iteration out of every 7 or 8 and 0 in the others (iterations 901 to
925: 0, 0, 0, 0, 0, 0, 4096, 0, …). Each PPO batch therefore saw either only
descents or only lying still. The owner chose to stop and relaunch with
staggered clocks. The trainer received SIGINT at iteration 1050 with no
pending exports or publishes; all 1073 metric samples were acknowledged and
the run was marked `stopped`. The final checkpoint is 1000,
`tck_7b72665fd35a401a85885d4118ba40cc` (revision
`brv_eca5cf3aab0848bbb305c8b20130c944`). Its native checkpoints, resume
state, ledgers, metrics and log are in `runs/safe-fall-s2noadv-23000-records/`
on the orb of this thread (not in Git).

Stagger probe (scratch script, 4096 envs, 12 iterations from the frozen
prior): clocks spread over 0 to 249 steps after start;
`episodes/finished` 498 to 555 per iteration (expected 4096 × 32 / 250 =
524); zero impact penalty on the first step after reset even with a 3.0 kN
written-start transient; resume restores the same staggered clocks.

## Run B: staggered episodes (launched 2026-11-08, completed 2000 iterations)

Same host, inputs, configuration and budget as run A, with the staggered
clocks. Run directory `runs/safe-fall-s2noadv-23000-b`, Miniverse run
`trn_6ebf2bf01a7948c3acfa07987d44990b` (source revision
`brv_b83d79260d3c41a0a0958c3fc8549907`).

Frozen-prior baseline at iteration 0: peak floor force 1.31 kN, settled
torso height 0.81 m, task reward -0.22 per step, training state preserved
(run A: 1.33 kN, 0.80 m, -0.21). `episodes/finished` over the first seven
iterations: 543, 534, 498, 532, 514, 501, 539. Iterations take 10.1 s
instead of 8.0 s, since partial resets now happen in every rollout step
rather than once every 7 to 8 iterations; 2000 iterations take about 5.6 h.

The run completed all 2000 iterations in 5.8 h (10.1 s per iteration) and
exited cleanly. The plateau rule first held at the final evaluation: the
mean of evaluations 1600 to 2000, against 1100 to 1500, gained 0.013 in task
reward and nothing in lying rate, and the peak floor force fell by only
0.017 kN. `episodes/finished` stayed between 474 and 574 in every
iteration. Over iterations 500 to 1000, training-rollout KL to the base had
a median of 1.34 and a maximum of 1.44 (run A: median 0.41, spikes up to
4.7). Every evaluation preserved the training state.

| Evaluation | Iteration 0 (prior) | Damping | 100 | 400 | 700 | 1000 | 1500 | 2000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Peak floor force | 1.31 kN | 3.51 kN | 2.68 kN | 2.25 kN | 1.96 kN | 1.98 kN | 1.81 kN | 1.82 kN |
| Peak torso force | — | 1.97 kN | 1.24 kN | 0.20 kN | 0.14 kN | 0.18 kN | 0.14 kN | 0.14 kN |
| Settled lying rate | 0.0 | 0.84 | 0.94 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Settled torso height | 0.81 m | 0.10 m | 0.059 m | 0.054 m | 0.054 m | 0.053 m | 0.053 m | 0.053 m |
| Task reward per step | -0.22 | -0.75 | 1.62 | 2.51 | 2.58 | 2.62 | 2.64 | 2.65 |
| KL to the base | 0 | — | 0.78 | 1.23 | 1.44 | 1.47 | 1.53 | 1.48 |
| Run A at the same iteration: peak floor force | 1.33 kN | — | 2.61 kN | 2.24 kN | 2.13 kN | 1.99 kN | — | — |
| Run A: task reward per step | -0.21 | — | 1.59 | 2.43 | 2.53 | 2.56 | — | — |

Against damping mode, the final policy lowers the aggregate peak floor force
by 48% (3.51 to 1.82 kN) and the peak torso force by 93% (1.97 to 0.14 kN),
and it settles lying in every trial (damping: 84%). The frozen prior's
1.31 kN is lower because it does not fall. Run B has the higher reward at
all four evaluations it shares with run A, by 0.03 to 0.08. Its floor force
is lower at 700 and 1000, by 0.17 and 0.01 kN, and higher at 100 and 400,
by 0.07 and 0.01 kN.

Native-MuJoCo closed-loop check from the export at each push (start 0,
4 s, ONNX against native policy, zero token mismatches):

| Push | Safe fall, run B 2000 | Safe fall, run A 1000 | Damping (approximate) |
| --- | --- | --- | --- |
| None (stand) | 1.49 kN | 1.41 kN | — |
| Forward 1.0 m/s | 1.30 kN | 1.68 kN | 4.95 kN |
| Backward 1.0 m/s | 1.84 kN | 2.92 kN | 5.28 kN |

Every rollout settles with the torso at 0.052 m. Export parity at 2000:
largest action difference 3.0e-6, no token or FSQ-code mismatches over
32 samples. ONNX step latency is 26 ms.

All 20 checkpoints (100 to 2000) are published `ready`. Eight publishes
(steps 300, 500, 600, 700, 900, 1200, 1500 and 1800) timed out on a read
and succeeded on the second attempt. The checkpoints at 500-step intervals
are listed here; `checkpoints.json` in the records has all 20.

| Step | Checkpoint | Revision |
| --- | --- | --- |
| 500 | `tck_ec3c370615b140058ba0242cd5bad91f` | `brv_876ab509e1dc4455900b79c13d7b2a6e` |
| 1000 | `tck_00e33f5db98b43e889b5b0b6dbce7c19` | `brv_17929e8b95c843cc95393e5958636f1a` |
| 1500 | `tck_ce1edf1410784f348aa717608862db15` | `brv_56182a5f373440eab387e44719ab2de0` |
| 2000 | `tck_fa409c71667a43db8243f018242f9434` | `brv_f7db1c489e7c4a3d82ca27f09af08db7` |

`gpc-check-miniverse-safe-fall` ran on the final revision
(`training-trn_6ebf2bf01a7948c3acfa07987d44990b@brv_f7db1c489e7c4a3d82ca27f09af08db7`,
bundle digest `151fd5ab…`). Both sessions passed in Miniverse's sandbox on
the first attempt. The safe-fall controller lowers the robot from the
default standing start to a settled torso height of 0.052 m, with a peak
contact force of 855 N. Damping from the same start collapses to 0.18 m,
with a peak of 1.10 kN.

Metric telemetry is incomplete. From iteration 1244, every flush failed
server-side with `HTTP 400: RRD query exceeded time limit` (128
failures). Before that there were four isolated failures, each retried
successfully. Miniverse acknowledged samples through sequence 1259
(iteration 1244) of 2042. Retries after the trainer exited, from the host
and from the orb, failed the same way. The unacknowledged samples are in the
SDK spool, which is copied with its journal to the orb of this thread at
`runs/safe-fall-s2noadv-23000-b/miniverse-spool` (sha256 list in
`runs/safe-fall-s2noadv-23000-b/spool.sha256`). The Miniverse run is
therefore still `running` and not yet marked `completed`. `metrics.jsonl`
holds every sample locally.

Records are in `runs/safe-fall-s2noadv-23000-b-records/` on the orb of this
thread (not in Git), verified against the host's sha256: config, Miniverse
ledgers, metrics, preservation log, resume state, native checkpoints
(500 to 2000 and latest), export reports, the Miniverse check report and
the gzipped log. The inputs are in `runs/safe-fall-inputs/`: the start bank
(`safe_fall_starts.pt`, sha256 `1be648f4…`, and its JSON) and the motion
manifest. Vast instance 59753429 is destroyed. It ran 9.55 h at $0.426/h
for setup, smoke run, run A and run B, about $4.07 in compute. Run B alone
used about 5.8 h, roughly $2.47.

Checkpoint 2000's native checkpoint (`policy_0002000.pt`, sha256
`d32a1d0a01c1ce6aa0c6466d03050acf7122a56f4af663a315ebd7bd79957019`, with
the adapters, frozen prior and tracker; Miniverse
`tck_fa409c71667a43db8243f018242f9434`) is committed with Git LFS at
`models/safe-fall/safe_fall_policy_0002000.pt` (owner request 2026-11-15;
sha256 also in the `.sha256` next to it), loadable with
`safe_fall_run.policy_from_state`. Run `git lfs pull` after cloning to fetch
it.

## Speed experiments (2026-11-20)

The fast CoLA recipe, now the `RlftCfg` default (spec "Fast CoLA recipe";
[rlft-implementation.md](rlft-implementation.md), "Speed experiments"),
against the source recipe on the same prior and code.

| Item | Value |
| --- | --- |
| Prior | `stage2-full-4ds-20261120` checkpoint 17000 (`policy_0017000.pt`, sha256 `8481e0d1…1c56`) |
| Code | `d3750e1`; the full-batch body kinematics in `inputs` and `step` replay a CUDA graph in every configuration (bitwise equal to eager on simulator states) |
| Starts | New bank from the fast joystick run on the same prior (`joy-default` checkpoint 500, sha256 `dc4092d5…3098`): `gpc-collect-safe-fall-starts` defaults (4096 envs, 1500 steps, seed 31337), 237,515 states (46,586 standing, 98,328 moving, 92,601 disturbed), 2 terminations, sha256 `6f29019b…e6d7`. Motion archive: the Stage 2 host's prepared archive (24,467 clips) |
| Host | Vast 61714600, 4 × RTX 5090, EPYC 7742, $2.12/h, one run per GPU |
| Command | `gpc-train-safe-fall --prior …policy_0017000.pt --motions /root/data/motions --starts /root/data/safe_fall_starts.pt --run-dir runs/<run> --iterations 2000 --set …`, seed 1729 |

| Run | Settings | s/iteration | Settled lying 1.0 | Last evaluation: reward, torso height, peak floor / torso / wrist force |
| --- | --- | --- | --- | --- |
| `sf-base` | source recipe, options off | 6.63 | it 200, 22 min | it 500 (56 min): 2.402, 0.122 m, 1.23 / 0 / 0.55 kN |
| `sf-opt` | source recipe, options on | 4.77 | it 200, 16 min | it 200 (16 min): 2.112, 0.121 m, 1.35 / 0 / 0.69 kN |
| `sf-fast` | fast recipe | 2.48 | it 100, 4 min | it 800 (34 min): 2.616, 0.068 m, 2.00 / 0.07 / 0.14 kN |

`sf-fast` evaluations, by iteration: reward 2.18 (100), 2.53 (200), 2.57
(300), 2.60 (400), 2.61 (500–700), 2.62 (800); peak floor force 1.88, 2.19,
2.12, 2.07, 2.00, 1.95, 2.05, 2.00 kN. It had plateaued by iteration 500,
about 21 minutes. `sf-base` gained 1% between 400 and 500.

The throughput options alone are 1.39× faster per iteration, and `sf-opt`
follows `sf-base` (iteration 100: reward 1.39 / 1.47, torso 0.145 / 0.129 m,
wrist force 0.66 / 0.66 kN). The fast recipe settles in a different pose:
lower, with less wrist impact and a higher peak floor force. It scores
higher on the task reward and is close to run B (2.65, 0.053 m, 1.82 kN)
reached here in 25 minutes instead of 5.8 h. The source recipe on this
prior lies higher, with a peak floor force near the frozen prior's 1.23 kN
and wrist impacts of 0.55–0.69 kN. Which pose is safer for the hardware
needs renders and is not settled by these numbers; one seed per recipe.

Every evaluation preserved the training state (6, 3 and 9). Every export was
published (sf-base 100–500, sf-opt 100, sf-fast 100–800); at most 1 of 32
parity samples differed by a token, and every native-MuJoCo closed-loop
Safe-Fall rollout ended lying. The runs were stopped with SIGINT.

## Run without state-estimated inputs (2026-11-22)

Retrained with the 30-D proprioceptive task input (see "Task input and
critic") because the Get-down CoLA, which shares the task frame, had to drop
state estimation (spec, "No state estimation in CoLA inputs").

| Item | Value |
| --- | --- |
| Code | gpc-mjlab `8d29b26` (task frame change) on top of `aaf9166` |
| Prior | Stage 2 `run/cq-4ds-prior-cbcb` checkpoint 26000 (payload `57bec56e…`) |
| Starts | `gpc-collect-safe-fall-starts` defaults from the upright joystick CoLA checkpoint 1500 (`run/joystick-upright-cq4ds-07d7`, payload `b6c27e2d…`); bank sha256 `b5ed28ed…` |
| Motions | bones-15h-basic, bones-advanced, bones-floor, g1-getups |
| Command | `gpc-train-safe-fall --prior …policy_0026000.pt --motions /root/data/motions --starts /root/data/safe_fall_starts.pt --run-dir runs/safe-fall-noest-cq4ds-26000 --iterations 1000` |
| Hardware | Vast 2 × RTX 5090 (this run on GPU 0, get-down on GPU 1), 2.67 s/iteration, 49 min |
| Control | `run/safe-fall-cola-cq4ds-b731` (same prior and recipe, 60-D state-estimated input) |
| Storage | HF `dollhouserobotics/dollhouse-g1-gpc` branch `run/safe-fall-noest-cq4ds-6516`, checkpoints 500 and 1000, latest 1000; render and report under `evaluation/` |

| Evaluation | Reward | Settled lying | Torso height | Peak floor force |
| --- | --- | --- | --- | --- |
| Base (iteration 0) | −0.14 | 0 | 0.82 m | 1.14 kN |
| 300 | 2.29 | 1.00 | 0.12 m | 1.33 kN |
| 700 | 2.43 | 1.00 | 0.11 m | 1.26 kN |
| 900 | 2.46 | 1.00 | 0.12 m | 1.28 kN |
| 1000 (selected) | 2.43 | 1.00 | 0.12 m | 1.30 kN |
| Control 1000 (60-D input) | 2.47 | 1.00 | 0.12 m | 1.35 kN |

Without the heights and velocity the policy reaches the control's result
(1.6% lower reward, 4% lower peak floor force). In the native-MuJoCo render
of checkpoint 1000 from the bundle's ten named start/push conditions every
rollout settles lying with the torso at 0.114–0.116 m, peak floor force
0.97–1.66 kN. Every evaluation preserved the training state. The trained
export graph is bitwise invariant to base position, height and linear
velocity in `robot_state` and responds to the gyro
(`evaluation/state_estimation_invariance.log`). Not verified: resume from the
uploaded checkpoint, hardware behavior.
