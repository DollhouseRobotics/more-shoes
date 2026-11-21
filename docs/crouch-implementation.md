# Crouch CoLA implementation record

This file records how `src/gpc_mjlab` implements the crouch CoLA on the
frozen Stage 2 prior (spec, "Crouch CoLA on the Stage 2 prior"), the
engineering choices, and the validation and run evidence. The adapter, PPO,
KL, sampling, critic, checkpoint and Miniverse machinery is the joystick
task's ([rlft-implementation.md](rlft-implementation.md)), shared through the
`ColaTrainer`/`ColaRun` hooks.

## Package map

| Module | Responsibility |
| --- | --- |
| `tasks/crouch/mdp.py` | `TorsoHeight` (forward kinematics of the `torso_link` nominal CoM from the generalized state) and `crouch_reward` |
| `tasks/crouch/rl/crouch_cfg.py` | `CrouchCfg(RlftCfg)`: targets, kernel, regularizers, episodes, success tolerance, budget |
| `tasks/crouch/rl/crouch_env.py` | `CrouchEnv(SteeringEnv)`: the steering scene and resets without commands, constant task input, crouch reward, diagnostics |
| `tasks/crouch/rl/crouch.py` | `CrouchTrainer(ColaTrainer)`: environment, widths and end-of-evaluation success and heights |
| `tasks/crouch/rl/crouch_run.py`, `crouch_export.py`, `miniverse_crouch_policy.py` | Run naming, fused ONNX step (Stage 2 export inputs), bundle with a sampler seed switcher, parity and native-MuJoCo closed-loop check |
| `scripts/train_crouch.py`, `scripts/check_miniverse_crouch.py` | Thin CLIs |

## Engineering choices

- Targets come from forward kinematics of the pinned MJCF: knee 1.8 rad,
  ankle pitch -0.75 rad (the soft limit is -0.80 rad), hip pitch and pelvis
  pitch (0.57 rad forward) chosen so that the feet are flat and the
  whole-body CoM is over mid-foot. Pelvis 0.516 m, torso CoM 0.709 m. At
  knee 1.6 rad the same construction gives 0.58 m and 0.80 m. In MJLab the
  frozen prior stands with the pelvis at 0.78 m and the torso CoM at 1.00 m.
- Torso height is the nominal `torso_link` CoM from the clean generalized
  state, not MJLab's body pose. MJLab's derived body poses lag one substep,
  and the per-episode CoM randomization would move the target point.
- A 0.15 m kernel keeps a usable gradient from standing (pelvis term 0.23
  and torso term 0.15 for the frozen prior) while peaking at the target.
- The fallen height drops from 0.45 m to 0.30 m so that the crouch itself
  is not counted as a fall. The non-foot contact penalty discourages
  kneeling or sitting on the ground.
- The FiLM task input is a constant 1. The adapters still learn per-layer
  FiLM scales and shifts through the input weights and biases. The exported
  graph builds the constant itself, so its inputs and outputs equal the
  Stage 2 prior export's.
- The critic's privileged features are the steering features with the torso
  height added and the episode clock in place of the command clock.
- `ColaTrainer.evaluate` takes its last-step metrics from `final_metrics`
  and seeds the environment stream through `env.rng`. Steering keeps its
  G1 gpc success thresholds there.

## Validation evidence

Hardware: Vast 59809574 (offer 59583707), 1 × RTX 4090, driver 580.142,
torch 2.14.1+cu130, code `a7b8cce` (local, on `4b5faff`, the Safe-Fall
thread's trainer generalization).

| Check | Result |
| --- | --- |
| CPU scratch (32 envs) | Frozen-prior evaluation, two PPO iterations, evaluation and resume state round trip; `training_state_preserved=1`, `frozen_unchanged=1` |
| Export with nonzero random adapters | 32 parity samples: 0 token mismatches, targets 1.3e-6, action 3.2e-6. Native MuJoCo through the bundle's own `policy.py`, 2 seeds × 500 steps: no fall, actions within 2.6e-6 of the training code at equal tokens, 2 of 4000 token draws different (FP32 CDF boundary) |
| Steering after the `final_metrics` change | 64-env base and one-iteration evaluations: same metric set, same success definition. Two runs of the unchanged tree differ by as much as old vs new (task reward 1.379 / 1.321 old, 1.319 new after one iteration): GPU run-to-run noise |
| Smoke run and resume | `runs/crouch-smoke` (1024 envs, intervals 5), Miniverse `trn_d360770c06b246e0939f3645675acc2f` (marked completed): 10 iterations, then resumed at 10 into the same run to 15; checkpoints 5, 10, 15 `ready`; preservation 1 at 0, 5, 10, 15; KL to the base rising from 1e-6 to 2.8e-3; mean pelvis height 0.779 → 0.766 m |
| Miniverse controls | `gpc-check-miniverse-crouch` on checkpoint 5 (`brv_69ca0a5ed5d944708d858ce386c02a61`), seeds 0 and 3, 6 s: both `passed`, `effectiveCommands` show the selected seed, different trajectories (final pelvis 0.785 and 0.755 m), no fall |

## Full run (launched 2026-11-09)

| Item | Value |
| --- | --- |
| Host | Vast 59809574 (offer 59583707): 1 × RTX 4090, Vietnam, 876/906 Mb/s, reliability 0.998, $0.426/h with 120 GB disk; cheapest 4090/5090 with ≥500/200 Mb/s, reliability above 0.98 (cheapest 5090: $0.524/h) |
| Code | Local `a7b8cce` |
| Prior | Stage 2 `stage2-w1024-noadv` checkpoint 23000, sha256 `6619dfc65c73ca7ca007779cb2973e028bbb31e485b74b6f49747dd5618ea811`, prior digest `fc046db098852438` |
| Miniverse | Run `trn_b14ae19b25c34ae0a9e02271c88ab905`, source revision `brv_9c8c4258a28141f884b37e4dce6ab4ba` |
| Budget | 2000 iterations (262 M transitions), stop earlier at plateau |
| Throughput | 6.9 s per iteration, about 3.9 h |

```bash
gpc-train-crouch --prior /root/priors/stage2_w1024_noadv_policy_0023000.pt \
  --run-dir runs/crouch-s2noadv-23000 --iterations 2000 --device cuda:0
```

Frozen-prior baseline (iteration 0, evaluation seeds): task reward 0.264 per
step, success 0, survival 0.992 over 8 s, final pelvis 0.772 m and torso
0.996 m, training state preserved.

Iteration 100: task reward 1.602, success 0.734, survival 0.984, final pelvis
0.535 m and torso 0.681 m, KL to the base 0.58, training state preserved.

### Outcome (stopped at plateau, iteration 1536)

The plateau rule (from iteration 600: mean of the last five evaluations
against the five before; under 1% task-reward gain, under 0.02 success gain
and under 0.005 m height progress toward each target) held at the 1500
evaluation. The means for 1100–1500 against 600–1000 were 1.925 vs 1.916
task reward (+0.45%), 0.986 vs 0.983 success, and 0.0013 m closer on both
heights. The trainer received SIGINT at 04:18 UTC on 2026-11-09 and exited
after checkpoint 1500 was ready. All 1568 metric samples were acknowledged
before the Miniverse run was marked `stopped`.

| Evaluation | Iteration 0 | Iteration 1500 |
| --- | --- | --- |
| Task reward per step | 0.264 | 1.926 |
| Success rate | 0 | 1.0 (0.95–1.0 from 600 on) |
| Survival over 8 s | 0.992 | 1.0 |
| Final pelvis height (target 0.52 m) | 0.772 m | 0.527 m |
| Final torso CoM height (target 0.71 m) | 0.996 m | 0.701 m |
| Non-foot contacts per step | 0.98 | 0.001 |
| KL to the base | 0 | 0.39 |

Over the last 100 training iterations, fallen steps were 0.012%, the value
function explained 94% of the return variance and actuator saturation was
0.016%. Iterations averaged 7.2 s. Every one of the 16 evaluations preserved
the training state. Four metric flushes timed out on network reads and were
retried from the spool; there were no export or publish failures. All 15
checkpoints (100–1500) are ready. The final and last numbered checkpoint is
1500, `tck_deca94f2769e42e5892cf91e94458b2a` (revision
`brv_7df0501f0b9046448ff35d4238be5404`, native sha256 `833291a5…caae`).
`gpc-check-miniverse-crouch` on that revision passed for seeds 0 and 1 over
10 s: final pelvis 0.517 m and 0.539 m, no fall.

The native checkpoints (`latest.pt`, `policy_0000500.pt` to
`policy_0001500.pt`), `resume.pt`, ledgers, metrics, export reports, the
filtered log and the Miniverse check are in
`runs/crouch-s2noadv-23000-records/` on the orb of thread
T-80c884d6-6c3d-4dcd-8212-f18d546f4178, sha256-verified against the host
(`records.sha256`). They are not in Git. Host 59809574 was destroyed after
about 3.7 h, about $1.60 of compute.

## Joystick and crouch adapter mix (2026-11-09)

Owner request: blend the joystick CoLA (`rlft-cola-s2noadv-23000` checkpoint
2500, sha256 `33c153f4…98eb`) with crouch checkpoint 1500. Both adapt the
same frozen prior, so each transformer layer's update becomes
`layer(x) + w_joy * joystick_adapter(x, command) + w_crouch * crouch_adapter(x, 1)`
with `w_joy = 1 - w_crouch`, plus one run with both at 1. The pure endpoints
draw exactly the tokens of each CoLA's own sampler (checked). Native MuJoCo,
nominal physics, standing start, a scripted joystick (2 s stand, 4 s forward
0.8 m/s, 3 s left 0.5 m/s, 3 s turn to 1.5 rad, 2 s hold), four sampler
seeds per weight; the video shows seed 0. Speeds and heights are means over
the second half of each segment and over seeds.

| Crouch weight | Forward, 0.8 commanded (m/s) | Left, 0.5 commanded (m/s) | Pelvis / torso while walking forward (m) | Pelvis / torso at the end (m) | Falls |
| --- | --- | --- | --- | --- | --- |
| 0 (joystick) | 0.74 | 0.57 | 0.76 / 0.99 | 0.78 / 0.99 | 0/4 |
| 0.25 | 0.57 | 0.54 | 0.77 / 0.99 | 0.78 / 1.00 | 0/4 |
| 0.4 | 0.63 | 0.29 | 0.70 / 0.89 | 0.60 / 0.77 | 0/4 |
| 0.5 | 0.41 | 0.04 | 0.68 / 0.87 | 0.61 / 0.79 | 0/4 |
| 0.6 | 0.15 | 0.02 | 0.59 / 0.76 | 0.53 / 0.71 | 0/4 |
| 0.75 | 0.00 | 0.01 | 0.52 / 0.70 | 0.56 / 0.73 | 0/4 |
| 1 (crouch) | 0.00 | 0.01 | 0.52 / 0.69 | 0.54 / 0.70 | 0/4 |
| Both at 1 | 0.19 | 0.03 | 0.64 / 0.81 | 0.56 / 0.73 | 0/4 |

Around 0.4–0.5 the robot walks forward in a partial crouch at roughly half
the commanded speed; sideways stepping fades first. From 0.6 the crouch
dominates and the joystick is mostly ignored. On crouch checkpoint 1000 the
same test switched abruptly between 0.4 (walking at full height) and 0.5
(crouched, not walking). The scratch scripts (`mix_rollout.py`, `tile.py`)
and the outputs (`mix_grid.mp4`, one video per weight, `mix_report.json`)
are in the orb at `runs/crouch-mix-scripts/` and
`runs/crouch-s2noadv-23000-records/mix/`.

```bash
MUJOCO_GL=egl python mix_rollout.py \
  --joystick cola_s2noadv_23000_policy_0002500.pt \
  --crouch runs/crouch-s2noadv-23000/checkpoints/policy_0001500.pt \
  --embodiment <run>/bundle/source/embodiment/robot.xml --out mixfinal \
  --weights 0 0.25 0.4 0.5 0.6 0.75 1 --both --seeds 4
python3 tile.py mixfinal 4
```

## Stay-in-place retrain (2026-11-10)

Owner report: in the scheduled CoLA videos the robot turned whenever the
crouch CoLA took over. Checkpoint 1500 turns by an amount relative to its
own heading, not toward a world direction: its observation, history and
task input are heading-invariant. Native MuJoCo, four start headings
(0/90/180/270°) × four sampler seeds, crouch weight 1
(`runs/crouch-mix-scripts/yaw_probe.py`, scratch):

| Start | Turn while crouching, seeds 0–3 | Same for every start heading |
| --- | --- | --- |
| Standing, 8 s | −25°, −40°, −48°, −27° | yes |
| Joystick walk 0.8 m/s for 3 s, hard switch, 5 s | −7°, +82°, +107°, +68° | 15 of 16 (one floating-point divergence) |

The reward had no term against turning or planar motion. The retrain adds
`yaw_rate_weight * yaw_rate^2 + planar_speed_weight * |v_xy|^2` (−1.0 and
−2.0). From the measured turns (about 0.3–0.4 rad/s during the descent) that
is about −0.1 to −0.16 per step against height terms near 2 per step, so it
reshapes the descent without competing with the targets. The world yaw rate
is the pelvis-frame free-joint angular velocity rotated to the world frame.
`task/heading_change_rad` and `task/drift_m` are measured from the reset
pose and reported at the end of evaluation as `final_heading_change_deg` and
`final_drift_m`. Starts stay the standing reset; walking starts were not
requested.

The run trains without Miniverse (owner decision while Miniverse is
failing). `ColaRun(offline=True)` writes `offline.json` instead of
`miniverse.json`, builds the source bundle without uploading it, logs only
to `metrics.jsonl` and writes and checks every export without publishing.
A run directory refuses to resume in the other mode.

### Stay-in-place run (2026-11-10, stopped at plateau, iteration 1756)

| Item | Value |
| --- | --- |
| Host | Vast 60025523 (offer 55797046): 1 × RTX 4090, Malaysia, driver 595.104.02, 848/759 Mb/s, $0.46/h with 120 GB disk. Cheaper hosts failed first: Vietnam offer 59711098 stalled for 10 min on Ubuntu mirror timeouts and India offer 58648391 never started; both were destroyed |
| Host setup | Ubuntu sources switched to `https://mirrors.edge.kernel.org/ubuntu/` (plain-HTTP mirrors crawled at a few kB/s); `libegl1 python3.12-dev libgl1 libopengl0` (PyOpenGL's EGL path needs `libGL`, which ffmpeg had pulled in before); `uv sync --frozen --extra cu130` |
| Code | Local `3642b49` (clean tree, recorded in `offline.json`) |
| Prior | Stage 2 `stage2-w1024-noadv` checkpoint 23000, sha256 `6619dfc6…a811` |
| Telemetry | Offline (`--no-miniverse`), no Miniverse token on the host |
| Throughput | 7.1 s per iteration |

```bash
gpc-train-crouch --prior /root/priors/stage2_w1024_noadv_policy_0023000.pt \
  --run-dir runs/crouch-stay-s2noadv-23000 --iterations 2000 --device cuda:0 --no-miniverse
```

Smoke run first (`runs/crouch-stay-smoke`, 1024 envs, intervals 5, 10
iterations then resumed to 15): offline binding with `run_id` null, exports
5 and 10 with 0 parity token mismatches and no closed-loop falls, resume at
iteration 10, KL to the base rising from 2.8e-4 to 1.7e-3, training state
preserved at every evaluation.

The plateau rule (as before, plus under 1° heading-change and 0.02 m drift
improvement) held at the 1700 evaluation: 1300–1700 against 800–1200 gave
+0.61% task reward, no success gain, 1.4 mm and 2.6 mm height progress, a
worse mean heading change (21.2° vs 20.3°) and 0.004 m less drift. The
trainer received SIGINT at iteration 1756 and drained its exports; the
final checkpoint is `latest.pt` at iteration 1700 (native sha256
`aefec522…51fa`).

| Evaluation | Iteration 0 | Iteration 1700 | First run, iteration 1500 |
| --- | --- | --- | --- |
| Task reward per step (new reward) | −1.10 | 1.880 | — |
| Success rate | 0.008 | 0.99 | 1.0 |
| Survival over 8 s | 0.992 | 1.0 | 1.0 |
| Final pelvis / torso CoM height | 0.764 / 0.986 m | 0.525 / 0.702 m | 0.527 / 0.701 m |
| Heading change from reset after 8 s | 62.7° | 21.9° | not measured |
| Planar drift from reset after 8 s | 1.59 m | 0.13 m | not measured |
| Non-foot contacts per step | — | 0 | 0.001 |
| KL to the base | 0 | 0.49 | 0.39 |

The frozen prior itself wanders while standing (62.7° and 1.6 m in 8 s,
mean yaw rate 0.53 rad/s), so most of the first run's turning was inherited
drift that its reward never penalized. Over iterations 1601–1700 the
training rollouts averaged 0.115 rad/s yaw rate and 0.068 m/s planar speed,
no fallen steps and 0.011% actuator saturation. All 18 evaluations preserved
the training state; there were no export failures. Export 1700: 0 parity
token mismatches, closed loop without a fall (final pelvis 0.509 and 0.514 m).

Native MuJoCo heading probe (`yaw_probe.py`, as above) on checkpoint 1700:

| Start | First run, checkpoint 1500 | Checkpoint 1700 |
| --- | --- | --- |
| Standing, 8 s | −25°, −40°, −48°, −27° | −25°, −18°, −27°, −23° |
| Joystick walk, hard switch, 5 s | −7°, +82°, +107°, +68° | −6°, +16°, +16°, −3° |

The turn stays relative (identical for every start heading). Mixing in from
a walk now turns at most 16°; from standing a consistent right turn of about
20–25° remains, which the quadratic yaw-rate penalty did not remove.

Records (native checkpoints 500/1000/1500/latest, `resume.pt`, config,
`offline.json`, metrics, preservation ledger, export reports, the final
export bundle and the filtered log) are in
`runs/crouch-stay-s2noadv-23000-records/` on the orb of thread
T-80c884d6-6c3d-4dcd-8212-f18d546f4178, all 62 files sha256-verified
against the host (`records.sha256`). They are not in Git. Host 60025523 was
destroyed after about 4.0 h (about $1.90 including the two failed hosts) and
its SSH key deleted.

The final checkpoint is committed with Git LFS (owner request 2026-11-13) as
`models/crouch/crouch_stay_s2noadv_23000_policy_0001700.pt` (sha256
`aefec522345a97f669b288936adeb5cbe4fe440998c342ed1b60cf1f7ada51fa`, next to
it in `.sha256`). It is self-contained: adapters, frozen prior and tracker,
loadable with `crouch_run.policy_from_state`. Run `git lfs pull` after
cloning to fetch it.

In the walk → crouch → walk → get-down → walk schedule (joystick 0.8 m/s
forward throughout, cosine blends 3–5 s and 8–10 s, get-down CoLA run B
checkpoint 1000 hard-switched at 13–19 s; `three_cola_video.py --third
get-down --hold 6`, four sampler seeds), checkpoint 1700 against 1500:

| Seed | Turn 3→8 s, old / new | Walking 10–13 s, old / new (m/s) | Lying after the switch, old / new |
| --- | --- | --- | --- |
| 0 | +2° / +16° | 0.88 / 1.04 | never / 4.2 s |
| 1 | +128° / −24° | 0.58 / 0.73 | 3.9 s / 5.7 s |
| 2 | +65° / +17° | −0.05 / 0.69 | 3.1 s / 5.5 s |
| 3 | +54° / +22° | 0.07 / 0.99 | 3.2 s / 5.4 s |

Every seed now walks again after the crouch, gets down and stands up again
(1.7–2.9 s after switching back) and walks at 0.68–0.81 m/s.

## Speed experiments (2026-11-20)

The fast CoLA recipe, now the `RlftCfg` default (spec "Fast CoLA recipe";
[rlft-implementation.md](rlft-implementation.md), "Speed experiments"), on
the crouch task:
`bf16_prior=true fused_base=true compile=true actor_lr=1e-3
rollout_steps=16 minibatch_size=2048`. The baseline is the earlier crouch
recipe on the same code.

| Item | Value |
| --- | --- |
| Prior | `stage2-full-4ds-20261120` checkpoint 17000 (`policy_0017000.pt`, sha256 `8481e0d1…1c56`) |
| Code | `d3750e1` (throughput options and CUDA graphs; the crouch torso-height kinematics replay a CUDA graph in every configuration) |
| Host | Vast 61714600, 4 × RTX 5090, EPYC 7742, $2.12/h. Four runs shared the host, one per GPU |
| Command | `gpc-train-crouch --prior …policy_0017000.pt --run-dir runs/<run> --iterations 2000 [--set …]`, seed 1729 unless noted, the usual 128-env 8 s evaluation every 100 iterations |
| Miniverse | Local run directories served by `miniverse serve` on the host, tunnelled to an orb portal |

| Run | s/iteration | Success ≥ 0.95 | Task reward ≥ 1.8 | Last evaluation: reward, success, pelvis / torso height, heading change, drift |
| --- | --- | --- | --- | --- |
| `crouch-base` (source recipe) | 5.09 | it 300, 25.7 min | it 300, 25.7 min | it 300: 1.806, 0.98, 0.528 / 0.701 m, 6.6°, 0.11 m |
| `crouch-fast` | 1.71 | it 500, 14.8 min | it 300, 8.8 min | it 500: 1.871, 0.96, 0.533 / 0.690 m, 9.5°, 0.11 m |
| `crouch-fast-s2` (seed 2) | 1.75 | it 300, 8.8 min | it 300, 8.8 min | it 400: 1.847, 0.97, 0.522 / 0.686 m, 9.9°, 0.11 m |

The fast recipe reaches the plateau in 9–15 minutes instead of about 26
minutes, 2–3× sooner. Almost all of that is the 3× shorter iteration: per
transition the two recipes progress at about the same rate. The fast runs
finished slightly higher and with fewer non-foot contacts (0.006 and 0.03
per step against 0.03), but turned a little more (9.5–9.9° against 6.6°).
`crouch-fast` evaluation survival was 0.95 at iteration 100 and 1.0 from 200
on.

Every evaluation preserved the training state. Every export was published
(crouch-fast 100–500, crouch-fast-s2 100–400, crouch-base 100–300). At most 1
of 32 parity samples differed by a token, and no native-MuJoCo closed loop
fell. In crouch-fast export 500 the two closed loops ended at pelvis heights
0.528 and 0.526 m. The runs were stopped once they had plateaued, to free
their GPUs. SIGINT to the trainer ends the run without draining its exports,
so the last numbered checkpoint is the result.
