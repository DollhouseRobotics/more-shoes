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
