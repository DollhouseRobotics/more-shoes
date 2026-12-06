# SuperMimic latent: Phase 6 push and shoe ablations re-run

Date: 2026-12-05/06. Code: `DollhouseRobotics/super-adapter`, forked from `gpc-mjlab`
`t3/world-adapter-shoe-ablations` at `75625da`.

## Question

`gpc-mjlab` trains SuperMimic's model-based tracker through Robo-GPC's 16-scalar, 7-level FSQ
bottleneck so the tracker can teach a token prior. This repository replaces that bottleneck with
SuperMimic's native policy representation and re-runs the three Phase 6 push arms with
everything else unchanged. The comparison asks what the discrete bottleneck costs or buys for
tracking, push recovery and shoe adaptation.

## Change

| Item | `gpc-mjlab` (Phase 6 FSQ arms) | `super-adapter` | Source |
| --- | --- | --- | --- |
| Latent | 16 scalars, `tanh`, FSQ round to 7 levels, straight-through gradient | 32 floats, `z = tanh(enc(g))`, no quantization | SM Table A.4 ("32-dimensional and bounded by tanh") |
| Latent regularization | None (FSQ has no auxiliary loss) | None | SM: the only latent loss in the paper belongs to the velocity encoder (Appendix G), which is not trained here |
| Encoder hidden widths | 2048, 1024, 512, 256 | unchanged | SM Table A.4 |
| Decoder | MLP on `[history, z]`, hidden 2048, 1024, 512, 256 | unchanged except the input width (+16) | SM Table A.4 |
| Encoder last layer / decoder first layer | 256→16 / (H+16)→2048 | 256→32 / (H+32)→2048 | consequence of the latent width |
| ONNX auxiliary output | `fsq_codes` (16 integers) | `latent` (32 floats) | Decision |
| Representation metrics | `fsq/*` (code usage, level entropy, saturation) | `latent/*`: mean abs, saturation (abs > 0.99), per-dimension std mean/min, active dimensions (std > 0.05), participation ratio (`effective_dims`) | Decision |
| Everything else | BPTT optimizer, world model, critic, CQ rewards, push episodes, AnyAdapter, shoe DR, seeds | unchanged | Decision (owner, 2026-12-05) |

Our decisions carried over unchanged (not SuperMimic settings): ELU activations, fixed input
normalizers, decoder output layer x0.01 with zero bias at init, encoder in FP32 outside bf16
autocast, policy EMA, actor learning-rate schedule, CQ reward recipe and the Stage 1b adapter.
The spec's "Policy representation and network sizes" section is the authoritative table.

Commits on `main`:

- `614e2bf`: rename to `super_adapter`/`sa-*`, continuous latent, export/adapter/evaluator paths,
  `latent/*` metrics, spec and docs.
- `123fdbb`: compute the latent covariance without `torch.cov`, which synchronizes and broke
  CUDA-graph capture in the first smoke run.

All training and evaluation below ran at `123fdbb`.

## Validation before the long runs

Hosts: Vast RTX 5090 (CUDA 13.0 image), `uv sync --extra cu130 --frozen`, the four-dataset corpus
prepared by `sa-prepare-motions` (`clips.json` `ee8c1d785ff4` on every host).

| Check | Command / run | Result |
| --- | --- | --- |
| Lint, format | `uvx ruff check src`, `uvx ruff format --check src` | pass (51 files) |
| Types | `pyright` (1.1.414) on the eight changed modules vs. the same modules at `75625da` | 245 errors vs. 249 at the fork point; no rule count increased (the remainder is pre-existing) |
| Optimization advances, real rollouts improve | `smoke4-sa-push-tracker`: `sa-push-tracker` recipe at 1024 envs, 400 iterations (`launch_sa.py --smoke`) | EMA eval success 0.047 → 0.91; real failure rate 0.018 → 0.0004; real body-position error 0.155 → 0.096 m; imagined return 1.3 → 4.66 |
| Encoder gradients | same | `actor/encoder_grad_norm` 5e-4 – 2.8e-3 (decoder about 0.03), nonzero throughout; 32/32 active latent dimensions, `effective_dims` 1.1 → 5 |
| Export parity | same, checkpoints 100–400 | max abs position target 6.6e-7, latent 9.8e-7 (32 samples); ONNX `latent` [1, 32], `action` [1, 25]; closed-loop action vs. training code ≤ 2.6e-6 |
| Training-state preservation | same | `eval/training_state_preserved` = 1.0 at every evaluation |
| Local resume | same run directory, relaunched to 450 | resumed at 400 with replay; `progress/iteration`, `optim/ema_updates` and `progress/vector_steps` continue (400 → 450, 1064 → 1189); `resume.pt` holds Muon momentum and Adam moments for world model and actor, Adam for the critic |
| HF save → download → resume | `run/smoke4-sa-push-tracker` step 450 (`910d26f6c203`) fetched on a fresh host via `latest.json` → `complete.json` → payload commit, SHA-256 manifest verified; `resume_noreplay.pt` as `resume.pt` in a new run directory (`smokehf-sa-push-tracker`) | `[resume] iteration 450, replay 64` (replay refilled by collection), trained to 500, EMA eval success 0.91, parity 0.0, step 500 verified on `run/smokehf-sa-push-tracker` (`881340a1ccbf`) |
| Stage 1b adapter path | `smoke4-sa-push-adapter-profile`: AnyAdapter + profile shoes on the HF-fetched smoke tracker, 1024 envs, 200 iterations | shod eval success 0.52 → 0.83; real failure 0.0026 → 0.0009; imagined return 1.9 → 3.75; id-model loss 40 → 7.5; adapter phi gradient about 0.13; parity 0.0, closed loop 0.81 |

The first adapter smoke attempt ran out of GPU memory because it shared the GPU with the HF-resume
run; alone it ran cleanly.

Corpus note: the prepared `qpos.npy`/`qvel.npy` hash to `5d6a2f33…`/`c4085be0…` on some hosts
(the B0 corpus hash recorded in Phase 5) and `5ac0455d…`/`f1b77659…` on others. Both have the
same shapes, the same float64 absolute sums to all printed digits and the same hash after rounding
to 1e-4. They are numerically equivalent; the raw-byte difference is below that resolution.

## Runs

Each launch takes the exact resolved `Stage1Cfg` of its Phase 6 FSQ counterpart (`run.json` on
`dollhouserobotics/dollhouse-g1-25dof-world-adapter` `run/<p6 run>`) and changes only
`latent_dim=32`, the HF repository/branch and the base checkpoint path. `probe_share=0` as in
Phase 6. `resume_interval=500`; checkpoints are lean (`resume_noreplay.pt`, no replay) in the
private `dollhouserobotics/super-adapter` repository.

| Run | Recipe (Phase 6 counterpart) | Steps | HF branch, last verified commit |
| --- | --- | ---: | --- |
| `sa-push-tracker` | `p6-push-tracker2`: B0 config, `nominal_physics=false`, main's push defaults; no adapter, no shoes | 10000 | `run/sa-push-tracker` `e894cc55bae9` (step 10000) |
| `sa-push-adapter` | `p6-push-adapter2`: AnyAdapter H=40, dual world model, on frozen `sa-push-tracker`; no shoes | 10000 | `run/sa-push-adapter` `04f8ca93f096` (step 10000) |
| `sa-push-adapter-profile` | `p6-push-adapter-profile`: the same plus `shoe_profile`, p=0.75, `EDGE_TIPS` | 10000 | `run/sa-push-adapter-profile` `ae6c8dbf29d8` (step 10000) |

Both adapters use the tracker's step-10000 `resume_noreplay.pt`, sha256 `358dd54b5e243410…`,
fetched from the HF payload commit on each host. The tracker's native policy is
`policy_0010000.pt`, sha256 `f20dd09fa60d3755…`.

Spot interruptions. Vast on-demand renters took nine spot instances during this work. Every
recovery resumed from the last verified HF checkpoint (or the local disk when the host came back):

- `sa-push-tracker`: lost at about 2550, resumed from HF step 2500 on a new host; that host was
  interrupted at about 6550 and came back with its disk, and training resumed locally from 6500.
- `sa-push-adapter-profile`: lost at about 5100, resumed from HF step 5000.
- `sa-push-adapter`: lost twice before step 1000, resumed from HF step 500.

A lean resume refills replay by collection (64 vector steps) and restarts the simulator episodes.
It does not reproduce the uninterrupted trajectory. Training curves are continuous in
`metrics.jsonl`, which each checkpoint carries.

## Training comparison at matched steps

Eval metrics at the step; `real/*` and `model/*` averaged over the 10 logs ending at the step.
FSQ is the local Phase 6 run copy.

### Tracker

| Metric | Step | FSQ `p6-push-tracker2` | SA `sa-push-tracker` |
| --- | ---: | ---: | ---: |
| EMA eval success | 2500 / 10000 | 0.996 / 0.994 | 0.998 / 0.998 |
| EMA eval body-position error (m) | 2500 / 10000 | 0.0491 / 0.0411 | 0.0438 / 0.0349 |
| EMA eval failure rate | 10000 | 0.0059 | 0.0020 |
| Real body-position error (m) | 10000 | 0.0459 | 0.0416 |
| Real failure rate | 10000 | 5.7e-5 | 6.9e-5 |
| Real reward | 10000 | 0.0761 | 0.0784 |
| Imagined return | 10000 | 7.00 | 7.15 |
| World-model state loss | 10000 | 0.472 | 0.500 |
| Actuator saturation | 10000 | 8.2e-4 | 9.5e-4 |
| Encoder gradient norm | 10000 | 0.048 | 0.029 |
| Latent saturation (FSQ: pre-rounding tanh) | 1000 / 10000 | 0.279 / 0.030 | 0.178 / 0.016 |
| Representation usage | 10000 | unique-code fraction 0.98 | `effective_dims` 14.3 of 32, 32 active |

The continuous latent tracks the training distribution about 15% more precisely (EMA body-position
error) and survives evaluation slightly more often. Its world-model loss is a little higher. The
smoke run's 0.8 latent saturation was an early-training effect; at 4096 envs saturation falls
below FSQ's pre-rounding saturation.

### Adapters

FSQ `p6-push-adapter2` metrics come from its step-10000 HF checkpoint; the local copy is a republish
with only step 10000.

| Metric (step 10000) | FSQ push-adapter | SA push-adapter | FSQ push-adapter-profile | SA push-adapter-profile |
| --- | ---: | ---: | ---: | ---: |
| EMA eval success | 1.000 | 1.000 | 1.000 | 1.000 |
| EMA eval body-position error (m) | 0.0436 | 0.0387 | 0.0457 | 0.0393 |
| Real body-position error (m) | 0.0528 | 0.0475 | 0.0546 | 0.0518 |
| Real body-position error, shod (m) | – | – | 0.0557 | 0.0525 |
| Real failure rate | 9.7e-5 | 8.8e-5 | 1.9e-4 | 1.1e-4 |
| Imagined return | 6.81 | 6.96 | 6.64 | 6.67 |
| Privileged world-model state loss | 0.366 | 0.344 | 0.441 | 0.420 |
| Identification world-model state loss | 2.59 | 2.38 | 2.90 | 2.85 |
| Adapter action delta (rms) | 0.236 | 0.264 | 0.285 | 0.301 |
| Actuator saturation | 8.6e-4 | 1.0e-3 | 9.8e-4 | 1.1e-3 |
| Base latent `effective_dims` / saturation | – | 13.3 / 0.017 | – | 14.1 / 0.019 |

On the frozen continuous-latent base, both adapters also track 10–14% more precisely in
training, with equal success. The adapter's own correction is slightly larger.

## Phase 6 evaluation

`eval6.sh` (copied from `gpc-mjlab` `runs/p6-eval/`, adapted to `super_adapter`/`sa-*`) on the
native PyTorch step-10000 policies at source revision `123fdbb`, CPU, on Vast hosts. Each cell
format is the same as the Phase 6 report. FSQ columns are the Phase 6 outputs (`runs/p6-eval/`,
evaluation source `5d61bc1`/`3cb01fa`).

Arms: tracker = `p6-push-tracker2` / `sa-push-tracker`; adapter = `p6-push-adapter2` /
`sa-push-adapter`; profile = `p6-push-adapter-profile` / `sa-push-adapter-profile`. Native
policies: SA tracker `f20dd09fa60d3755…`, SA adapter `41f58d28e91e8a92…`, SA profile
`aca4414d2b486b3a…`.

### Summary

- **Tracking precision improves.** Bare-foot contact quality is higher for every SA arm in every
  category: +0.014 to +0.031 on jumps and locomotion, +0.021 to +0.024 on basic clips. Every arm
  passes 60/60 windows on bare, `running_sneaker` and `hw_size4_fit`, with no missed visible
  flights; the SuperMimic pelvis check also passes 60/60.
- **The profile-shoe adapter improves in shoes too.** `sa-push-adapter-profile` in `hw_size4_fit`
  scores 0.847 / 0.846 / 0.903 (jump / locomotion / basic), against FSQ's 0.827 / 0.818 / 0.873.
  It keeps FSQ's shoe robustness: 2–4 cm stress drift in most conditions, and 6–8 cm under the
  sneaker push, the 50 mm sole and the 45 mm rocker, where FSQ drifts 5–10 cm. Edge-proxy drift
  is 12.5 / 16.4 cm against 14.3 / 16.8 cm, and the 45 mm rocker 6.2 cm against 10.1 cm.
  `extreme_rocker_ood` (10.9 against 9.8 cm) and `hw_size4_fit` (3.6 against 2.3 cm) in
  `sim_grid6` are slightly worse.
- **The no-shoe arms are less brittle on stiff edges, more fidgety under mild perturbation.** On
  the deployment-matched standing gauntlet, the SA tracker and SA adapter drift less in every
  shoe but the flat one (tracker 5–48% less, adapter 26–73% less). For example, the adapter on
  `cushioned_rocker` drifts 60 cm against 140 cm, and on the edge proxy 200 cm against 368 cm. But the noisy 10 s stress standing test shows the SA
  tracker stepping under mild perturbation that FSQ absorbs: `running_sneaker` 34 cm against
  5 cm, a 1-tick delay 42 cm against 6 cm, a 5 kg payload 60 cm against 8 cm. The foot
  displacement is 0.3–0.9 m against 0.1–0.2 m, and the fast target rate is about twice FSQ's. The
  AnyAdapter reduces it to 5.0 / 7.0 / 16.2 cm, still above FSQ's adapter (3.9 / 3.4 / 8.1 cm). Both no-shoe arms still fail in the
  hardware-fit sneaker, as their FSQ counterparts do (82–124 cm).
- **Push recovery is unchanged.** No falls on bare feet at any force. With the shoe and a 1-tick
  delay at 250 N, touchdowns and foot slide are within 0.3 touchdowns and 0.01 m of the FSQ arm
  for every pair. The tracker has one fall at 250 N (0.06), as FSQ does; at 200 N it has none,
  where FSQ falls in 0.12 of pushes.
- One seed per arm. The stress-test regression of the SA tracker and the shod contact-quality
  differences of 0.02–0.03 need a second seed before they count as representation effects.

### Standing gauntlet (`sim_grid6`): drift cm (burst fraction)

| Shoe | tracker FSQ | tracker SA | adapter FSQ | adapter SA | profile FSQ | profile SA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bare | 3.6 (0.09) | 4.4 (0.10) | 3.7 (0.06) | 3.5 (0.07) | 3.7 (0.12) | 2.7 (0.06) |
| hw_edge_t20_d16 | 303.6 (1.00) | 269.7 (1.00) | 368.4 (1.00) | 199.8 (0.97) | 14.3 (0.14) | 12.5 (0.08) |
| hw_edge_t20_d16_s8 | 349.3 (1.00) | 258.6 (0.99) | 409.1 (1.00) | 226.4 (0.97) | 16.8 (0.19) | 16.4 (0.13) |
| flat_court | 4.6 (0.10) | 4.6 (0.10) | 4.4 (0.06) | 4.0 (0.07) | 2.3 (0.14) | 1.3 (0.07) |
| everyday_trainer | 10.6 (0.19) | 10.1 (0.28) | 6.6 (0.12) | 4.8 (0.13) | 0.8 (0.16) | 0.9 (0.07) |
| hw_size4_fit | 120.7 (0.95) | 96.5 (0.85) | 111.3 (0.88) | 82.1 (0.83) | 2.3 (0.16) | 3.6 (0.08) |
| soft_walker | 93.6 (0.81) | 75.4 (0.74) | 72.7 (0.63) | 19.6 (0.34) | 0.9 (0.14) | 2.0 (0.07) |
| cushioned_rocker | 185.6 (0.94) | 95.9 (0.72) | 139.5 (0.87) | 60.1 (0.55) | 2.4 (0.24) | 2.1 (0.21) |
| extreme_rocker_ood | 357.3 (1.00) | 310.0 (1.00) | 411.4 (1.00) | 272.4 (1.00) | 9.8 (0.04) | 10.9 (0.08) |

### Stress harness: noisy 10 s standing drift (cm); tracking success if below 1

| Condition | tracker FSQ | tracker SA | adapter FSQ | adapter SA | profile FSQ | profile SA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bare | 2.3 | 2.5 | 2.1 | 2.9 | 2.2 | 2.6 |
| light_sneaker | 2.5 | 2.7 | 2.1 (track 0.979) | 1.7 | 2.1 | 2.4 |
| running_sneaker | 5.3 | 34.4 | 3.9 (track 0.979) | 5.0 | 2.6 (track 0.979) | 2.9 |
| chunky_sneaker | 6.1 | 41.4 | 4.2 (track 0.979) | 9.2 (track 0.979) | 2.9 (track 0.979) | 3.6 (track 0.979) |
| drop_12mm | 80.3 | 50.3 | 74.5 | 51.1 | 2.4 | 2.4 |
| drop_16mm_ood | 130.3 | 112.9 | 124.4 | 101.0 | 2.7 | 2.2 |
| sole_50mm_ood | 2.9 | 4.3 (track 0.979) | 3.4 (track 0.979) | 4.9 | 5.1 (track 0.979) | 7.3 |
| solref_0.06s | 19.1 | 2.7 | 2.0 | 3.0 (track 0.979) | 2.2 | 2.4 |
| solref_0.10s_ood | 53.8 (track 0.979) | 3.9 (track 0.979) | 30.8 (track 0.979) | 3.5 | 2.2 | 2.4 |
| delay_1tick | 5.9 | 42.3 (track 0.979) | 3.4 (track 0.979) | 7.0 | 3.4 (track 0.979) | 3.8 |
| delay_2tick_ood | 196.3 falls 0.40 (track 0.729) | 128.6 falls 0.60 (track 0.854) | 3.5 | 9.1 | 3.2 (track 0.979) | 3.6 |
| payload_5kg | 8.3 | 60.1 | 8.1 (track 0.979) | 16.2 | 2.4 (track 0.979) | 2.8 |
| compound_sneaker | 68.4 (track 0.958) | 106.9 (track 0.979) | 44.8 (track 0.979) | 67.7 (track 0.958) | 2.9 | 3.7 |
| push_0.6ms_sneaker | 12.7 | 39.5 | 11.3 (track 0.979) | 14.1 | 6.4 (track 0.979) | 7.6 |
| rocker_t20_d10_delay1 | 164.4 | 141.7 (track 0.979) | 157.0 | 106.7 | 2.7 (track 0.979) | 2.8 |
| rocker_t20_d16_delay1_hw | 241.4 (track 0.979) | 209.5 (track 0.958) | 211.9 | 158.0 | 2.4 (track 0.979) | 2.5 |
| rocker_t45_d10_delay1_ood | 358.7 (track 0.979) | 302.0 (track 0.979) | 440.1 (track 0.979) | 263.4 (track 0.979) | 10.1 (track 0.979) | 6.2 |
| profile_flat_court_delay1 | 2.5 | 2.5 | 1.7 | 1.3 | 2.3 (track 0.979) | 2.7 |
| profile_everyday_trainer_delay1 | 30.8 (track 0.979) | 64.8 | 20.9 | 33.5 | 2.8 (track 0.979) | 2.6 |
| profile_hw_size4_fit_delay1 | 94.8 | 124.0 | 92.9 | 89.6 | 2.9 (track 0.979) | 2.6 |
| profile_soft_walker_delay1 | 72.4 (track 0.979) | 105.1 | 72.1 | 79.7 | 2.6 (track 0.979) | 2.7 |
| profile_cushioned_rocker_delay1 | 107.0 (track 0.979) | 118.3 | 95.8 | 89.6 | 2.8 (track 0.979) | 3.1 |
| profile_extreme_rocker_ood_delay1 | 279.2 | 278.7 (track 0.979) | 275.9 | 235.9 | 2.4 | 2.4 |

### Contact quality (`sa-evaluate-contact-quality`, 60 windows): quality (track / contact)

| Arm | Latent | Shoe | Jump (17) | Locomotion (29) | Other/basic (14) |
| --- | --- | --- | ---: | ---: | ---: |
| push-tracker | FSQ | `bare` | 0.823 (0.824 / 0.999) | 0.826 (0.826 / 1.000) | 0.883 (0.883 / 1.000) |
| push-tracker | FSQ | `hw_size4_fit` | 0.773 (0.774 / 0.998) | 0.785 (0.786 / 1.000) | 0.769 (0.769 / 1.000) |
| push-tracker | SA | `bare` | 0.846 (0.847 / 0.999) | 0.840 (0.840 / 1.000) | 0.907 (0.907 / 1.000) |
| push-tracker | SA | `hw_size4_fit` | 0.755 (0.757 / 0.997) | 0.784 (0.784 / 1.000) | 0.769 (0.769 / 1.000) |
| push-adapter | FSQ | `bare` | 0.816 (0.819 / 0.996) | 0.823 (0.826 / 0.997) | 0.879 (0.879 / 1.000) |
| push-adapter | FSQ | `hw_size4_fit` | 0.776 (0.778 / 0.998) | 0.793 (0.793 / 1.000) | 0.764 (0.764 / 1.000) |
| push-adapter | SA | `bare` | 0.837 (0.841 / 0.994) | 0.845 (0.845 / 1.000) | 0.901 (0.901 / 1.000) |
| push-adapter | SA | `hw_size4_fit` | 0.776 (0.779 / 0.996) | 0.791 (0.791 / 1.000) | 0.746 (0.746 / 1.000) |
| push-adapter-profile | FSQ | `bare` | 0.809 (0.811 / 0.998) | 0.812 (0.812 / 1.000) | 0.886 (0.886 / 1.000) |
| push-adapter-profile | FSQ | `hw_size4_fit` | 0.827 (0.827 / 0.999) | 0.818 (0.818 / 1.000) | 0.873 (0.873 / 1.000) |
| push-adapter-profile | SA | `bare` | 0.840 (0.841 / 0.998) | 0.839 (0.839 / 1.000) | 0.907 (0.907 / 1.000) |
| push-adapter-profile | SA | `hw_size4_fit` | 0.847 (0.847 / 1.000) | 0.846 (0.846 / 1.000) | 0.903 (0.903 / 1.000) |

All 18 SA evaluations (3 arms × bare, `running_sneaker`, `hw_size4_fit`) pass 60/60 on both the
contact-aware metric and the SuperMimic pelvis check, with 0 missed visible flights. The
`running_sneaker` rows and the per-category pass/missed-flight columns are in `tables.md` on
each branch. Overlay renders of each arm's lowest-quality `hw_size4_fit` jump window
(`Jump_Right_002__A017:1500`; `_M` for the profile adapter), bare and shod, are in
`evidence/eval6/outputs/videos_*` with the per-window `windows.jsonl`. In the tracker's shod
render (inspected frame by frame) the robot completes the jump sequence next to its reference.
It scores 0.70 (track 0.72, contact 0.97), so the deficit is tracking, not contact. The adapter
renders were produced but not inspected.

### Push recovery (`sa-evaluate-push`): fall rate / touchdowns / foot slide in the window (m) / peak tilt (°), 16 pushes per force

Bare feet, no delay:

| Force (N) | tracker FSQ | tracker SA | adapter FSQ | adapter SA | profile FSQ | profile SA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.00 / 2.0 / 0.09 / 9 | 0.00 / 1.9 / 0.10 / 8 | 0.00 / 2.0 / 0.09 / 8 | 0.00 / 1.9 / 0.08 / 7 | 0.00 / 1.9 / 0.09 / 9 | 0.00 / 2.1 / 0.09 / 9 |
| 150 | 0.00 / 2.1 / 0.10 / 10 | 0.00 / 2.1 / 0.10 / 10 | 0.00 / 2.2 / 0.09 / 9 | 0.00 / 2.4 / 0.09 / 9 | 0.00 / 2.3 / 0.11 / 9 | 0.00 / 2.5 / 0.11 / 10 |
| 200 | 0.00 / 2.4 / 0.13 / 10 | 0.00 / 2.4 / 0.11 / 11 | 0.00 / 2.3 / 0.10 / 9 | 0.00 / 2.4 / 0.09 / 10 | 0.00 / 2.4 / 0.11 / 10 | 0.00 / 2.4 / 0.11 / 12 |
| 250 | 0.00 / 2.8 / 0.16 / 11 | 0.00 / 2.5 / 0.11 / 12 | 0.00 / 2.5 / 0.10 / 10 | 0.00 / 2.6 / 0.10 / 12 | 0.00 / 2.6 / 0.13 / 11 | 0.00 / 2.8 / 0.13 / 14 |

`hw_size4_fit` shoe, 1-tick delay:

| Force (N) | tracker FSQ | tracker SA | adapter FSQ | adapter SA | profile FSQ | profile SA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.00 / 3.0 / 0.22 / 11 | 0.00 / 3.4 / 0.23 / 11 | 0.00 / 3.1 / 0.20 / 10 | 0.00 / 2.7 / 0.18 / 10 | 0.00 / 2.0 / 0.11 / 10 | 0.00 / 2.1 / 0.11 / 9 |
| 150 | 0.00 / 3.8 / 0.29 / 14 | 0.00 / 3.8 / 0.27 / 13 | 0.00 / 3.5 / 0.21 / 11 | 0.00 / 3.6 / 0.20 / 11 | 0.00 / 2.4 / 0.13 / 10 | 0.00 / 2.5 / 0.11 / 11 |
| 200 | 0.12 / 4.1 / 0.26 / 22 | 0.00 / 4.4 / 0.33 / 17 | 0.00 / 3.2 / 0.20 / 13 | 0.00 / 3.3 / 0.19 / 13 | 0.00 / 2.4 / 0.13 / 12 | 0.00 / 2.4 / 0.12 / 13 |
| 250 | 0.06 / 4.0 / 0.30 / 17 | 0.06 / 4.3 / 0.31 / 18 | 0.00 / 3.3 / 0.21 / 14 | 0.00 / 3.1 / 0.20 / 15 | 0.00 / 2.4 / 0.12 / 13 | 0.00 / 2.4 / 0.13 / 15 |

### Evaluation evidence

`evidence/eval6/` on each SA run branch holds `outputs/` (`sim_grid6.json`, `stress_report.json`,
contact-quality `summary.json`/`windows.jsonl` and renders, push summaries, logs and `info.txt`
with the checkpoint hash and source revision), the scripts (`eval6.sh`, `eval6_rest.sh`,
`sim_grid6.py`, `table6.py`, `stand_natural.json`), `tables.md` and a SHA-256 manifest. Commits:
`run/sa-push-tracker` `f20aef977003`, `run/sa-push-adapter` `ee4e96881501`,
`run/sa-push-adapter-profile` `bbbda831f46a`.

For the two adapters, the contact-quality and push steps of `eval6.sh` ran in parallel
(`eval6_rest.sh`, same commands and outputs). The stress step was restarted with 32 threads after
its first process was killed with its parent shell. The tracker ran `eval6.sh` unmodified with
12 threads.

## Miniverse

Every run is a local Miniverse run. Each final published checkpoint was opened in the served
training view (miniverse source build `4005d55`, 0.9.3). The view cycled all 16 motion-switcher
commands and acknowledged every one, and the RRD was saved through the server into the run's
`recordings/`. `evidence/miniverse/` on each run branch holds `run.json`, the configs, metric
segments, recordings, the training log, the exercise output and a SHA-256 manifest.

| Run | Step | Native sha256 | ONNX sha256 | Parity (max abs position target / latent) | Closed loop | Recording | Evidence commit |
| --- | ---: | --- | --- | ---: | ---: | --- | --- |
| `sa-push-tracker` | 10000 | `f20dd09fa60d3755…` | `09a28f7c93c13980…` | 1.5e-6 / 1.3e-6 | 16/16 | `09d396d4-…` | `a3a378dea079` |
| `sa-push-adapter` | 10000 | `41f58d28e91e8a92…` | `91863fd989b15fde…` | 1.7e-6 / 2.4e-6 | 16/16 | `226837ab-…` | `aab120daac20` |
| `sa-push-adapter-profile` | 10000 | `aca4414d2b486b3a…` | `9b239fb21589db95…` | 1.4e-6 / 2.4e-6 | 16/16 | `838423e1-…` | `142c4dfe1c5b` |

Parity compares native PyTorch with ONNX Runtime on CPU over 32 samples; the exported `latent`
output is the base tracker's 32-D latent. Closed loop runs the bundle's own `policy.py` and ONNX
model on its MJCF for every switcher motion (training-code action difference ≤ 6.2e-6). Every
exercise acknowledged 16/16 commands with no viewer errors (6513, 4928 and 4604 recorded
frames).

Because hosts were lost, each Miniverse run directory starts at the step its last host resumed
from. The tracker's resumed at 2500 and publishes 3000–10000; the adapter's at 500 (1000–10000);
the profile adapter's at 5000 (5000–10000, where 5000 is the re-exported HF native policy). The earlier native checkpoints and
metrics are on the HF branches. Lean local copies (no resumable state) are in `runs/<run>/`,
served with `miniverse serve runs --port 8793` (loopback).

## Compute

Vast RTX 5090 instances, all labelled `sa-*`, all destroyed; `vastai show instances` lists no
`sa-*` instance. Total charge from Vast invoices for my instances: **about $8.0** (budget $25).

| Instance | Use | Pricing | Outcome |
| --- | --- | --- | --- |
| 64291461 (2x, BC) | first smoke runs | spot $1.012 | taken by an on-demand renter, destroyed |
| 64295753 (Texas) | smoke runs | spot $0.43 | taken, destroyed |
| 64301275 (Japan) | smoke4, resume validation, `sa-push-tracker` 0–2550 | spot $0.521 | taken at about 2550, destroyed |
| 64306464 (Alberta) | setup only | spot $0.271 | taken, destroyed |
| 64308890 (Texas) | HF-resume and adapter smokes, `sa-push-tracker` 2500–10000, tracker evaluation, `sa-push-adapter-profile` 0–5100 | spot $0.307, one bump to $0.35 | interrupted once (came back with its disk), taken at about 5100, destroyed |
| 64316789 (Denmark), 64323090 (Quebec), 64325885 (Sweden), 64329956 (South Korea) | adapter hosts | spot $0.154–0.46 | taken during setup or compile, destroyed |
| 64331138 (South Korea) | `sa-push-adapter` 500–10000 and its evaluation | on-demand $0.556 | destroyed when done |
| 64334071 (South Korea) | `sa-push-adapter-profile` 5000–10000 and its evaluation | on-demand $0.556 | destroyed when done |

On-demand renters took nine spot instances in about nine hours. A bid bump cannot win back a
machine an on-demand renter holds. Each loss cost about 15 minutes of setup and 25 minutes of cold
`torch.compile`. After the seventh, the two remaining adapter runs (about 1.5 h each) moved to
capped on-demand hosts. That deviates from the spot default for runs under 12 h, and was the
cheaper way to finish.

HF storage: private `dollhouserobotics/super-adapter` (verified `private=True`), one
`run/<run>` branch per run, never `main`. Each checkpoint is a SHA-256-manifested snapshot with
`complete.json` before `latest.json` advances. The smoke branches (`run/smoke*-…`) hold the
validation runs.

## Limitations

- One seed per arm, as in Phase 6. Differences of a few centimetres of drift or a few hundredths
  of quality are within what a second seed could move.
- Interrupted runs resumed without replay and with fresh simulator episodes. They are not
  bit-identical to an uninterrupted run; the Phase 6 FSQ runs had fewer interruptions.
- Every evaluation is native MuJoCo with PyTorch policies, plus training-time ONNX parity and
  the browser-view exercise of the published ONNX checkpoints. Nothing has run on the robot, and
  nothing was deployed.
- Contact quality covers 60 jump, locomotion and basic windows, not crawls or get-ups, matching
  Phase 6.
- The Stage 1.5/Stage 2 token prior needs discrete codes and is out of scope; this comparison
  says nothing about how well a continuous-latent tracker would teach a prior.
