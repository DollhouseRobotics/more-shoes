# Stage 1b World Adapter & Sneaker Adaptation Ablations

> Historical `gpc-mjlab` record, copied unchanged at `75625da`. It describes the FSQ (16x7) tracker and `gpc-mjlab` paths and commands (`src/gpc_mjlab`, `gpc-*` entry points); in this repository the package is `src/super_adapter`, the entry points are `sa-*`, and the tracker uses SuperMimic's continuous 32-D latent ([stage1-spec.md](stage1-spec.md)).

## Summary

We implemented and validated a two-stage **SuperMimic × Any2Track × SHOES** World Adapter pipeline (`Stage1AdapterTrainer`) on the 25-DoF Dollhouse G1 humanoid (`head_pan_joint` and `head_tilt_joint` fixed) trained on the 4-dataset union (`bones-15h-basic`, `bones-advanced`, `bones-floor`, `g1-getups`: 24,467 clips / 55.77 h, `qposSha256=5ac0455d89fe...`, `qvelSha256=f1b77659098e...`, `clipsSha256=ee8c1d785ff4...`).

All Stage 1b World Adapters keep the Stage 1a clean-sim `Tracker` (`encoder`, 16×7 `FSQ`, `decoder`, and normalizers) **100% frozen**, consume **zero state-estimation observations** (`q - q_def, q̇, ω, g, a_prev` only), and remain **drop-in compatible with Stage 2** generative prior training and ONNX export.

**Grand Champion (`p4-champ-anyadapter`, 10,000 iters)**:
- Recipe: Frozen Stage 1a `B0` + **`AnyAdapter`** residual-block decoder adapter + **Dual World Model** (`W_priv` BPTT + `W_id` with `id_model_window=8`, detached `e_t`) + **`adapter_history=40` (0.8 s)** + **Full `D3` sneaker/sim-to-real DR** (`shoe_probability=0.75`, `shoe_solref`, `actuator_friction`, `action_delay_max=2`, `push_interval_s=5.0, push_vel_max=0.6`, `lift_encoder_ref=false`).
- Cuts noisy 10 s standing drift in **`compound_sneaker`** from **`304.9 cm` (`B0`) → `2.2 cm`** (**139× reduction**), beating both single-stage retraining (`B1`: `3.2 cm`) and unfrozen full fine-tuning (`B2`: `2.8 cm`).
- Cuts held-out OOD **`drop_16mm_ood`** drift from **`111.5 cm` (`B0`) → `3.8 cm`** (2× better than `B1` `7.6 cm`, 3.4× better than `B2` `12.9 cm`).
- Achieves **100.0% tracking success across all 14 stress conditions** (`50.4 mm` compound body pos error) and **100.0% Contact-Quality pass rate** with zero missed visible flights (`0.834` bare / `0.835` running sneaker / `0.828` chunky sneaker — matching unfrozen full fine-tune `B2` and beating `B1` by `+0.017` bare / `+0.013` chunky).
- Verified end-to-end **Stage 2 compatibility** (`p4-stage2-compat-smoke`): `0 / 1,873` closed-loop token mismatches, `3.81e-6` max action diff vs PyTorch, `13.34 ms/step` 4-thread CPU ONNX Runtime latency.

## Complete 21-Run Ablation Matrix (Phases 0–4)

All stress numbers are noisy 10 s standing pelvis XY drift (cm, ↓), compound standing target-rate fast RMS jitter (rad/s, ↓), 14-condition mean tracking success (%, ↑), compound tracking body-position error (mm, ↓), and 60-window `gpc-evaluate-contact-quality` mean quality (↑; 100% pass rate unless noted).

| Phase | Run ID | Description | Bare | Drop12 | Drop16 OOD | Sol10 OOD | Del2 OOD | Comp OOD | Push | Jitter | Track % | Comp Err | CQ-Bare | CQ-Chunky | S2 Compat | HF Verified Commit (`run/<id>`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| P0 | `p0-b0-clean-s1a` | Clean nominal Stage 1a base (7k) | 9.7 | 77.7 | 111.5 | 651.9 | 17.8 | 304.9 | 20.1 | 2.78 | 97.2 | 93.5 | **0.841** | 0.772 | Yes | `d3bb8a4bdb9e` (7001) |
| P0 | `p0-b1-single-dr-shoes` | 1-stage full DR + expanded shoes (7k) | **2.3** | 2.9 | 7.6 | **2.7** | 2.0 | 3.2 | 7.9 | **0.68** | 97.2 | 48.9 | 0.817 | 0.815 | No | `899b19d0479f` (7000) |
| P0 | `p0-b2-full-ft` | Stage 1a `B0` → full fine-tune (+4k) | 4.1 | 5.4 | 12.9 | 3.4 | 2.8 | 2.8 | 8.4 | 0.75 | 99.8 | **48.3** | 0.834 | 0.828 | No | `c01ece7ab9de` (11000) |
| P1 | `p1-a1-anyadapter` | `anyadapter`, H=80, dual N=16 (4k) | 4.4 | 2.2 | 6.8 | 4.4 | 2.1 | 2.2 | 10.7 | 0.80 | **100.0** | 50.4 | 0.827 | 0.827 | Yes | `9c79fae16287` (4000) |
| P1 | `p1-a2-shoes-film` | `shoes_film` (α=0.5), H=80 (4k) | 5.2 | 3.8 | 16.3 | 4.4 | 4.2 | 6.6 | 11.9 | 0.74 | 99.8 | 53.7 | 0.835 | 0.823 | Yes | `cbb1cbf88bcd` (4000) |
| P1 | `p1-a2b-shoes-film-obs` | `shoes_film_obs` (α=0.5), H=80 (4k) | 6.6 | 4.7 | 9.4 | 5.8 | 2.2 | 2.8 | 8.4 | 0.91 | **100.0** | 50.2 | 0.833 | **0.831** | Yes | `2b4fe8aa0301` (4000) |
| P1 | `p1-a3-lora` | `lora` (r=64), H=80 (4k) | 4.2 | 3.7 | 6.2 | 4.6 | 2.4 | 2.5 | 7.6 | 0.70 | **100.0** | 52.9 | 0.824 | 0.830 | Yes | `877968a575f6` (4000) |
| P1 | `p1-a4-action-residual` | `action_residual`, H=80 (4k) | 4.3 | 8.7 | 25.8 | 4.0 | 4.6 | 13.3 | 10.0 | 1.15 | 99.2 | 57.3 | 0.824 | 0.816 | Yes | `0b39053182c4` (4000) |
| P2 | `p2-w2-unified` | `unified` (`W_id` only, no `W_priv`) (4k) | 5.2 | 20.8 | 106.7 | 5.0 | 4.4 | 391.6 | 51.6 | 6.02 | 83.9 | 88.5 | 0.780 | 0.771 | Yes | `d23d2c4112cb` (4000) |
| P2 | `p2-w3-dual-joint` | `dual` + joint BPTT grads into `φ` (4k) | 5.3 | 3.8 | 5.8 | 5.7 | 2.4 | 2.7 | 9.9 | 0.83 | 99.8 | 52.8 | 0.827 | 0.822 | Yes | `293f13907fef` (4000) |
| P2 | `p2-w4-bptt-only` | `bptt_only` (no `W_id`) (4k) | 4.8 | **2.1** | 5.6 | 4.5 | 2.6 | 2.9 | 8.9 | 0.86 | **100.0** | 50.2 | 0.823 | 0.826 | Yes | `b0cd4b9a6a54` (4000) |
| P2 | `p2-w5a-rma` | `rma` (privileged context reg.) (4k) | 6.3 | 4.3 | 3.6 | 4.3 | 2.8 | 2.0 | 8.3 | 0.71 | **100.0** | 51.3 | 0.822 | 0.827 | Yes | `ef45424cdd2b` (4000) |
| P2 | `p2-w5b-n8` | `dual`, `W_id` `N=8` (4k) | 3.1 | 2.5 | 4.4 | 3.4 | **1.8** | 2.2 | 10.8 | 0.79 | **100.0** | 51.7 | 0.831 | 0.829 | Yes | `3fef9a2b30f1` (4000) |
| P3 | `p3-h10` | `adapter_history=10` (0.2 s) (4k) | 4.0 | 2.8 | 5.6 | 3.9 | 2.2 | 2.6 | 9.6 | 0.87 | **100.0** | 51.4 | 0.822 | 0.834 | Yes | `fa6394c79f38` (4000) |
| P3 | `p3-h40` | `adapter_history=40` (0.8 s) (4k) | 4.9 | 2.6 | **3.2** | 4.6 | 1.9 | 2.2 | **5.9** | 0.79 | 99.8 | 52.1 | 0.821 | 0.828 | Yes | `849d295b9d08` (4000) |
| P3 | `p3-d0-shoes-only` | Shoes only (no solref/fric/delay/push) (4k) | 3.3 | 2.3 | 7.0 | 3.0 | 4.6 | **1.7** | 12.0 | 0.80 | 99.2 | 53.3 | 0.830 | 0.813 | Yes | `c153a47c41e9` (4000) |
| P3 | `p3-d1-solref` | Shoes + `shoe_solref` (4k) | 3.5 | 2.4 | 4.2 | 3.6 | 4.1 | 1.9 | 9.0 | 0.78 | 99.4 | 51.4 | 0.833 | 0.824 | Yes | `c86a94fc46e1` (4000) |
| P3 | `p3-d2-fric-delay` | + `actuator_friction` + `delay_max=2` (4k) | 3.9 | 2.7 | 4.8 | 3.4 | 1.9 | 2.2 | 11.5 | 0.79 | 98.8 | 53.5 | 0.824 | 0.830 | Yes | `2dd60d8f908b` (4000) |
| P3 | `p3-z2-lift` | `lift_encoder_ref=true` (4k) | 5.2 | 3.5 | 10.9 | 4.5 | 2.8 | 2.3 | 7.7 | 0.81 | 99.8 | 48.5 | 0.829 | 0.827 | Yes | `a80b9696ff96` (4000) |
| **P4** | **`p4-champ-anyadapter`** | **`AnyAdapter + Dual N=8 + H=40 + D3` (10k) ★** | 3.9 | 2.6 | **3.8** | 3.3 | **1.9** | **2.2** | 9.7 | 0.76 | **100.0** | 50.4 | **0.834** | **0.828** | **Yes** | **`0775bfbe0863` (10000)** |
| P4 | `p4-champ-lora` | `LoRA r=64 + Dual N=8 + H=40 + D3` (10k) | 4.1 | 5.3 | 8.1 | 4.0 | 2.8 | 4.3 | 8.1 | 0.74 | 99.6 | 51.0 | 0.827 | 0.823 | Yes | `08b540509475` (10000) |

## Per-Category Contact-Quality (`gpc-evaluate-contact-quality`, 60 windows)

| Model | Shoe | Category | Windows | Pass Rate | Quality | Track | Contact | Missed Visible Flights |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `p0-b0-clean-s1a` | bare | jump | 17 | 100.0% | 0.826 | 0.846 | 0.976 | 0 |
| `p0-b0-clean-s1a` | bare | locomotion | 29 | 100.0% | 0.830 | 0.831 | 0.999 | 0 |
| `p0-b0-clean-s1a` | bare | other/basic | 14 | 100.0% | 0.883 | 0.883 | 1.000 | 0 |
| `p0-b0-clean-s1a` | chunky_sneaker | jump | 17 | 100.0% | 0.734 | 0.768 | 0.955 | 0 |
| `p0-b0-clean-s1a` | chunky_sneaker | locomotion | 29 | 100.0% | 0.767 | 0.770 | 0.995 | 0 |
| `p0-b0-clean-s1a` | chunky_sneaker | other/basic | 14 | 100.0% | 0.827 | 0.827 | 1.000 | 0 |
| `p4-champ-anyadapter` | bare | jump | 17 | 100.0% | 0.804 | 0.819 | 0.982 | 0 |
| `p4-champ-anyadapter` | bare | locomotion | 29 | 100.0% | 0.825 | 0.826 | 0.999 | 0 |
| `p4-champ-anyadapter` | bare | other/basic | 14 | 100.0% | 0.886 | 0.886 | 1.000 | 0 |
| `p4-champ-anyadapter` | running_sneaker | jump | 17 | 100.0% | 0.815 | 0.835 | 0.975 | 0 |
| `p4-champ-anyadapter` | running_sneaker | locomotion | 29 | 100.0% | 0.830 | 0.830 | 0.999 | 0 |
| `p4-champ-anyadapter` | running_sneaker | other/basic | 14 | 100.0% | 0.872 | 0.872 | 1.000 | 0 |
| `p4-champ-anyadapter` | chunky_sneaker | jump | 17 | 100.0% | 0.809 | 0.833 | 0.970 | 0 |
| `p4-champ-anyadapter` | chunky_sneaker | locomotion | 29 | 100.0% | 0.821 | 0.821 | 0.999 | 0 |
| `p4-champ-anyadapter` | chunky_sneaker | other/basic | 14 | 100.0% | 0.865 | 0.865 | 1.000 | 0 |

## Key Engineering & Scientific Conclusions

1. **Why sneakers break bare-foot trackers**: Rigid flat sole blocks barely hurt `B0` (`4–7 cm` drift), whereas sneaker heel–toe drop (`drop_12mm` = `77.7 cm`, `drop_16mm_ood` = `111.5 cm`), EVA foam compliance (`solref_0.10s_ood` = `651.9 cm`), payload shift (`133.7 cm`), and compound real-world sneaker stress (`304.9 cm`) destabilize it severely.
2. **Deep frozen-base modulation beats output residuals**: `AnyAdapter` (`2.2 cm` compound) and `LoRA` (`2.5 cm` at 4k) decisively outperform additive `action_residual` (`13.3 cm` compound, `25.8 cm` drop16). At 10k iterations, `AnyAdapter` pulls cleanly ahead of `LoRA` (`2.2` vs `4.3 cm` compound, `3.8` vs `8.1 cm` drop16, `0.834/0.828` vs `0.827/0.823` CQ).
3. **Asymmetric privileged BPTT (`W_priv`) is essential**: Removing `W_priv` (`W2 unified`) collapses to `391.6 cm` drift (`83.9%` track) due to model exploitation during 32-step imagination. Shorter `W_id` rollouts (`N=8`) with detached `e_t` outperform `N=16` and joint BPTT gradients.
4. **History length `H=40` (0.8 s) is optimal**: Shorter `H=10` increases jitter (`0.87`), longer `H=80` slows impulse/OOD adaptation (`10.7 cm` push, `6.8 cm` drop16), whereas `H=40` cuts both nearly in half.
5. **Blind `Z1` (`lift_encoder_ref=false`) wins**: Outperforms `Z2` on standing drift (`6.8` vs `10.9 cm` drop16) while requiring zero shoe-height measurement on real hardware.
6. **Stage 2 end-to-end compatibility verified**: `p4-stage2-compat-smoke` trained 60 iterations on the frozen `H=40` `AdaptedTracker` (`heldout_train/token_accuracy: 0.0003 → 0.1342`), exported ONNX opset 18 (`13.34 ms/step` 4-thread CPU ORT), and passed closed-loop native MuJoCo verification (`0 / 1,873` token mismatches, `3.81e-6` max action diff, `75%` 3 s survival).

## Compute & Durability Accounting

- **Private Hugging Face model repository**: `dollhouserobotics/dollhouse-g1-25dof-world-adapter` (`private=True`), 21/21 branches (`run/<run-id>`) verified with SHA-256 manifests.
- **Vast.ai instances used (all destroyed)**:
  - `63760620` (`2× RTX 5090` spot, `$1.098/h`, ~1.7 h, ~$1.87) — destroyed.
  - `63772700` (`2× RTX 5090` spot, `$0.948/h`, ~0.6 h, ~$0.57) — destroyed.
  - `63776691` (`4× RTX 5090` on-demand, `$2.327/h`, ~6.7 h, ~$15.59) — destroyed.
  - **Total estimated Vast spend**: **~$18.03** across all 21 training runs, 21 full 14-condition stress + Contact-Quality evaluations, Stage 2 compatibility validation, and 5 EGL color rollout videos.
- **ONNX export parity (`p4-champ-anyadapter` `step=10000`)**: `max_abs_position_targets = 1.49e-6`, `0 / 32` FSQ code mismatches.

## Phase 5: Sneaker stutter on g1-2 → rocker-sole fine-tune (2026-12-04)

### Hardware finding

On g1-2, the deployed `p4-champ-anyadapter` standing controller still stepped forward in
sneakers, including with the fb6263fd08 runtime (`tau_ff` for targets beyond joint limits).
The runtime forensics are in `dollhouse-runtime/hw-logs/2026-12-04-rerun/summary.md`.

- In HoldPose, sneaker pitch is +4.0 to +4.2°, against −0.24° bare.
- Every stepping burst follows about 1 s of pitch rising from roughly 0.9° to 2.5°. Over that
  second, ankle pitch angle changes by at most 0.0006 rad while ankle torque rises to 13–19 Nm:
  the foot is rolling over its front support edge. The clamp was not the cause.

### Sim system identification (native MuJoCo, deployment-matched)

The check reproduces the deployed setup:

- the champion `AdaptedTracker` with the deployed `z_stand`, read from the robot ONNX
- `stand_natural.json` pose, held stiffly for 0.2 s on the shoe wedge, then handed to the policy
- 1-tick action delay, training-scale sensor noise and no target clamp
- 15 s of standing, measuring pelvis XY drift, stepping-burst fraction (leg dq RMS > 0.1 rad/s),
  steady ankle torque and the front margin of the centre of pressure (CoP)

A shortened forefoot (`toe_m < 0`) is a proxy for a rocker / toe-spring sole. With heel drop it
reproduces the hardware signature. The table shows champion results at nominal ankle gains.
`s8` is an 8 mm soft sole contact (`solimp` width).

| Shoe (sole 30 mm, heel +10 mm, width +10 mm, 0.4 kg) | Drift (cm) | Burst fraction | Ankle torque (Nm) | CoP front margin (cm) |
| --- | ---: | ---: | ---: | ---: |
| Bare | 2.4 | 0.09 | 5.6 | 9.7 |
| Drop 16 mm, toe +25 mm (extended) | 1.1 | 0.05 | 11.0 | 8.9 |
| Drop 16 mm, toe −20 mm | 31.4 | 0.22 | 13.3 | 3.0 |
| Drop 16 mm, toe −20 mm, s8 | 151.1 | 0.67 | 13.2 | 1.7 |
| Drop 10 mm, toe −20 mm, s8 | 71.4 | 0.52 | 13.2 | 1.8 |
| Drop 22 mm, toe −20 mm | 145.5 | 0.62 | 13.8 | 4.3 |
| Drop 16 mm, toe −45 mm | 432.7 | 1.00 | 9.8 | 0.3 |

How the reproduction lines up with the hardware:

- The toe −20 mm cases match the hardware: a constant ankle angle of about −0.13 rad and 13 Nm
  of ankle torque, with the CoP within 2–3 cm of the front support edge.
- An extended toe is stable at every drop up to 22 mm.
- Lowering ankle kp alone (0.6×) does not match the hardware ankle angle.

Training had only sampled `toe_m ∈ [0, 0.04]` and `drop_m ∈ [0, 0.012]`, so the champion had
never seen a forefoot shorter than the bare foot.

### Change (uncommitted at time of writing; base 022c2a8)

- `Stage1Cfg.shoe_ranges`: per-key `[lo, hi]` overrides of `shoes.RANGES` for training shoes,
  validated against the known keys. The default `{}` leaves behaviour unchanged.
  - Negative `toe_m` shortens the flat sole ahead of the ankle.
  - Context normalization keeps the `shoes.RANGES` bounds, so overridden values extrapolate.
  - It is passed through `real_env` → `env_cfgs` → `tracking_env_cfg` → `PhysicsRandomization`.
- A scratch GPU probe checked the Warp capsule geometry for the most negative sampled toe
  (−44.9 mm). It matched native `shoes.apply_shoe` within 1.35e-8 m.
- `Stage1AdapterTrainer.load_init` also restores `W_id` (and the RMA head) with its optimizer
  for `init_from` fine-tunes, and re-freezes the base tracker.
- New `default_stress_conditions()` rows, all with 1-tick delay:
  - `rocker_t20_d10_delay1`
  - `rocker_t20_d16_delay1_hw` (the hardware-matched shoe)
  - `rocker_t45_d10_delay1_ood`

### Runs

All runs are `init_from` the champion's step-10000 lean resumable state, with replay refilled
by collection. They reuse the champion's exact `Stage1Cfg` from its `run.json`, use the frozen
B0 base (step 7001) and train +4,000 iterations to step 14000, with `resume_interval=500`.

| Run | Delta | Seed | HF branch, last verified commit (step) |
| --- | --- | ---: | --- |
| `p5-ft-rocker45` | `shoe_ranges = {toe_m: [−0.045, 0.04], drop_m: [0, 0.020]}` | 1 | `run/p5-ft-rocker45` `7db96e4c2544` (14000) |
| `p5-ft-rocker60` | `shoe_ranges = {toe_m: [−0.060, 0.04], drop_m: [0, 0.025]}` | 1 | `run/p5-ft-rocker60` `1b1e3c12c636` (14000) |
| `p5-ft-control` | none (same +4k iterations, original ranges) | 1 | `run/p5-ft-control` `c5af00378de7` (14000) |
| `p5-ft-rocker45-s2` | rocker45 | 2 | `run/p5-ft-rocker45-s2` `1b2536dbb866` (14000) |

Run environment:

- Hardware: 2× RTX 5090 on Vast, about 2.1 it/s per run (0.45 s per iteration).
- Training-side `init_reference_contacts` takes about 20 min per launch.
- Corpus: the four-dataset union at the same dataset revisions, with `qposSha256 5d6a2f33…`,
  `qvelSha256 c4085be0…` and `clipsSha256 ee8c1d78…`. This is the same corpus B0 recorded.
  The champion's run recorded `5ac0455d…` / `f1b77659…` from the same revisions; the
  difference is float-level resampling on a different host CPU.

### Results

Deployment-matched native sim (`sim_grid.py`), PyTorch policy, drift in cm; `t` is steady
ankle torque in Nm:

| Shoe | Champion | rocker45 @ 11k | rocker45 @ 14k | rocker60 @ 14k |
| --- | ---: | ---: | ---: | ---: |
| Bare | 2.4 (t 5.6) | 2.9 | 2.1 (t 5.4) | 2.3 (t 6.3) |
| d16, toe −20 | 31.4 (t 13.3) | 4.7 | 3.2 (t 4.1) | 2.9 (t 3.6) |
| d16, toe −20, s8 | 151.1 (t 13.2) | 6.5 | 1.5 (t 2.6) | 3.2 (t 2.6) |
| d10, toe −20, s8 | 71.4 | 1.5 | 1.1 | 2.5 |
| d22, toe −20 | 145.5 | 13.0 | 6.8 | 6.3 |
| d16, toe −45 | 432.7 | 27.0 | 8.7 | 10.3 |
| d22, toe −45, s8 | 516.8 | 38.2 | 19.3 | 19.0 |
| d16, toe +25 | 1.1 | 1.5 | 1.6 | 1.3 |

Control and seed replicate, same `sim_grid.py` setup. Each cell is drift in cm, with burst
fraction and steady ankle torque (Nm) in brackets:

| Shoe | Champion (10k) | Control (14k, original ranges) | rocker45 seed 1 | rocker45 seed 2 |
| --- | ---: | ---: | ---: | ---: |
| Bare | 2.4 (0.09, 5.6) | 4.8 (0.07, 7.0) | 2.1 (0.07, 5.4) | 3.7 (0.08, 7.6) |
| d16, toe −20 | 31.4 (0.22, 13.3) | 73.1 (0.47, 13.0) | 3.2 (0.08, 4.1) | 3.1 (0.07, 4.8) |
| d16, toe −20, s8 | 151.1 (0.67, 13.2) | 106.6 (0.59, 13.6) | 1.5 (0.14, 2.6) | 3.3 (0.12, 3.6) |
| d10, toe −20, s8 | 71.4 | 22.9 | 1.1 | 0.8 |
| d22, toe −20, s8 | 220.1 | 225.1 | 7.3 | 9.4 |
| d16, toe −45 | 432.7 | 518.6 | 8.7 | 13.3 |
| d16, toe −45, s8 | 474.6 | 536.1 | 17.5 | 37.9 |
| d16, toe +25 | 1.1 | 3.9 | 1.6 | 0.3 |

The extra iterations alone do not fix the hardware-matched shoes: the control still holds about
13 Nm of ankle torque and steps. Shortened-toe randomization does fix them, and the seed-2
replicate shows the same effect. The −45 mm toe with a soft sole is the least consistent case
between seeds (17.5 vs 37.9 cm).

The same closed loop driven by the exact wrapped runtime ONNX graphs (raw observations,
carried state, 1-tick delay, noise on the raw inputs; scratch `onnx_loop.py`), drift in cm:

| Shoe | Deployed champion graph | rocker45 graph | rocker60 graph |
| --- | ---: | ---: | ---: |
| Bare | 0.8 | 0.8 | 1.9 |
| d16, toe −20 | 124.1 (burst 0.63, t 13.8) | 6.9 (burst 0.09, t 7.5) | 6.0 |
| d16, toe −20, s8 | 222.6 (t 14.3) | 6.2 (t 5.3) | 6.4 |
| d10, toe −20, s8 | 81.7 | 1.9 | 5.7 |
| d22, toe −20 | 216.5 | 10.2 | 8.8 |
| d16, toe −45 | 535.6 | 31.5 | 26.5 |
| d16, toe +25 | 1.1 | 5.6 | 4.7 |

`gpc-evaluate-stress`: noisy 10 s standing drift in cm, plus tracking success where it is
below 1.000. The champion was re-run on the evaluation host and reproduced the earlier host exactly.

| Condition | Champion | Control | rocker45 | rocker45 seed 2 | rocker60 |
| --- | ---: | ---: | ---: | ---: | ---: |
| bare | 3.9 | 4.7 | 3.7 | 3.8 | 2.9 |
| chunky_sneaker | 1.8 | 2.3 | 3.1 | 3.2 | 2.4 |
| drop_16mm_ood | 3.8 | 5.7 | 2.9 | 3.1 | 2.1 |
| solref_0.10s_ood | 3.3 | 4.4 | 3.6 (track 0.979) | 3.6 | 2.9 |
| compound_sneaker | 2.2 | 2.3 | 2.4 | 2.4 | 1.4 |
| push_0.6ms_sneaker | 9.7 | 8.8 | 10.1 | 10.7 | 10.8 |
| rocker_t20_d10_delay1 | 34.2 | 87.5 | 2.7 | 2.9 | 1.6 |
| **rocker_t20_d16_delay1_hw** | **131.0** | **128.2** | **2.2** | **2.2** | **1.6** |
| rocker_t45_d10_delay1_ood | 389.6 | 377.8 | 6.4 | 4.0 | 6.6 |

Contact quality (`gpc-evaluate-contact-quality`, 60 windows, clips jump/walk/jog/run/stand/idle):

- Every model passes every window (100%) on all three shoes, with zero missed visible flights.
- Mean quality, bare / running sneaker / chunky sneaker:
  - champion: 0.833 / 0.835 / 0.828
  - rocker45: 0.832 / 0.835 / 0.829
  - rocker60: 0.831 / 0.829 / 0.822
  - control: 0.837 / 0.836 / 0.830
  - rocker45 seed 2: 0.830 / 0.833 / 0.826

| Model | Shoe | Category | Windows | Pass | Quality | Track | Contact | Missed flights |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `p4-champ-anyadapter` (step 10000, re-run) | bare | jump | 17 | 100.0% | 0.803 | 0.820 | 0.979 | 0 |
| `p4-champ-anyadapter` (step 10000, re-run) | bare | locomotion | 29 | 100.0% | 0.825 | 0.826 | 0.999 | 0 |
| `p4-champ-anyadapter` (step 10000, re-run) | bare | other/basic | 14 | 100.0% | 0.886 | 0.886 | 1.000 | 0 |
| `p4-champ-anyadapter` (step 10000, re-run) | running_sneaker | jump | 17 | 100.0% | 0.814 | 0.835 | 0.975 | 0 |
| `p4-champ-anyadapter` (step 10000, re-run) | running_sneaker | locomotion | 29 | 100.0% | 0.830 | 0.830 | 0.999 | 0 |
| `p4-champ-anyadapter` (step 10000, re-run) | running_sneaker | other/basic | 14 | 100.0% | 0.872 | 0.872 | 1.000 | 0 |
| `p4-champ-anyadapter` (step 10000, re-run) | chunky_sneaker | jump | 17 | 100.0% | 0.809 | 0.833 | 0.971 | 0 |
| `p4-champ-anyadapter` (step 10000, re-run) | chunky_sneaker | locomotion | 29 | 100.0% | 0.821 | 0.822 | 0.999 | 0 |
| `p4-champ-anyadapter` (step 10000, re-run) | chunky_sneaker | other/basic | 14 | 100.0% | 0.865 | 0.865 | 1.000 | 0 |
| `p5-ft-rocker45` | bare | jump | 17 | 100.0% | 0.802 | 0.816 | 0.983 | 0 |
| `p5-ft-rocker45` | bare | locomotion | 29 | 100.0% | 0.825 | 0.826 | 0.999 | 0 |
| `p5-ft-rocker45` | bare | other/basic | 14 | 100.0% | 0.885 | 0.885 | 1.000 | 0 |
| `p5-ft-rocker45` | running_sneaker | jump | 17 | 100.0% | 0.807 | 0.831 | 0.970 | 0 |
| `p5-ft-rocker45` | running_sneaker | locomotion | 29 | 100.0% | 0.829 | 0.830 | 0.998 | 0 |
| `p5-ft-rocker45` | running_sneaker | other/basic | 14 | 100.0% | 0.881 | 0.881 | 1.000 | 0 |
| `p5-ft-rocker45` | chunky_sneaker | jump | 17 | 100.0% | 0.802 | 0.825 | 0.972 | 0 |
| `p5-ft-rocker45` | chunky_sneaker | locomotion | 29 | 100.0% | 0.822 | 0.823 | 0.998 | 0 |
| `p5-ft-rocker45` | chunky_sneaker | other/basic | 14 | 100.0% | 0.875 | 0.875 | 1.000 | 0 |
| `p5-ft-rocker60` | bare | jump | 17 | 100.0% | 0.810 | 0.826 | 0.980 | 0 |
| `p5-ft-rocker60` | bare | locomotion | 29 | 100.0% | 0.822 | 0.823 | 0.998 | 0 |
| `p5-ft-rocker60` | bare | other/basic | 14 | 100.0% | 0.878 | 0.878 | 1.000 | 0 |
| `p5-ft-rocker60` | running_sneaker | jump | 17 | 100.0% | 0.802 | 0.827 | 0.970 | 0 |
| `p5-ft-rocker60` | running_sneaker | locomotion | 29 | 100.0% | 0.820 | 0.821 | 0.998 | 0 |
| `p5-ft-rocker60` | running_sneaker | other/basic | 14 | 100.0% | 0.881 | 0.881 | 1.000 | 0 |
| `p5-ft-rocker60` | chunky_sneaker | jump | 17 | 100.0% | 0.798 | 0.822 | 0.971 | 0 |
| `p5-ft-rocker60` | chunky_sneaker | locomotion | 29 | 100.0% | 0.810 | 0.812 | 0.997 | 0 |
| `p5-ft-rocker60` | chunky_sneaker | other/basic | 14 | 100.0% | 0.875 | 0.875 | 1.000 | 0 |

### Robot candidate

`p5-ft-rocker45` step 14000 is the candidate. It fixes the hardware-matched sneaker as well as
rocker60, and keeps the champion's contact quality in every category. rocker60 loses 0.011 in
chunky-sneaker locomotion. The seed-2 replicate reproduces the stress-harness fix (2.2 cm on
`rocker_t20_d16_delay1_hw`); the control does not (128.2 cm).

- Native policy: sha256 `024b38c1…`.
- Robot graph, exported with dollhouse-runtime `tools/onnx-wrap/export_world_adapter_stand.py`:
  `world_adapter_stand_g1_25dof_p5_rocker45.onnx`, sha256 `01b6eb65…`.
  - Same I/O contract and `z_stand` FSQ codes as the deployed graph.
  - ONNX Runtime vs PyTorch max |diff| 2.0e-6.

Miniverse:

- The step-14000 policies were republished from their HF native checkpoints into fresh run
  directories. Each run resumed at 14000 and re-exported the unpublished native policy.
- Training-time export parity: max |position target| 1.5e-6 (rocker45) and 2.0e-6 (rocker60),
  with 0/32 FSQ code mismatches.
- Each checkpoint ran live in the served training view (headless Chromium, `miniverse` 0.9.3
  source build) and cycled all 16 motion-switcher clips with recording on. Every command was
  acknowledged and ticks advanced.
- The complete RRDs were saved through the server:
  - rocker45: `recordings/9d82d5de-5d83-496f-99e9-f0e70aeb1d35.rrd`, 3,038 frames
  - rocker60: `recordings/25602587-b81a-436f-9570-69e2cfba2717.rrd`, 3,100 frames
- The pinned `miniverse-sdk` 0.9.2 server does not ship the RRD writer module
  (`/viewer/assets/wasm/miniverse_rrd.js` returns 404), so it cannot save recordings.
- The republished runs carry only the step-14000 export and standing metrics. The full
  training metrics stream is `checkpoints/step-000000014000/metrics.jsonl` on each HF branch.

### Limitations

- Nothing here has been validated on the robot. The rocker proxy is a capsule-geometry
  shortening of the flat sole, not a measured sneaker.
- The +4° HoldPose pitch in sneakers is not explained by the proxy, which settles at about 1°.
- `push_0.6ms_sneaker` drift is unchanged at about 10 cm.
- rocker45 tracks 97.9% on `solref_0.10s_ood`, against 100% for the champion.
- Shoes with an extended toe drift about 4–5 cm more with the new graphs than with the champion
  (ONNX closed loop).

## Phase 6: profile shoes and push-recovery ablations (2026-12-04/05)

Requests (owner, 2026-12-04):

- Cover the shoe shapes the flat sole cannot represent, using published shoe data rather than
  measured pairs. The robot wears child US 4Y–5Y sneakers (the 2026-12-04 test used size 4).
- Merge main's push-recovery episodes (`4d5ff76`) into this branch.
- Train these checkpoints for sim and robot ablations:
  - a fresh one with the new shoe domains and pushes;
  - two with pushes but no shoe randomization, one with the AnyAdapter and one without it, as
    main is now.

The profile-shoe geometry, ranges and sources are in the spec ("Shoe profile randomization").

### Code (branch `t3/world-adapter-shoe-ablations`, local commits)

| Commit | Change |
| --- | --- |
| `d817510` | Merge `origin/main` at `4d5ff76` (push-recovery episodes). Add profile shoes: `shoe_profile`, `PROFILE_RANGES`, `profile_gauntlet_shoes`, the 10-value shoe context and `init_from` column insertion |
| `647c50e` | Profile-shoe context bounds include the solref entry |
| `7dfedba` | `gpc-evaluate-push` handles Stage 1b adapters (`build_tracker_from_state`, history length), `--shoe` and `--action-delay` |
| `5d61bc1` | `shoes.named_shoes()`: profile-gauntlet shoes in `gpc-evaluate-contact-quality --shoe` and `gpc-evaluate-push --shoe` |
| `3cb01fa` | Fix `shoe_lift`, which found the shoe columns by context width (details below) |

The `shoe_lift` bug: a shoe-less adapter context (actuator-friction and delay columns after
`CONTEXT_DIM`) was read as a 0.9–2.9 m shoe lift. This broke push-episode imagination in
`p6-push-adapter`. The caller now says whether the shoe columns are present (`shoe_context`).

- Probe: the old lift on a 164-wide shoe-less context was 0.92–2.87 m; the new lift is 0.
- The shod path is unchanged (0.030182 m for `hw_size4_fit`).
- Of all HF run branches, only `run/p6-push-adapter` was affected.

The updated `gpc-evaluate-push`, run on bare, undelayed B0, reproduces the previous
evaluator's rows byte for byte.

### Runs

All runs:

- use the four-dataset corpus at the pinned revisions of the earlier phases;
- ran on Vast RTX 5090 hosts with `resume_interval=500`;
- kept lean resumable checkpoints in the private
  `dollhouserobotics/dollhouse-g1-25dof-world-adapter` repository.

The fine-tunes keep the frozen B0 base (step 7001), as in Phase 5. Launch configs are each
branch's `run.json`.

| Run | Recipe | Steps | HF branch, last verified commit |
| --- | --- | ---: | --- |
| `p6-push-tracker2` | Stage 1 tracker as main trains it: B0's config, `nominal_physics=false` and main's push defaults (`push_share` 0.05→0.2 over 3k iterations, 100→250 N); no adapter, no shoes | 10000 | `run/p6-push-tracker2` `0aa1ae862f4f` |
| `p6-push-adapter2` | Champion AnyAdapter recipe (H=40, dual world model) on frozen `p6-push-tracker2` with main's push defaults; no shoe randomization (`shoe_probability=0`, no shoe context); the other sim-to-real DR kept | 10000 | `run/p6-push-adapter2` `8a4038292ad9` |
| `p6-push-adapter-profile` | The same plus profile shoes (`shoe_profile`, p=0.75, `EDGE_TIPS`) | 10000 | `run/p6-push-adapter-profile` `c5004a1e6c94` |
| `p6-ft-profile` | rocker45 step 14000 +4k on profile shoes, default `tip_m`, no pushes | 18000 | `run/p6-ft-profile` `657a98e0753c` |
| `p6-ft-profile-s2` | The same, seed 2 | 18000 | `run/p6-ft-profile-s2` `146f416f8f47` |
| `p6-ft-mix` | rocker45 step 14000 +4k on profile shoes with `EDGE_TIPS`, no pushes | 18000 | `run/p6-ft-mix` `0ae9d4e83bcc` |
| `p6-ft-mix-s2` | The same, seed 2 | 18000 | `run/p6-ft-mix-s2` `fb60a53e0971` |
| `p6-ft-rocker45-ctl` | Matched control: rocker45 +4k with its own ranges, no pushes | 18000 | `run/p6-ft-rocker45-ctl` `6db5c5ce9e3f` |

Abandoned runs, kept for the record:

- `run/p6-push-tracker` (steps 3 and 1000): CUDA OOM in the probe tick at iteration 1000,
  because the launch set `probe_share=0.15`. The spec keeps the probe off, and B0, the champion
  and rocker45 all ran with 0. Relaunched as `p6-push-tracker2`.
- `run/p6-push-adapter`: hit the `shoe_lift` bug. Imagined return was 0.03 at iteration 890,
  against 6.2 for the fixed `p6-push-adapter2` at iteration 80.

`EDGE_TIPS` (`shoe_ranges = {tip_m: [−0.045, 0.06]}`): `p6-ft-profile` and its seed replicate
lost rocker45's robustness on the abrupt-edge hardware proxy (below). The default `tip_m` range
(25–60 mm) has no sole that ends at the apex. The later runs widen it, so about 25% of shoes end
at the apex and about 45% keep a rocker longer than 40 mm.

### Evaluation

`eval6.sh` ran on a CPU host at source revision `3cb01fa`, with PyTorch policies:

- `sim_grid6.py`: the Phase 5 deployment-matched standing loop (noise, 1-tick delay, 15 s) on
  bare feet, the hardware edge proxy `hw_edge_t20_d16` (toe −20 mm, drop 16 mm; `_s8` adds an
  8 mm soft contact) and the six profile-gauntlet shoes. Each cell is drift in cm (burst
  fraction).
- `gpc-evaluate-stress` with the default conditions, including the profile shoes with a
  1-tick delay. Each cell is noisy 10 s standing drift in cm, with tracking success when it is
  below 1.
- `gpc-evaluate-contact-quality`:
  - shoes: bare, `running_sneaker` and `hw_size4_fit`;
  - windows: clips matching jump, walk, jog, run, stand and idle (60 windows);
  - categories: jump (17), locomotion (29) and other/basic (14).
- `gpc-evaluate-push`: 4 standing poses × 100/150/200/250 N × 4 directions. Bare without
  delay, and `hw_size4_fit` with a 1-tick delay. Each cell is fall rate / touchdowns / foot slide
  in the window (m) / peak tilt (°), over 16 pushes per force.

#### Push ablation arms (pushes ± AnyAdapter ± shoes)

Standing gauntlet (`sim_grid6`):

| Shoe | B0 | Champion | push-tracker | push-adapter | push-adapter-profile |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bare | 3.4 (0.00) | 2.4 (0.09) | 3.6 (0.09) | 3.7 (0.06) | 3.7 (0.12) |
| `hw_edge_t20_d16` | 417.8 (1.00) | 31.4 (0.22) | 303.6 (1.00) | 368.4 (1.00) | 14.3 (0.14) |
| `hw_edge_t20_d16_s8` | 434.8 (1.00) | 151.1 (0.67) | 349.3 (1.00) | 409.1 (1.00) | 16.8 (0.19) |
| `hw_size4_fit` | 62.6 (0.47) | 1.3 (0.04) | 120.7 (0.95) | 111.3 (0.88) | 2.3 (0.16) |
| `cushioned_rocker` | 91.2 (0.60) | 2.9 (0.34) | 185.6 (0.94) | 139.5 (0.87) | 2.4 (0.24) |
| `extreme_rocker_ood` | 319.8 (1.00) | 157.5 (0.76) | 357.3 (1.00) | 411.4 (1.00) | 9.8 (0.04) |

Stress harness, selected conditions:

| Condition | B0 | Champion | push-tracker | push-adapter | push-adapter-profile |
| --- | ---: | ---: | ---: | ---: | ---: |
| `compound_sneaker` | 305.5 (track 0.917) | 2.2 | 68.4 (track 0.958) | 44.8 (track 0.979) | 2.9 |
| `delay_2tick_ood` | 17.8 (track 0.896) | 1.9 | 196.3, falls 0.40 (track 0.729) | 3.5 | 3.2 (track 0.979) |
| `solref_0.10s_ood` | 526.0 | 3.3 | 53.8 (track 0.979) | 30.8 (track 0.979) | 2.2 |
| `rocker_t20_d16_delay1_hw` | 457.6 (track 0.917) | 131.0 | 241.4 (track 0.979) | 211.9 | 2.4 (track 0.979) |
| `profile_hw_size4_fit_delay1` | 68.0 (track 0.958) | 2.2 | 94.8 | 92.9 | 2.9 (track 0.979) |
| `push_0.6ms_sneaker` | 20.1 | 9.7 | 12.7 | 11.3 (track 0.979) | 6.4 (track 0.979) |

Contact quality: every model passes every window, with no missed visible flights. Each cell is
quality (track / contact):

| Model | Shoe | Jump | Locomotion | Other/basic |
| --- | --- | ---: | ---: | ---: |
| push-tracker | bare | 0.823 (0.824 / 0.999) | 0.826 (0.826 / 1.000) | 0.883 |
| push-tracker | `hw_size4_fit` | 0.773 (0.774 / 0.998) | 0.785 (0.786 / 1.000) | 0.769 |
| push-adapter | bare | 0.816 (0.819 / 0.996) | 0.823 (0.826 / 0.997) | 0.879 |
| push-adapter | `hw_size4_fit` | 0.776 (0.778 / 0.998) | 0.793 (0.793 / 1.000) | 0.764 |
| push-adapter-profile | bare | 0.809 (0.811 / 0.998) | 0.812 (0.812 / 1.000) | 0.886 |
| push-adapter-profile | `hw_size4_fit` | 0.827 (0.827 / 0.999) | 0.818 (0.818 / 1.000) | 0.873 |
| Champion | `hw_size4_fit` | 0.822 (0.834 / 0.986) | 0.831 (0.832 / 0.999) | 0.856 |

Push recovery:

| Force | B0 | Champion | push-tracker | push-adapter | push-adapter-profile |
| --- | ---: | ---: | ---: | ---: | ---: |
| bare 200 N | 0.00 / 3.9 / 0.56 / 17 | 0.00 / 4.1 / 0.30 / 15 | 0.00 / 2.4 / 0.13 / 10 | 0.00 / 2.3 / 0.10 / 9 | 0.00 / 2.4 / 0.11 / 10 |
| bare 250 N | 0.31 / 5.1 / 0.74 / 38 | 0.06 / 5.2 / 0.39 / 23 | 0.00 / 2.8 / 0.16 / 11 | 0.00 / 2.5 / 0.10 / 10 | 0.00 / 2.6 / 0.13 / 11 |
| shoe + delay 200 N | 0.12 / 4.1 / 0.72 / 20 | 0.00 / 3.9 / 0.34 / 16 | 0.12 / 4.1 / 0.26 / 22 | 0.00 / 3.2 / 0.20 / 13 | 0.00 / 2.4 / 0.13 / 12 |
| shoe + delay 250 N | 0.44 / 4.7 / 0.75 / 41 | 0.06 / 5.0 / 0.48 / 22 | 0.06 / 4.0 / 0.30 / 17 | 0.00 / 3.3 / 0.21 / 14 | 0.00 / 2.4 / 0.12 / 13 |

- Push episodes alone (`push-tracker`) give main's barefoot push recovery: at 250 N, 2.8
  touchdowns and no falls, against 5.1 touchdowns and 31% falls for B0.
- Without shoe randomization, both push arms fail in sneakers, as B0 did:
  - standing in `hw_size4_fit`: 111–121 cm of drift;
  - standing on the edge proxy: 300–370 cm;
  - contact quality in `hw_size4_fit`: down about 0.05 in every category.

  The AnyAdapter without shoes helps only with non-shoe DR: 2-tick delay, solref and
  `compound_sneaker`.
- `push-adapter-profile` is the only arm good under both pushes and shoes:
  - with the shoe and delay at 250 N: 2.4 touchdowns and 0.12 m slide, against 4.9 and 0.43 m
    for rocker45;
  - 2–3 cm on the profile shoes;
  - contact quality in `hw_size4_fit` at the champion's level.

  It drifts 14–17 cm on the edge proxy, against rocker45's 1.5–3.2 cm.

#### Shoe arms (rocker45 fine-tunes, no pushes)

Standing gauntlet (`sim_grid6`):

| Shoe | Champion | rocker45 | Control | ft-profile | ft-profile-s2 | mix | mix-s2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bare | 2.4 (0.09) | 2.1 (0.07) | 4.7 (0.09) | 4.8 (0.06) | 3.5 (0.06) | 2.5 (0.10) | 3.9 (0.08) |
| `hw_edge_t20_d16` | 31.4 (0.22) | 3.2 (0.08) | 3.7 (0.10) | 21.4 (0.29) | 28.1 (0.12) | 5.2 (0.11) | 3.5 (0.06) |
| `hw_edge_t20_d16_s8` | 151.1 (0.67) | 1.5 (0.14) | 5.8 (0.12) | 27.7 (0.33) | 48.6 (0.43) | 2.1 (0.14) | 6.4 (0.13) |
| `flat_court` | 1.8 (0.08) | 1.1 (0.06) | 2.2 (0.07) | 3.7 (0.06) | 2.1 (0.06) | 2.0 (0.07) | 1.8 (0.06) |
| `everyday_trainer` | 1.1 (0.05) | 2.6 (0.06) | 0.9 (0.06) | 1.8 (0.06) | 0.3 (0.05) | 1.2 (0.08) | 1.3 (0.06) |
| `hw_size4_fit` | 1.3 (0.04) | 1.0 (0.08) | 0.4 (0.09) | 1.3 (0.05) | 1.3 (0.05) | 2.2 (0.10) | 1.9 (0.07) |
| `soft_walker` | 1.0 (0.05) | 2.2 (0.07) | 0.9 (0.08) | 1.2 (0.05) | 1.0 (0.05) | 1.5 (0.09) | 2.1 (0.06) |
| `cushioned_rocker` | 2.9 (0.34) | 0.6 (0.21) | 2.6 (0.20) | 4.1 (0.25) | 2.5 (0.21) | 0.9 (0.21) | 1.9 (0.18) |
| `extreme_rocker_ood` | 157.5 (0.76) | 11.2 (0.08) | 11.9 (0.09) | 19.0 (0.13) | 29.2 (0.05) | 15.0 (0.10) | 12.8 (0.07) |

Stress harness, selected conditions:

| Condition | Champion | rocker45 | Control | ft-profile | ft-profile-s2 | mix | mix-s2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rocker_t20_d16_delay1_hw` | 131.0 | 2.2 | 2.0 | 7.3 | 8.7 | 1.8 | 1.7 |
| `rocker_t45_d10_delay1_ood` | 389.6 | 6.4 | 4.9 | 217.9 (track 0.979) | 204.2 | 20.9 | 14.8 |
| `profile_hw_size4_fit_delay1` | 2.2 | 2.5 | 2.4 | 2.0 | 2.0 | 1.7 | 1.6 |
| `profile_extreme_rocker_ood_delay1` | 120.5 | 2.1 | 2.6 | 5.6 | 3.0 | 1.6 | 1.7 |
| `solref_0.10s_ood` | 3.3 | 3.6 (track 0.979) | 2.5 | 2.6 (track 0.958) | 3.0 | 2.4 (track 0.979) | 1.9 |

Contact quality in `hw_size4_fit`: every window passes, with no missed visible flights. Each cell
is quality (track / contact):

| Model | Jump | Locomotion | Other/basic | All |
| --- | ---: | ---: | ---: | ---: |
| rocker45 | 0.812 (0.824 / 0.986) | 0.827 (0.829 / 0.998) | 0.880 | 0.835 |
| Control | 0.818 (0.831 / 0.984) | 0.820 (0.823 / 0.997) | 0.880 | 0.834 |
| ft-profile | 0.831 (0.841 / 0.988) | 0.839 (0.840 / 1.000) | 0.879 | 0.846 |
| ft-profile-s2 | 0.824 (0.837 / 0.984) | 0.842 (0.843 / 1.000) | 0.876 | 0.845 |
| mix | 0.827 (0.840 / 0.985) | 0.833 (0.834 / 0.999) | 0.879 | 0.842 |
| mix-s2 | 0.823 (0.837 / 0.983) | 0.826 (0.827 / 0.999) | 0.878 | 0.837 |

Barefoot, every shoe arm scores 0.832–0.840 overall.

Push recovery: the shoe arms are indistinguishable. With the shoe and delay at 250 N, every arm
has 4.2–4.9 touchdowns and 0.43–0.53 m of slide, with at most one fall in 16 (control, mix-s2).
Barefoot at 250 N: 4.7–4.8 touchdowns and no falls.

- The default profile ranges (`p6-ft-profile`, both seeds) improve contact quality in sneakers
  by about 0.01 but lose the edge-proxy fix: 21–49 cm, and 204–218 cm on
  `rocker_t45_d10_delay1_ood`.
- `EDGE_TIPS` restores the fix in both seeds (`p6-ft-mix`: 5.2 / 2.1 cm; seed 2: 3.5 / 6.4 cm).
- In this gauntlet, mix is on par with rocker45 and with the matched control, not better.
  The control (rocker45 +4k on its own ranges) keeps the fix, so the extra iterations do not
  hurt.
- In the stress harness, mix is a little better than rocker45 on the hardware-matched rocker
  (1.7–1.8 against 2.2 cm) and on the profile shoes (1.6–1.7 against 2.1–2.5 cm). It is worse
  on the out-of-range `rocker_t45_d10_delay1_ood` (15–21 against 6.4 cm).
- Contact quality in sneakers is +0.002 to +0.007 over rocker45.
- rocker45 stays the sneaker candidate. mix covers the profile shapes without losing the
  edge-sole fix; it is an alternative to test on the robot, not a clear sim improvement.

### Videos (Miniverse viewer renderer)

Both videos replay `gpc-evaluate-push` rollouts (`push_eval.rollouts`) of the named checkpoints
in native MuJoCo. They show three coloured robots side by side in the Miniverse viewer, rendered
frame by frame with headless Chromium on an RTX 4090 (NVIDIA ANGLE renderer confirmed).

- Badges show the evaluator's window touchdowns and planted-foot slide (rounded to 10 cm). They
  are asserted against the evaluator's row values.
- The rollouts carry no observation noise, unlike `sim_grid6`.

**Push ablation**: tracker (`p6-push-tracker2`), adapter (`p6-push-adapter2`) and adapter+shoes
(`p6-push-adapter-profile`). 18.9 s, 25 fps, 472 frames, sha256 `19bcef1f…`.

| Segment | Tracker steps / slide | Adapter | Adapter+shoes |
| --- | ---: | ---: | ---: |
| Bare, backward 200 N | 2 / 0.12 m | 2 / 0.11 m | 3 / 0.09 m |
| Bare, left 250 N | 2 / 0.11 m | 2 / 0.06 m | 3 / 0.13 m |
| `hw_size4_fit` + 1-tick delay, backward 200 N | 3 / 0.21 m | 3 / 0.20 m | 3 / 0.16 m |
| `hw_size4_fit` + 1-tick delay, left 200 N | 5 / 0.24 m | 2 / 0.12 m | 3 / 0.17 m |

**Shoe ablation**: rocker45, profile (`p6-ft-profile`, default tips) and profile+edge
(`p6-ft-mix`). 15.7 s, 25 fps, 392 frames, sha256 `5663de3e…`.

| Segment | rocker45 steps / slide | Profile | Profile+edge |
| --- | ---: | ---: | ---: |
| Edge proxy + 1-tick delay, standing 5 s | 0 / 0.01 m | 0 / **0.54 m** | 0 / 0.02 m |
| Edge proxy + 1-tick delay, backward 150 N | 3 / 0.33 m | 3 / 0.28 m | 3 / 0.26 m |
| `hw_size4_fit` + 1-tick delay, backward 200 N | 5 / 0.26 m | 3 / 0.22 m | 5 / 0.28 m |

With the matched control and mix-s2 in the same segments, those two match rocker45 and mix
(standing slide 0.015 and 0.019 m).

The videos, stills, scene configs and rollout manifests are local in `runs/p6-videos/`, and
also in `evidence/videos/` on `run/p6-push-adapter-profile`. The dump script
(`dump_push_video.py`) is kept with them.

### Miniverse

Every run is a local Miniverse run. Each published checkpoint was opened in the served training
view (miniverse source build `4005d55`; the pinned 0.9.2 server cannot save RRDs). The view
cycled all 16 motion-switcher commands and acknowledged every one, and the RRD was saved through
the server into `recordings/`. `evidence/miniverse/` on each run branch holds `run.json`, the
configs, metric segments, recordings, the training log and a SHA-256 manifest.

| Run | Step | Native sha256 | ONNX sha256 | Parity (max abs position target) | Recording |
| --- | ---: | --- | --- | ---: | --- |
| `p6-push-tracker2` | 10000 | `4b5e84bbdc3f97d8…` | `572db032…` | 1.6e-6 | `59ff158f-…` |
| `p6-push-adapter2` | 10000 | `78e0745a2fef3224…` | `cef75d77…` | 1.5e-6 | `ef34a275-…` |
| `p6-push-adapter-profile` | 10000 | `286532c87004968e…` | `55a3d879…` | 2.2e-6 | `44c8b81e-…` |
| `p6-ft-profile` | 18000 | `f5197fa93dfd…` | – | – | `9a8e6660-…` |
| `p6-ft-profile-s2` | 18000 | `8ff0eeed3d2a…` | `fe5741f6…` | 1.6e-6 | `009fb37c-…` |
| `p6-ft-mix` | 18000 | `53361b49b2396773…` | `490c311301d23161…` | 1.8e-6 | `bbd4a551-…` |
| `p6-ft-mix-s2` | 18000 | `4acaccbe869be30e…` | `492d782d380caea1…` | 1.9e-6 | `285c2aaa-…` |
| `p6-ft-rocker45-ctl` | 18000 | `cc82e4ca6d26b6f8…` | `cbeffbfa…` | 2.0e-6 | `f29db6ba-…` |

FSQ code mismatches were 0/32 in every parity check.

`p6-push-adapter2`, `p6-ft-profile` and `p6-ft-profile-s2` trained on a host that was
destroyed. `p6-push-adapter2` was republished from its HF native step-10000 checkpoint into a
fresh run directory: the trainer resumed at step 10000 and re-exported, with HF upload off. The
republish gave the same native and ONNX hashes (`78e0745a…` / `cef75d77…`, parity 1.7e-6). It
was exercised again (16/16 commands, recording `b5ec3a18-…`, archived under
`evidence/miniverse-republish/` on its branch). The two superseded `p6-ft-profile` runs were
not republished; their original recordings are in `evidence/miniverse/` on their branches.

Lean local copies of the six served runs (no resumable state) are in `runs/p6/`.

### Compute and evidence

- Vast hosts: three RTX 5090 training hosts, and one on-demand RTX 4090 host (192 CPU cores)
  for evaluation and rendering.
- About $12.4 in total, derived from the account credit (start $13.06, plus a $49.35 top-up,
  end $50.04). Every instance was destroyed; `vastai show instances` is empty.
- The per-arm gauntlet outputs (`sim_grid6.json`, `stress_report.json`, contact-quality
  `windows.jsonl`, push summaries) and the scripts that produced them (`eval6.sh`,
  `table6.py`, `sim_grid6.py`, `launch6.py`, `republish.py`, `archive_run.py`) are local in
  `runs/p6-eval/` only. The evaluation host had no HF credential.

### Robot ablation set

The runtime thread received every checkpoint for its damped checkpoint switcher, with this
caution: in sim, both no-shoe push arms behave like B0 in sneakers. They are for barefoot or
harnessed tests. Nothing from this phase has been deployed to g1-2.

### Limitations

- Nothing from Phase 6 has run on the robot.
- The profile shoes are a capsule-geometry proxy parameterized from published adult ranges
  scaled to a youth foot. They are not measured pairs, and `soft_m` has no published mapping to
  MuJoCo `solimp`. Neither profile range is an accepted default.
- The push-arm comparison has one seed per arm. The shoe arms have two seeds for the profile
  and mix recipes, but one for the control.
- The fine-tune arms are not trained with pushes; push-adapter-profile is not fine-tuned from
  rocker45. A shoe+push arm from rocker45 is untested.
- Contact quality covers jump, locomotion and basic clips (60 windows), not crawls or get-ups.
- Every evaluation here is native MuJoCo with PyTorch policies, plus training-time ONNX parity.
  The robot graphs (dollhouse-runtime wrapper) are the runtime thread's export.
