# Shoe randomization results (2026-12-07)

This summarizes the shoe-relevant results of the 2026-12-07 simulation
evaluation for two trackers: the barefoot-trained `p6_push_tracker2` and the
shoe-randomized `p7_push_tracker_shoedr`. The second is the shoe tracker
deployed on g1-2. Both are plain Stage 1 trackers with no adapter.

The full report, its tables and the raw per-window and per-rollout files are in
`runs/policy-eval-2026-12-07/` of
[DollhouseRobotics/super-adapter](https://github.com/DollhouseRobotics/super-adapter)
(local clone, not in Git). That report also compares two world-adapter arms,
which this summary leaves out.

## Policies

Both policies are `gpc-mjlab` trackers with the **FSQ** latent (16 scalars,
seven levels), not this repository's continuous latent. They are stored in the
private Hugging Face model repository
`dollhouserobotics/dollhouse-g1-25dof-world-adapter`.

| Policy | Branch | Step | Payload commit | `policy_*.pt` SHA-256 | Training |
| --- | --- | ---: | --- | --- | --- |
| `p6_push_tracker2` | `run/p6-push-tracker2` | 10,000 | `0aa1ae862f4f09a0d947180893077945f7af1cdf` | `4b5e84bbdc3f97d8…` | Push episodes, barefoot, default physics randomization |
| `p7_push_tracker_shoedr` | `run/p7-push-tracker-shoedr` | 20,000 | `14f8327b292ef1eea04f48fc99108048b696db7f` | `37eadf012da9c7a7…` | Push episodes, profile shoes (`shoe_probability` 0.75, `EDGE_TIPS`), shoe solref, actuator friction, 0–2 tick action delay, 0.6 m/s velocity kicks |

The exact `p7_push_tracker_shoedr` settings and their launch on this
repository are in the [README](../README.md#shoe-tracker-recipe).

Caveats:

- **One training seed per policy** (`seed = 1`). Training variance is not
  measured. The evaluation itself is broad: 1,347 paired tracking windows, 3–5
  standing seeds and 128 pushes per condition.
- **Unequal budgets.** `p7_push_tracker_shoedr` has 20,000 iterations,
  `p6_push_tracker2` 10,000.
- **In-distribution motions.** Both trained on the union of the four evaluated
  datasets. The evaluation varies footwear, delay and pushes, not motion style.
- **Shod floor motions.** Shod evaluation raises the reference root by the
  shoe's ankle raise (30.2 mm for `hw_size4_fit`), as training does. This
  costs both policies some contact score on crawling and lying motions.
- **Capsule shoes.** Profile shoes approximate rockers and soft midsoles with
  capsules and `solimp`/`solref`, not foam hysteresis or upper slip.

## Protocol

- Simulator: native double-precision MuJoCo 3.16.0, run through
  `DollhouseRobotics/super-adapter` at `dd222cf`, FP32 inference with TF32 off.
- Motions: all four datasets, prepared with `--zero-joints head_pan_joint
  head_tilt_joint` (24,467 clips, 55.77 h): `bones-15h-basic` (`940f7173`),
  `bones-advanced` (`230a5580`), `bones-floor` (`164c84a2`) and `g1-getups`
  (`0079f8ca`).
- Windows: 1,347 mirror-free 10 s windows (400 basic, 500 advanced, 400 floor,
  all 47 get-ups), drawn with `seed = 20261207`.
- Tracking metric: tracking-contact-flight (TCF) v0.1 from
  `DollhouseRobotics/tracking-contact-flight` at `9d0e01b`. A window passes
  when quality = track × contact ≥ 0.5, as in
  [contact-quality-evaluation.md](contact-quality-evaluation.md). MPJPE is the
  15-body torso-aligned error. SM survival is SuperMimic's pelvis height and
  tilt check. Stance slip is the ankle's planar speed while the foot is within
  3 cm of the floor.
- Foot conditions: barefoot (`bare`), the hardware-fitted sneaker
  `hw_size4_fit` with no delay and with a 1-tick action delay, and the
  `profile_gauntlet_shoes()`.

## Tracking and contact quality

All 1,347 windows:

| Condition | Policy | TCF pass | Quality (track / contact) | SM survival | Hard falls | MPJPE (mm) | Stance slip (cm/s) | Power (W) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bare` | `p6_push_tracker2` | 86.9% | 0.709 (0.782 / 0.897) | 99.9% | 3.4% | 41.2 | 8.9 | 74.2 |
| `bare` | `p7_push_tracker_shoedr` | 86.0% | 0.694 (0.769 / 0.894) | 99.9% | 2.4% | 43.5 | 7.7 | 66.8 |
| `hw_size4_fit` | `p6_push_tracker2` | 79.7% | 0.629 (0.712 / 0.863) | 98.6% | 5.6% | 53.5 | 15.0 | 92.3 |
| `hw_size4_fit` | `p7_push_tracker_shoedr` | 81.7% | 0.674 (0.756 / 0.876) | 99.9% | 3.1% | 44.9 | 9.1 | 70.5 |
| `hw_size4_fit`, 1-tick delay | `p6_push_tracker2` | 78.3% | 0.611 (0.701 / 0.850) | 98.4% | 6.8% | 56.0 | 16.6 | 120.2 |
| `hw_size4_fit`, 1-tick delay | `p7_push_tracker_shoedr` | 82.2% | 0.676 (0.756 / 0.879) | 99.9% | 3.0% | 44.7 | 9.4 | 76.7 |

Barefoot, shoe randomization costs a little tracking quality (0.709 → 0.694
quality, 41.2 → 43.5 mm). In the hardware sneaker it gains 0.045 quality and
8.6 mm MPJPE, and with the hardware delay 0.065 quality and 11.3 mm. Stance
slip and power drop in every condition.

Per dataset, `hw_size4_fit` with a 1-tick delay:

| Dataset | `p6_push_tracker2` pass / quality / MPJPE | `p7_push_tracker_shoedr` pass / quality / MPJPE |
| --- | ---: | ---: |
| `bones-15h-basic` | 92.8% / 0.689 / 51.3 mm | 98.5% / 0.796 / 34.5 mm |
| `bones-advanced` | 87.8% / 0.667 / 46.2 mm | 87.8% / 0.713 / 36.1 mm |
| `bones-floor` | 56.0% / 0.481 / 70.0 mm | 62.7% / 0.529 / 62.3 mm |
| `g1-getups` | 44.7% / 0.462 / 81.2 mm | 48.9% / 0.526 / 72.8 mm |

### Get-ups

All 47 get-up clips:

| Condition | Policy | TCF pass | Quality | SM survival | Hard falls | MPJPE (mm) | Power (W) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bare` | `p6_push_tracker2` | 68.1% | 0.587 | 100.0% | 4.3% | 66.6 | 61.4 |
| `bare` | `p7_push_tracker_shoedr` | 66.0% | 0.575 | 100.0% | 0.0% | 71.1 | 59.7 |
| `hw_size4_fit` | `p6_push_tracker2` | 48.9% | 0.486 | 100.0% | 6.4% | 80.2 | 71.4 |
| `hw_size4_fit` | `p7_push_tracker_shoedr` | 55.3% | 0.552 | 100.0% | 0.0% | 72.1 | 65.9 |
| `hw_size4_fit`, 1-tick delay | `p6_push_tracker2` | 44.7% | 0.462 | 100.0% | 2.1% | 81.2 | 104.0 |
| `hw_size4_fit`, 1-tick delay | `p7_push_tracker_shoedr` | 48.9% | 0.526 | 100.0% | 0.0% | 72.8 | 75.9 |

### Weak spots of the shoe tracker

Kneeling is worse with shoe randomization in every condition (25 windows):
barefoot 32.0% → 20.0% pass, `hw_size4_fit` 48.0% → 36.0%. Barefoot sitting
(90.4% → 83.0%) and crouching (96.8% → 92.9%) are also lower. Shod, crawling
improves (22.3% → 30.2% pass in `hw_size4_fit`) but stays the weakest motion
type for both.

### Across the shoe gauntlet

Matched 320-window subset (90 basic, 100 advanced, 83 floor, 47 get-ups);
cells are TCF pass / quality (stance slip, cm/s):

| Foot condition | `p6_push_tracker2` | `p7_push_tracker_shoedr` |
| --- | ---: | ---: |
| `bare` | 84.1% / 0.696 (8.9) | 82.2% / 0.673 (7.9) |
| `flat_court` | 81.2% / 0.663 (12.0) | 82.5% / 0.666 (9.6) |
| `everyday_trainer` | 77.2% / 0.628 (12.4) | 79.4% / 0.659 (9.4) |
| `hw_size4_fit` | 76.2% / 0.612 (14.3) | 78.1% / 0.650 (9.3) |
| `hw_size4_fit`, 1-tick delay | 73.1% / 0.582 (16.0) | 78.4% / 0.652 (9.6) |
| `soft_walker` | 76.2% / 0.618 (13.2) | 77.8% / 0.651 (9.2) |
| `cushioned_rocker` | 77.5% / 0.629 (14.1) | 79.1% / 0.657 (9.6) |
| `running_sneaker` | 74.7% / 0.599 (11.5) | 75.0% / 0.635 (9.2) |
| `extreme_rocker_ood` | 72.2% / 0.574 (24.3) | 74.7% / 0.638 (9.7) |

The shoe tracker is ahead in every shoe, including `extreme_rocker_ood`,
which lies outside its training ranges. Barefoot it is slightly behind.

## Standing in the gauntlet shoes

15 s deployment-matched standing (`stand_natural.json`, settle on the shoe
wedge, 1-tick delay, training-scale sensor noise, 5 seeds). Cells are pelvis XY
drift mean ± std (stepping-burst fraction, steady ankle torque). No rollout
fell.

| Shoe | `p6_push_tracker2` | `p7_push_tracker_shoedr` |
| --- | ---: | ---: |
| `bare` | 4.0 ± 0.7 cm (0.08, 9.0 Nm) | 4.6 ± 0.5 cm (0.06, 6.6 Nm) |
| `flat_court` | 4.8 ± 0.7 cm (0.09, 13.4 Nm) | 3.0 ± 0.4 cm (0.08, 7.5 Nm) |
| `everyday_trainer` | 29.9 ± 12.4 cm (0.37, 18.3 Nm) | 1.3 ± 0.2 cm (0.09, 7.8 Nm) |
| `hw_size4_fit` | 131.7 ± 6.2 cm (0.96, 15.9 Nm) | 2.4 ± 0.5 cm (0.09, 7.5 Nm) |
| `soft_walker` | 105.7 ± 16.3 cm (0.85, 17.3 Nm) | 1.5 ± 0.6 cm (0.09, 7.7 Nm) |
| `cushioned_rocker` | 175.7 ± 6.4 cm (0.95, 16.2 Nm) | 3.4 ± 0.5 cm (0.22, 7.6 Nm) |
| `extreme_rocker_ood` | 385.7 ± 34.2 cm (1.00, 11.4 Nm) | 17.7 ± 3.1 cm (0.12, 6.8 Nm) |
| `hw_edge_t20_d16` (abrupt-edge proxy) | 344.2 ± 46.4 cm (1.00, 13.0 Nm) | 10.1 ± 2.7 cm (0.13, 7.2 Nm) |
| `hw_edge_t20_d16_s8` (abrupt-edge proxy) | 298.4 ± 34.9 cm (1.00, 12.6 Nm) | 13.3 ± 2.0 cm (0.17, 6.9 Nm) |

The barefoot tracker steps continuously in most sneakers and drifts by up to
metres. The shoe tracker stays within 5 cm in every in-range profile shoe and
within 10–18 cm on the abrupt-edge proxies and the out-of-range rocker.

The 10 s `ms-evaluate-stress` suite (5 quiet poses × 3 noisy seeds, all 23
conditions) agrees. Profile shoes with a 1-tick delay:

| Condition | `p6_push_tracker2` | `p7_push_tracker_shoedr` |
| --- | ---: | ---: |
| `profile_flat_court_delay1` | 3.0 ± 0.4 cm | 2.4 ± 0.5 cm |
| `profile_everyday_trainer_delay1` | 34.2 ± 5.0 cm | 2.8 ± 0.6 cm |
| `profile_hw_size4_fit_delay1` | 97.3 ± 1.8 cm | 2.8 ± 0.5 cm |
| `profile_soft_walker_delay1` | 73.4 ± 3.3 cm | 2.8 ± 0.5 cm |
| `profile_cushioned_rocker_delay1` | 108.1 ± 3.6 cm | 2.3 ± 0.3 cm |
| `profile_extreme_rocker_ood_delay1` | 278.4 ± 3.0 cm | 2.2 ± 0.5 cm |
| `rocker_t20_d16_delay1_hw` | 230.6 ± 7.8 cm | 2.4 ± 0.9 cm |
| `delay_2tick_ood` (running sneaker) | 199.9 ± 5.6 cm, 13% falls | 3.4 ± 0.7 cm |
| `push_0.6ms_sneaker` | 12.1 ± 0.5 cm | 8.2 ± 0.5 cm |

## Pushes

`ms-evaluate-push`: 4 standing poses (`seed = 7`) × 4 directions × 2 repeats =
32 pushes per force, 0.2 s horizontal torso pushes. Cells are success /
touchdowns / foot slide / peak pelvis tilt.

| Condition | Force | `p6_push_tracker2` | `p7_push_tracker_shoedr` |
| --- | ---: | ---: | ---: |
| `bare` | 100 N | 100% / 1.59 / 0.09 m / 7.3° | 100% / 2.00 / 0.09 m / 8.8° |
| `bare` | 250 N | 100% / 2.56 / 0.14 m / 10.1° | 100% / 2.88 / 0.12 m / 14.9° |
| `hw_size4_fit` | 100 N | 100% / 2.78 / 0.17 m / 8.3° | 100% / 1.56 / 0.09 m / 8.5° |
| `hw_size4_fit` | 250 N | 100% / 3.28 / 0.19 m / 10.9° | 100% / 2.31 / 0.10 m / 15.0° |
| `hw_size4_fit`, 1-tick delay | 200 N | 93.8% / 3.60 / 0.27 m / 17.5° | 100% / 2.31 / 0.11 m / 14.1° |
| `hw_size4_fit`, 1-tick delay | 250 N | 100% / 3.78 / 0.30 m / 15.0° | 100% / 2.22 / 0.11 m / 16.2° |
| `cushioned_rocker`, 1-tick delay | 200 N | 90.6% / 3.52 / 0.26 m / 15.8° | 100% / 2.28 / 0.12 m / 14.2° |
| `cushioned_rocker`, 1-tick delay | 250 N | 93.8% / 3.70 / 0.30 m / 15.0° | 100% / 2.34 / 0.12 m / 16.2° |

The shoe tracker survives every shod push. It takes fewer steps and slides
about half as far, but at 250 N tilts the pelvis 1–4° more. Barefoot, the
barefoot tracker takes fewer steps and tilts less.

## Conclusion

Profile-shoe randomization, with contact compliance, actuator friction, action
delay and velocity kicks, is what makes the tracker stand and track in
sneakers. Without it the tracker steps continuously in most of the gauntlet.
The price is a small barefoot quality loss and weaker kneeling. These
conclusions rest on one seed per policy and on FSQ-latent trackers; the
continuous-latent recipe in this repository has not been trained yet.
