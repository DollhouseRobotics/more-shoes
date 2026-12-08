# Zero-shot shoe evaluation of the Stage 1 tracker

> Historical `gpc-mjlab` record, copied unchanged at `75625da`. It describes the FSQ (16x7) tracker and `gpc-mjlab` paths and commands (`src/gpc_mjlab`, `gpc-*` entry points); in this repository the package is `src/more_shoes`, the entry points are `ms-*`, and the tracker uses SuperMimic's continuous 32-D latent ([stage1-spec.md](stage1-spec.md)).

This report measures how the latest Stage 1 tracker behaves, without any
retraining, when the Dollhouse G1 wears parametric shoes. It is the measurement
step before deciding whether shoe domain randomization or an AnyAdapter-style
adapter is needed. Nothing was trained. (Both were later tried; shoe
randomization alone was enough, see
[shoe-randomization-results.md](shoe-randomization-results.md).)

## Setup

| Item | Value |
| --- | --- |
| Checkpoint | `stage1-4ds-fast` iteration 183,061, `policy_0183061.pt` sha256 `1cec30dc…`, published as `tck_0b322fa342a745bda7e8b072b093bf9a` (ONNX `830825c6…`) |
| Embodiment | The run's exported `robot.xml` (identical to `bundle/source/embodiment/robot.xml`) plus the training ground plane. Nominal physics: no randomization except the shoe |
| Simulator | Native MuJoCo on CPU (the export closed-loop path), not MJLab/MuJoCo Warp |
| Motions | `bones-15h-basic` at `fe408321`, the revision the run trained on: 4,069 clips, 15.68 h. 32 clips per category (locomotion, turns, upper body), one seeded 10 s window each, 96 windows. Floor, get-up and crawl clips were not evaluated |
| Tracking rollouts | Reset to the reference state raised by the shoe's ankle raise; clean observations; training-code tracker. The tracker sees the unchanged reference, as on hardware. Rewards and the SuperMimic failure check use the reference raised by the ankle raise, so a sole is not a tracking error by itself |
| Standing check | `rl/standing.py`: the run's 5 standing poses, 10 s, clean and with training sensor noise, start pose raised by the ankle raise |
| Hardware | Amp orb, 2 CPUs, 3.9 GB RAM; about 2.3 min per shoe |
| Code | `asset_zoo/robots/dollhouse_g1/shoes.py`, `tasks/tracking/rl/shoe_eval.py`, `gpc-evaluate-stage1 --shoes` |

Command (run as two halves of `--shoe-names` because two processes do not fit in
3.9 GB; results are saved per shoe and the combined report reuses them):

```bash
gpc-evaluate-stage1 --shoes --motions data/motions-basic-fe40832 \
  --run-dir runs/stage1-4ds-fast \
  --checkpoint runs/stage1-4ds-fast/checkpoints/policy_0183061.pt \
  --workers 1 --report runs/shoe-eval-183061/report.json
```

### Shoe model

A shoe pair keeps each foot's seven 1 cm capsules (MuJoCo Warp shares contact
bits across worlds, so a training randomizer cannot add geoms) and changes the
forefoot sole stack, heel–toe drop (capsules tilt), toe and heel extension,
width, added mass per shoe (uniform box around the sole and a 6 cm upper,
combined with the ankle-roll link's inertia), outsole friction and the contact
time constant. `Shoe()` compiles to a model identical to the exported
embodiment in every geometry, mass and contact field. Rocker soles and toe
spring are not represented.

Midsole compliance is not really represented either. Standing sole penetration
is 0.42 mm at the nominal 0.02 s time constant and only 1.0 mm at 0.05 s; widening
`solimp` did not change it (0.46 mm at 20 mm width). The time-constant axis
tests softer contact dynamics, not millimetres of foam compression.

The 36 conditions are the bare control, one-factor sweeps from bare, three
named sneakers and 12 random pairs drawn uniformly from placeholder ranges
(sole 0–40 mm, drop 0–12 mm, toe 0–40 mm, heel 0–20 mm, width 0–15 mm, mass
0.2–0.6 kg per shoe, friction 0.6–1.5, time constant 0.02–0.04 s). The ranges
are not measured shoes.

### Control

- On the 6 switcher clips present in the basic corpus, the bare rollout
  reproduces the export's published closed-loop ONNX check to 5 digits in
  steps, failures, body-position error and joint RMSE.
- Bare standing drift is 0.019 m, the value recorded for this checkpoint.

## Results

Normalized reward is the mean per-step reward divided by 5. Body error is the
aligned body-position error. Standing drift is the clean mean (worst pose in
brackets).

| Condition | Ankle raise | Success | Reward | Body error | Fast target rate | Standing drift | Noisy standing drift |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bare | 0 mm | 1.000 | 0.925 | 20.3 mm | 1.21 rad/s | 1.9 cm (3.8) | 1.8 cm |
| Sole 10 / 20 / 30 / 40 mm | 10–40 mm | 1.000 | 0.922 / 0.916 / 0.906 / 0.899 | 21.0 / 22.4 / 24.2 / 26.4 mm | 1.23–1.35 | 2.5 / 2.3 / 3.3 / 3.1 cm | 2.3–3.4 cm |
| Drop 6 / 12 mm | 4.3 / 8.5 mm | 1.000 | 0.915 / 0.887 | 22.9 / 26.8 mm | 1.28 / 1.57 | 4.1 / **29.9 cm (67)** | 6.8 / **49.1 cm** |
| Toe 20 / 40 mm, heel 10 / 20 mm, width 10 / 20 mm | 0 | 1.000 | 0.922–0.927 | 20.2–21.8 mm | 1.21–1.28 | 1.8–2.2 cm | 1.6–1.9 cm |
| Mass 0.3 / 0.6 kg per shoe | 0 | 1.000 | 0.925 / 0.924 | 20.3 / 20.5 mm | 1.21 | 1.9 cm | 1.7 cm |
| Friction 0.4 / 1.0 / 1.5 | 0 | 1.000 | 0.921 / 0.928 / 0.928 | 20.3–20.8 mm | 1.20–1.25 | 1.9–2.1 cm | 1.6–1.9 cm |
| Contact 0.03 / 0.05 / 0.1 s | 0 | 1.000 | 0.922 / 0.908 / 0.853 | 20.6 / 22.5 / 29.5 mm | 1.25 / 1.43 / 1.95 | 1.8 / 1.6 / **17.0 cm (78)** | 1.6 / 1.5 / 19.4 cm |
| Light sneaker | 18 mm | 1.000 | 0.920 | 22.9 mm | 1.23 | 3.6 cm | 3.6 cm |
| Running sneaker | 37 mm | 1.000 | 0.902 | 29.8 mm | 1.33 | 7.0 cm | 14.1 cm |
| Chunky sneaker | 48 mm | 1.000 | 0.892 | 33.7 mm | 1.39 | 8.0 cm | 15.9 cm |
| 12 random pairs | 11–39 mm | 0.990–1.000 | 0.898–0.919 | 24.5–29.3 mm | 1.26–1.40 | 3.9–12.8 cm | 4.1–24.2 cm |

![Standing drift by shoe](https://ampcode.com/artifacts/visuals/stage-1-tracker-zero-shot-standing-drift-with-shoes-f34d2b23-2fba-41c9-892b-635f8db7e34d)

Findings:

- **Nothing falls.** Every tracking window succeeds in 35 of 36 conditions.
  The exception is one locomotion window (`walk_ff_stop_270_R_normal_pace_001__A446`)
  for `random_11`, which fails at step 137. No standing pose falls, clean or
  noisy, in any condition.
- **Tracking quality degrades smoothly with sole thickness.** Reward drops by
  about 0.0007 per mm of sole (0.925 to 0.899 at 40 mm) and body error rises
  from 20 to 26 mm. Across the 15 named and random pairs, sole thickness
  correlates with reward at r = −0.70. For the running sneaker, 89 of 96 paired
  windows score below bare (median −0.016, worst −0.12). Locomotion loses the
  most (0.890 to 0.860), upper-body motions the least (0.962 to 0.947).
- **Heel–toe drop drives standing drift.** A 12 mm drop alone moves the pelvis
  30 cm on average in 10 s (67 cm worst pose; feet slide with it) and multiplies
  the standing fast target rate by 7 (0.76 against 0.105 rad/s). Across the
  composite pairs, drop correlates with standing drift at r = +0.61 clean and
  +0.71 noisy. The named sneakers drift less than drop alone (7–8 cm), with
  feet staying planted in the running sneaker. Their higher friction may
  explain this; it was not isolated.
- **Very soft contact is the other failure mode.** A 0.1 s time constant costs
  0.072 reward and lets one standing pose drift 78 cm. Up to 0.05 s is benign.
- **Mass, width, toe and heel extension and friction barely matter alone.**
  Reward stays within ±0.004 of bare for 0.3–0.6 kg shoes, up to 20 mm width
  and friction 0.4–1.5, inside or slightly beyond the training friction range.
- **Global drift grows.** The original-global anchor error rises from 159 mm
  (bare) to 166–260 mm for the sneakers and random pairs, and 305 mm for a 12 mm drop.

## Limitations

- Native MuJoCo on CPU, not the MJLab training simulator. The bare control
  matches the published closed-loop check, but shoes were not exercised in
  MJLab.
- Only the basic corpus; floor, get-up and crawl motions were not evaluated.
- Tracking used clean observations and nominal physics. Shoes were not combined
  with the training randomization.
- The shoe ranges are placeholders, midsole compression and rocker soles are not
  modeled, and nothing was checked against a real shoe on hardware.
- One seeded set of 96 windows; differences are paired against bare on the same
  windows, but no second window seed was run.
- Full per-window results, the fitted embodiments and logs are outside Git in
  this orb at `/home/user/workspace/stage1-runs/shoe-eval-183061/` (`report.json`,
  `shoes/*.json`, `embodiments/*.xml`).

## Shoe-randomization fine-tune (2026-11-11)

Fine-tuning checkpoint 183,061 with random shoes on 75% of resets makes the
tracker shoe-adaptive. It meets every pass criterion we set for shoes, and the
bare-foot cost is within the noise of the evaluation at three of four
checkpoints. The design is recorded in the spec under "Shoe randomization".

![Shoe fine-tune A vs B](https://ampcode.com/artifacts/visuals/shoe-fine-tune-a-vs-b-af4019c4-f3bc-4f71-8f5a-f9276c535ea2)

### Runs

Both arms start from the 183,061 resumable state without replay (sha256
`849aa92c…`), use seed 1, the original four-dataset corpus (qpos sha256
`8f055780…`, clips `9c1a6767…`) and train 20,000 iterations to 203,061 with
`shoe_context=true`. Only `shoe_probability` differs.

| Arm | `shoe_probability` | Host | Miniverse run |
| --- | --- | --- | --- |
| A | 0.0 (bare continuation) | Vast 60252061, RTX 5090, EPYC 7V12 | `trn_4350c12a3f344818a8e697a5646ab503` |
| B | 0.75 | Vast 60252592, RTX 5090, EPYC 9755 | `trn_acde1d859f9348ce9c761a1d14f6b239` |

Command (both arms, from `5f75604` plus the uncommitted shoe changes, archive
sha256 `e7a1ac37…`):

```
gpc-train-stage1 --motions /root/data/motions --run-dir runs/<job> --iterations 203061 \
  --set shoe_context=true shoe_probability=<p> 'init_from="/root/resume_noreplay_0183061.pt"'
```

Throughput was 2.4 iterations/s on each 5090. Total GPU spend was about $5.

### Before training (CPU, MJLab on the orb)

- Batched per-world shoe fields equal native `apply_shoe` to within 6e-8
  (capsule endpoints, bounds, foot mass, COM, full inertia) for bare and three
  named shoes; bare worlds keep the exact defaults.
- MJLab reproduces the native standing drift of 183,061: bare 1.88 cm (native
  1.9), 12 mm drop 29.7 cm (29.9), running sneaker 7.03 cm (7.0).
- Loading the 113-wide world model and critic into the 119-wide ones gives
  bitwise-equal world-model increments at bare and random shoe values; critic
  values differ by at most 1e-3 on about 290.

### In-training evaluation

Every 500 iterations, 512 clips with full physics randomization, bare and with
a random training-range shoe on every clip (same clips and physics draws).

| Metric | Start (183,061) | A at 203,061 | B at 203,061 |
| --- | --- | --- | --- |
| Return, bare | 0.903 | 0.907 | 0.903 |
| Return, random shoes | 0.888 | 0.892 | 0.902 |
| Success, random shoes | 0.998 | 1.000 | 1.000 |
| World model 8-step body error, shoes | 17.6 mm | 22.1 mm | 2.7 mm |
| World model 8-step body error, bare | 2.6 mm | 2.5 mm | 2.6 mm |

Averaged over the 22 evaluations from 193,000, the bare return is A 0.9048 and
B 0.9015 (−0.003). In B, constraint rows peaked at 142 of 512 with no overflow,
and all 42 evaluations preserved the training state.

### Native MuJoCo shoe evaluation

Same protocol as above, but on the four-dataset corpus (184 windows per shoe
over six categories) and 44 shoes: the 36 above plus 8 held out (16 mm drop,
50 mm sole and six random shoes from seed 1). Normalized reward, then standing
drift clean / noisy in cm. Nothing fell in any standing check.

| Shoe | 183,061 | A 203,061 | B 203,061 |
| --- | --- | --- | --- |
| Bare | 0.914, 1.9 / 1.8 | 0.919, 2.7 / 2.3 | 0.912, 3.5 / 3.4 |
| Running sneaker | 0.892, 7.0 / 14.1 | 0.895, 7.3 / 17.9 | 0.910, 2.2 / 2.4 |
| Chunky sneaker | 0.876, 8.0 / 15.9 | 0.879, 8.7 / 18.4 | 0.904, 2.6 / 2.7 |
| 12 mm drop | 0.888, 30.0 / 48.7 | 0.901, 38.8 / 50.1 | 0.909, 2.7 / 2.8 |
| 16 mm drop (held out) | 0.873, 50.3 / 69.5 | 0.887, 51.7 / 72.2 | 0.905, 2.7 / 2.6 |
| 50 mm sole (held out) | 0.868, 3.4 / 6.2 | 0.886, 4.1 / 8.8 | 0.901, 3.6 / 3.6 |
| Contact 0.1 s (not trained) | 0.860, 17.0 / 45.5 | 0.867, 4.8 / 28.5 | 0.886, 5.0 / 6.7 |
| 12 random shoes, mean | gap 0.015, 6.5 / 11.0 | gap 0.018, 7.2 / 13.1 | gap 0.003, 2.8 / 2.9 |
| 8 held-out shoes, mean | gap 0.024, 13.6 / 21.0 | gap 0.023, 15.7 / 22.7 | gap 0.004, 2.9 / 3.0 |

Pass criteria (B against A at equal iterations, final checkpoint):

- Running-sneaker reward gap to bare below 0.008: 0.002 (A 0.024). Pass.
- 12 mm drop standing drift below 5 cm clean and 10 cm noisy: 2.7 / 2.8 cm
  (A 38.8 / 50.1). Pass.
- Held-out shoes improve: reward gap 0.004 (A 0.023), drift 2.9 / 3.0 cm
  (A 15.7 / 22.7). Pass.
- Bare reward no more than 0.003 below A, with no success drop: −0.0018,
  −0.0018, +0.0002 and −0.0070 at 188,000, 193,000, 198,000 and 203,061;
  bare success 1.0 throughout. The final −0.007 is all in the 24 crawl
  windows (B 0.823, A 0.881); crawl moves by ±0.03 between checkpoints of
  either arm. Borderline: pass at three of four checkpoints.

Over all 44 shoes, mean success is B 0.9995 and A 0.984: continuing bare
training made A more brittle on shoes (random_11 0.913).

### Limitations and open items

- Miniverse source-bundle uploads have failed with "Modal bundle job returned
  HTTP 404" since 2026-11-10, so both runs are pinned to the ready
  stage1-4ds-fast source revision (`brv_45d9a277cb0941f0b186e1ec909831e3`).
  Metrics reached Miniverse (no flush failures), but no checkpoint published:
  184,000 stayed `deriving` and the other 20 per run are pending. The hosts
  were destroyed while the trainers waited on publication; the ledgers, spools,
  export records and every native policy checkpoint are kept for retry.
- The native resumable states (`resume.pt`, 6.4 GB each) were not kept.
- Softer contact, midsole compression and rocker soles are not trained; the
  shoe ranges are still placeholders, and nothing was checked on hardware.
- One seed per arm and one window seed.
- Local copies: `/home/user/workspace/stage1-runs/shoe-ft/<job>/` (logs,
  metrics, ledgers, policy checkpoints, evaluation reports).

### Checkpoints in Git

The runs used the shoe code before it was committed; it was committed
afterwards as `b0490d4`. Both trackers are committed with Git LFS (owner
request 2026-11-13), each with its sha256 in a `.sha256` file next to it:

| Checkpoint | Source | sha256 |
| --- | --- | --- |
| `models/stage1/stage1-4ds-fast_policy_0183061.pt` | stage1-4ds-fast, iteration 183,061 (Miniverse run `trn_7e8883a99d8b404e9e244e031ac32daf`), the zero-shot baseline and fine-tune start | `1cec30dc7f8a4b112024662d392cff2b788199ca0e2ef8e265f471d5ba9ef556` |
| `models/stage1/shoeft-b-shoes75_policy_0203061.pt` | Arm B, iteration 203,061 (`shoe_probability` 0.75, `shoe_context` true) | `b4aa671afe6cf99a394216b28a1e4d51675e453a81c4a634520015eceb92c629` |

They are tracker-only policy states (`cfg`, `iteration`, `tracker`,
`vector_steps`) that load as `Tracker`, as `gpc-evaluate-stage1` does. They
do not contain the world model, critic, optimizer or replay, so training cannot
resume from them. Run `git lfs pull` after cloning to fetch them.
