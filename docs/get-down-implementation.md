# Get-down CoLA RLFT (AMP) implementation record

This file records how `src/gpc_mjlab` implements the get-down CoLA task on
the frozen Stage 2 prior (spec, "Get-down CoLA RLFT with AMP"), the
engineering choices and the validation and run evidence. The task is a
Safe-Fall variant: starts, task input, episodes, KL weight, PPO, impact
terms, push evaluation, checkpoints and Miniverse bundle are the Safe-Fall
ones ([safe-fall-implementation.md](safe-fall-implementation.md)) unless
stated.

## Package map

| Module | Responsibility |
| --- | --- |
| `rl/amp.py` | `AmpDiscriminator`: running input normalization, LSGAN loss with reference gradient penalty and output-layer weight penalty, style reward |
| `tasks/get_down/mdp.py` | AMP frame (85) and transition (170) features, lateral-axis heading frame, on-back gate, pelvis-height reward, reference transitions from prepared clips |
| `tasks/get_down/rl/get_down_cfg.py` | `GetDownCfg(SafeFallCfg)`: posture terms off, pelvis and AMP weights, reference clips, discriminator settings, 8 s episodes |
| `tasks/get_down/rl/get_down_env.py` | `GetDownEnv(SafeFallEnv)`: adds the pelvis term, the step's AMP transition and get-down diagnostics |
| `tasks/get_down/rl/get_down.py` | `GetDownTrainer(SafeFallTrainer)`: style reward in collection and evaluation, discriminator updates, resume state |
| `tasks/get_down/rl/get_down_run.py`, `scripts/train_get_down.py` | Run naming, bundle labels, provenance of the reference; thin CLI |

Shared hooks rather than copies: `ColaTrainer.step_reward` (task reward of
one step; the AMP trainer adds its style reward), the Safe-Fall push
evaluation's peak and settled metrics as class tables, and the Safe-Fall
export's bundle name, description and controller labels (`look`).
`gpc-check-miniverse-safe-fall` exercises get-down revisions unchanged
(controller 0 is the task policy, 1 damping).

## Engineering choices

### Reward

Per step, without dt scaling:

| Term | Form |
| --- | --- |
| AMP style | `amp_weight * max(0, 1 - 0.25 (D(s, s') - 1)^2)`, weight 1.0 |
| Pelvis height | `pelvis_weight * clamp(1 - max(h - 0.10, 0) / (0.78 - 0.10), 0, 1) * clamp(chest_up, 0, 1)`, weight 0.5: linear from the frozen prior's standing pelvis height to the reference's lying height, scaled by the world-z component of the torso's chest axis so that a squat or a face-down pose earns little of it (added for run B; run A had no chest factor) |
| Impacts | Safe-Fall whole-body (0.007 above 327 N), torso (0.014 above 150 N) and wrist (0.014 above 100 N) terms with the same 500-iteration ramp from 0.0002/0.0004/0.0004 and the first-step mask |
| Regularizers | Safe-Fall action rate (0.1) and joint limits (10.0) |
| KL | 0.05 times KL(adapted ‖ prior), as Safe-Fall |

The Safe-Fall posture terms (horizontal, low torso, pose precision,
stillness, arms down) are zero: AMP supplies the posture and the manner of
getting down, the pelvis term supplies the goal.

### AMP

- Reference (run B): five bones-floor (`dollhouserobotics/dollhouse-g1-bones-floor`
  `164c84a2`) takes of `spread_out_R_001`: `A428_M`, `A429`, `A429_M`,
  `A430` and `A430_M`, at 50 Hz. In each, the performer squats, sits and
  rolls back onto the back with arms and legs spread, lies still, then
  stands up again. Each clip is cropped automatically from its first frame to
  1.5 s before the end of its first on-back stretch (torso below 0.2 m,
  chest within 37° of up), which also removes a pop in `A430` at about 8 s.
  `A432` (peak downward pelvis speed 1.36 m/s) and `A431_M` (tips back with
  the legs kicking up, seen in a kinematic render) are left out; `A428` and
  `A431` are not in the prepared corpus. The takes come from the 14
  bones-floor clips that go from standing (pelvis above 0.7 m) to lying on
  the back; `A429` has the longest smooth descent (pelvis above 0.7 m to
  torso lying in 1.8 s), the lowest peak downward pelvis speed (0.63 m/s)
  and the lowest joint jerk.
- Reference (run A): `A429` and its mirror only, 0 to 7.5 s (750
  transitions).
- Frame (85): pelvis height; pelvis forward and up axes in the heading
  frame; pelvis linear velocity in the heading frame; pelvis angular
  velocity in the pelvis frame; joint positions and velocities; torso,
  head, hands and feet positions relative to the pelvis in the heading
  frame. The heading comes from the pelvis lateral axis: the usual
  forward-axis heading degenerates lying on the back. Yaw and planar
  translation invariance checked on the reference states. All from the
  clean simulator state; reference velocities are the prepared corpus's
  50 Hz finite differences.
- Discriminator: 170 → 1024 → 512 → 1 ReLU MLP; input standardized by
  running statistics initialized on the reference and updated with each
  rollout's policy transitions and an equal number of reference draws;
  normalized inputs clipped at ±5. LSGAN targets +1/-1, gradient penalty 10
  (the AMP paper's value; run A used 5) on reference samples, output-layer
  weight penalty 0.05, AdamW 1e-4 (weight decay 1e-4), clip-norm 25.
- Policy replay (run B): each rollout's 131,072 policy transitions enter a
  ring buffer of the latest 1,048,576 (eight rollouts). Per iteration the
  discriminator takes 32 minibatches of 4096 policy transitions drawn
  uniformly from the buffer, each against 4096 reference draws. The buffer
  and its pointers are part of the resumable state. Run A trained on one
  pass over the latest rollout only.
- The style reward of a step uses the discriminator of the collecting
  iteration; the discriminator trains after that iteration's PPO update.
  Evaluation scores the same reward.

### Episodes and evaluation

- Safe-Fall starts (50% joystick-rollout bank states at a uniform heading,
  50% perturbed archive states) and staggered clocks; 8 s bootstrapped
  episodes (the reference needs about 3 s to lie down); termination only
  for a joint 1 rad beyond its range or a diverged simulation.
- Evaluation: the Safe-Fall push evaluation (16 pre-fall bank states × 9
  push conditions, 8 s), with the frozen prior and damping mode at
  iteration 0. Added metrics: peak downward pelvis speed, settled on-back
  rate (torso below 0.2 m with the chest within 37° of up) and settled
  pelvis height over the last second; per-push on-back rate.
- Bundle: the Safe-Fall graph and controller with the start, push and
  controller switchers; controller labels "Get down" and "Damping
  (approximate)".

## Validation evidence

Hardware: Vast 59908036 (offer 57970553), 1 × RTX 4090, 96 cores,
125 GB RAM, Los Angeles (egress via Tokyo), about 845/560 Mb/s,
$0.405/h. It was the cheapest verified 4090 or 5090 with ≥500/200 Mb/s and
reliability above 0.98 whose address was outside mainland China (cheapest
5090: $0.47/h). The cheaper offer 54483241, listed as Poland, sat in
Zhengzhou, CN; uploads from the orb ran at about 13 KB/s, so it was
destroyed after about 10 minutes. Driver 580.178, image
`nvidia/cuda:13.0.1-devel-ubuntu24.04`, torch from `uv.lock`.

| Input | Identity |
| --- | --- |
| Stage 2 prior | `stage2-w1024-noadv` `policy_0023000.pt`, sha256 `6619dfc6…a811`, prior digest `fc046db098852438` (the newest Stage 2 checkpoint; copied from the Safe-Fall thread's orb) |
| Motion archive | `gpc-prepare-motions --datasets bones-15h-basic bones-floor g1-getups g1-crawl`: `clipsSha256` `ac56b2b4…04cb` and `manifest.json` sha256 `c128436f…2613`, both identical to the Safe-Fall run's archive |
| Start bank | The Safe-Fall joystick-rollout bank, sha256 `1be648f4…a628` |
| AMP reference (run A) | `spread_out_R_001__A429` and `_M` (bones-floor, 759 frames each), 0 to 7.5 s: 750 transitions, digest `1f24cddd063ffaf4` |
| AMP reference (run B) | `spread_out_R_001__A428_M` (631 frames), `A429`, `A429_M` (759), `A430`, `A430_M` (787), cropped at 6.84, 7.04, 7.08, 7.36 and 7.36 s: 1784 transitions, digest `8e51771a88d375f4` |

| Check | Result |
| --- | --- |
| Reference playback | Kinematic render of the cropped clip: squat, sit, roll back, spread-eagle on the back from about 3 s and still to 7.5 s; no floating, jumps or floor penetration |
| AMP frame | Rotating the reference states by 1.1 rad of yaw and moving them by (3, -2) m changes the frame by at most 7e-7. The lying frame's pelvis forward axis is (−0.11, 0.01, 0.99) in the lateral-axis heading frame, so the heading stays defined lying on the back |
| Probe (1024 envs, scratch script) | Frozen prior: style reward 0.68 (untrained discriminator), settled pelvis 0.76 m; damping: settled pelvis 0.12 m, on-back 0.42, peak floor force 3.51 kN. Three iterations: discriminator accuracy 0.88 → 0.94, policy style reward 0.67 → 0.56, training state preserved, frozen weights unchanged |
| Safe-Fall evaluation refactor (A/B, 64-env trainer, scratch script) | Old and new trees give the same metric keys; damping-mode values agree to 0.1% (3.510 vs 3.507 kN, lying 0.849 both); frozen-prior values differ only by sampling noise (1.29 vs 1.31 kN) |
| Export with random nonzero adapters | 32 parity samples: 0 token mismatches, targets 8.3e-7, task history 3.6e-7; ONNX step 25 ms. Native MuJoCo through the bundle's own `policy.py`: 1 token mismatch in 600 get-down steps (CDF boundary), action difference ≤ 3.3e-6; damping drops 4.95 and 5.28 kN, as Safe-Fall's |
| Resume state | Discriminator, its optimizer, normalizer, generator and step count round-trip through `resumable_state`/`load_resumable` |
| Smoke run and resume | `runs/get-down-smoke` (1024 envs, intervals 5, impact ramp 10), Miniverse `trn_a9ff79b685214bb9b5bc1cac292982f5`: checkpoints 5 and 10 ready; resumed at 10 into the same run, checkpoint 15 ready (`tck_5b684ae07a6b4c6ca5314158279a9078`); training state preserved at 0, 5, 10 and 15; 7.0–7.5 s per iteration. Marked `completed` with all 24 samples acknowledged |
| Miniverse controls (`gpc-check-miniverse-safe-fall`, smoke checkpoint 10, `brv_bbfcf084ee62429cb36f1b207b639281`) | Both sessions passed in Miniverse's sandbox with the commands applied. Get down (barely trained): stays standing, torso 0.82 m, peak contact 495 N. Damping: collapses to torso 0.18 m, peak 1.10 kN |

## Full run (launched 2026-11-09)

| Item | Value |
| --- | --- |
| Host | Vast 59908036, as above |
| Code | Local `4b91d98` (clean tree on the host) |
| Miniverse | Run `trn_9d63022e532a4c7da95d1e8b5c6a8960`, source revision `brv_7434887d1050436983ca6770d00eaa9b` |
| Budget | At most 2000 iterations (262 M transitions), about 7 h at 12.5 s per iteration; stop early at a plateau: from iteration 1000, the mean of the last five evaluations against the five before gains under 1% in task reward and under 0.01 in settled on-back rate, and the peak floor force falls by under 0.02 kN |

```bash
gpc-train-get-down --prior /root/priors/stage2_w1024_noadv_policy_0023000.pt \
  --motions /root/data/motions --starts /root/data/safe_fall_starts.pt \
  --run-dir runs/get-down-s2noadv-23000 --iterations 2000 --device cuda:0
```

Frozen-prior baseline (iteration 0, 144 seeded push trials): task reward
0.386 per step, style reward 0.68, settled on-back rate 0, settled pelvis
0.76 m, peak floor force 1.39 kN, peak downward pelvis speed 0.62 m/s,
training state preserved. The first metric flush failed with Miniverse's
`RRD query exceeded time limit` and was kept in the spool for retry.

### Outcome (stopped at iteration 611: the policy learned to squat)

The hourly check stopped the run under its rule: by iteration 600 the settled
on-back rate had to be at least 0.1. Every evaluation preserved the training
state, and iterations averaged 12.8 s.

| Evaluation | Frozen prior (0) | Damping (0) | 100 | 200 | 300 | 400 | 500 | 600 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Settled on-back rate | 0 | 0.49 | 0.78 | 0.11 | 0.03 | 0 | 0 | 0.004 |
| Settled pelvis height | 0.76 m | 0.09 m | 0.10 m | 0.16 m | 0.34 m | 0.33 m | 0.31 m | 0.37 m |
| Settled torso height | 0.80 m | 0.09 m | 0.10 m | 0.19 m | 0.39 m | 0.37 m | 0.36 m | 0.42 m |
| Peak floor force | 1.39 kN | 3.50 kN | 2.58 kN | 2.47 kN | 1.55 kN | 1.28 kN | 1.18 kN | 1.18 kN |
| Peak torso force | 0.02 kN | 1.96 kN | 0.74 kN | 0.11 kN | 0.01 kN | 0 | 0 | 0 |
| Peak downward pelvis speed | 0.62 m/s | 2.14 m/s | 1.07 m/s | 0.97 m/s | 0.77 m/s | 0.72 m/s | 0.68 m/s | 0.72 m/s |
| AMP style reward | 0.68 | 0.66 | 0.19 | 0.16 | 0.20 | 0.17 | 0.14 | 0.16 |
| Task reward per step | 0.39 | -2.10 | 0.19 | 0.29 | 0.27 | 0.31 | 0.32 | 0.30 |
| KL to the base | 0 | — | 0.61 | 1.01 | 1.10 | 1.23 | 1.40 | 1.20 |

By iteration 100 the policy lay down on its back in 78% of trials, falling
fairly fast (1.07 m/s, 0.74 kN peak torso force). As the torso-impact weight
ramped toward its final value (iteration 500), it gave up lying for a
controlled deep squat with the pelvis at about 0.3 m: no torso contact and
lower floor forces. In native MuJoCo through the exported bundle, checkpoint
600 stands for about 2.5 s from the standing start, then squats; after a
1 m/s backward push it squats within 2 s. Neither rollout reaches the floor
with its back.

Two causes, from the metrics:

- The goal does not require the back. The pelvis term pays about 72% of its
  weight for a squat at 0.29 m, and lying costs torso-impact penalties.
- AMP gave almost no shaping. The discriminator separated the policy from
  the reference within about 50 iterations (accuracy 0.98, then 0.999 from
  iteration 100) and stayed there, so the style reward sat at 0.12–0.2 for
  any posture. The reference is only 750 transitions from one clip and its
  mirror, against a 1024–512 discriminator with gradient penalty 5.

The host lost all outbound connectivity from about iteration 330 (DNS and
direct-IP HTTPS failed; inbound SSH kept working). Checkpoints 100, 200
and 300 are published `ready`. Checkpoints 400, 500 and 600 were exported
and parity-checked (600: largest action difference 2.9e-6, no token
mismatches over 32 samples) but are not published; their exports and the
publish ledger are in the records. Metric flushes failed 159 times: at
first with Miniverse's RRD time limit, then from iteration 330 on DNS. The
samples were kept in the SDK spool and `metrics.jsonl`. After the run, the
spool was drained from the orb (all 624 samples acknowledged) and the
Miniverse run was marked `stopped`.

The trainer received SIGINT at iteration 611 (the iteration-600 evaluation
had confirmed the rule) and a second SIGINT to skip waiting on publishes that
could not reach Miniverse. Records are in `runs/get-down-s2noadv-23000-records/`
on the orb of this thread (not in Git), verified against the host's sha256
(`records.sha256`): config, ledgers, metrics, preservation log, the SDK
spool, `resume.pt`, `latest.pt` (iteration 600), `policy_0000500.pt`, export
reports, the gzipped log, and the export directories for 400, 500 and 600
(`exports/exp*.tar`) needed to publish them later. Vast instance 59908036 is
destroyed after about 3.6 h (about $1.50 to $1.85; the instance reported
$0.405/h at rental and $0.511/h with storage at the end), plus about 10
minutes on the first instance.

The owner agreed to relaunch with the proposed changes: the pelvis-height
term scaled by the chest facing up, five reference takes instead of one
take and its mirror, gradient penalty 10 (the AMP paper's value) and a
replay buffer of recent policy transitions (run B below).

## Run B (launched 2026-11-09)

Changes from run A: the chest-up factor on the pelvis-height term, the
five-take reference (1784 transitions), gradient penalty 10 and the
1,048,576-transition policy replay buffer. Everything else, including the
starts, episodes, impact terms and their ramp, evaluation and budget, is
unchanged.

| Check | Result |
| --- | --- |
| Probe (1024 envs, scratch script, with `A431_M` and a 1.0 s tail) | Resume round trip restores the discriminator, its optimizer, generator, replay buffer and pointers; training state preserved; frozen weights unchanged. On the reference states the pelvis term pays 0 during the squat and 0.486 lying on the back |
| Smoke run and resume | `runs/get-down-b-smoke` (1024 envs, intervals 5, impact ramp 10), Miniverse `trn_0487cc1c385c4987a7bc1d710de1656e`, source revision `brv_56b31d0822ab47e69faa8e9e8fd7baa0`: checkpoint 5 ready (`tck_135d004327ff4fa5b44f618ac345f9dc`); resumed at 5 into the same run; checkpoint 7 ready (`tck_0ae7e0d9de33439c82de0eeb9d167abe`, revision `brv_768b6ae4f09648fda33f8c8cbbe37546`); marked `completed` with all 14 samples acknowledged; training state preserved at 0, 5 and 7; 6.8–9.0 s per iteration. Standing pays 0.004–0.008 of the pelvis term per step; discriminator accuracy 0.84 → 0.93 over seven iterations (run A's smoke: 0.88 → 0.94 in three) |

| Item | Value |
| --- | --- |
| Host | Vast 59942534 (offer 58765420), 1 × RTX 4090, 48 cores, 251 GB RAM, Burnaby, Canada (TELUS), $0.364/h, driver 610.57; uploads to and from Miniverse and the orb are fast |
| Code | Local `34064e1` (clean tree on the host) |
| Miniverse | Run `trn_c427aade76f0479b92d9364bd0087ea8`, source revision `brv_171d9449d8744d12abcfabcd44720642` |
| Budget | At most 2000 iterations (262 M transitions), about 7 h at 12.8 s per iteration; the plateau rule of run A. The hourly check stops the run if the settled on-back rate is below 0.1 at iteration 600 or the policy falls fast |

```bash
gpc-train-get-down --prior /root/priors/stage2_w1024_noadv_policy_0023000.pt \
  --motions /root/data/motions --starts /root/data/safe_fall_starts.pt \
  --run-dir runs/get-down-b-s2noadv-23000 --iterations 2000 --device cuda:0
```

Frozen-prior baseline (iteration 0, 144 seeded push trials): task reward
0.401 per step, style reward 0.69, settled on-back rate 0, settled pelvis
0.76 m, peak floor force 1.35 kN, peak downward pelvis speed 0.61 m/s,
training state preserved.

### Outcome (stopped at iteration 1424; result: checkpoint 1000)

The owner stopped the run at iteration 1424 after the evaluation's settled
on-back rate fell from iteration 1100. Every evaluation preserved the training
state, no metric flush failed, and iterations averaged 12.4 s.

| Evaluation | 0 | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 | 1100 | 1200 | 1300 | 1400 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Settled on-back rate | 0 | 0.35 | 0.99 | 0.04 | 0.57 | 0.98 | 0.98 | 0.99 | 1.00 | 0.99 | 0.98 | 0.82 | 0.40 | 0.17 | 0.24 |
| Settled pelvis height (m) | 0.76 | 0.50 | 0.07 | 0.74 | 0.31 | 0.08 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.15 | 0.48 | 0.66 | 0.60 |
| Peak floor force (kN) | 1.35 | 1.77 | 2.51 | 1.24 | 1.95 | 2.08 | 2.02 | 1.97 | 2.04 | 1.93 | 1.90 | 1.79 | 1.45 | 1.23 | 1.28 |
| Peak downward pelvis speed (m/s) | 0.61 | 0.78 | 1.01 | 0.45 | 0.77 | 0.80 | 0.80 | 0.76 | 0.77 | 0.77 | 0.75 | 0.71 | 0.58 | 0.48 | 0.49 |
| AMP style reward | 0.69 | 0.38 | 0.32 | 0.29 | 0.35 | 0.45 | 0.38 | 0.33 | 0.35 | 0.32 | 0.38 | 0.38 | 0.29 | 0.23 | 0.23 |
| Task reward per step | 0.40 | 0.29 | 0.39 | 0.22 | 0.33 | 0.55 | 0.50 | 0.44 | 0.45 | 0.42 | 0.47 | 0.43 | 0.29 | 0.20 | 0.21 |
| KL to the base | 0 | 0.41 | 0.84 | 0.46 | 0.93 | 1.33 | 1.36 | 1.50 | 1.50 | 1.48 | 1.61 | 1.51 | 0.91 | 0.59 | 0.65 |

The chest-up factor fixed run A's failure: the policy lies on its back
rather than squatting. It dipped toward standing once at iteration 300,
while the impact weights ramped up, and recovered by 500. From 1100 the
evaluation's settled on-back rate fell (0.24 at 1400), but the training
rollouts did not lose the skill: their on-back fraction, style, pelvis and
impact rewards stayed flat (on-back 0.33–0.36 per 100-iteration window from
500 to 1300). The policy instead waits longer before it starts down. The
evaluation scores only the last second of 8 s from a standing or pushed
start; checkpoint 1000 already waits about 3 s from standing and 6 s after
a forward push, and checkpoint 1400 waits beyond 8 s. The discriminator stayed at 0.93–0.97
accuracy throughout; the style reward peaked at 0.45 (run A: 0.12–0.2).
The descent stays faster than the reference (about 0.75 against 0.63 m/s)
and the peak floor force (1.9 kN) stays above the frozen prior's.

Checkpoint 1000 (`tck_d4c26af4aa2446b899f1fc2a57079537`, revision
`brv_38b78853cdf84849bc22a2ae205c66e0`) is the result: on-back rate 0.98,
peak floor force 1.90 kN, peak downward pelvis speed 0.75 m/s. Checkpoints
100 to 1400 are all published `ready`.

| Check of checkpoint 1000 | Result |
| --- | --- |
| Miniverse controls (`gpc-check-miniverse-safe-fall training-trn_c427aade76f0479b92d9364bd0087ea8@brv_38b78853cdf84849bc22a2ae205c66e0 --seconds 8`) | Both sessions passed in Miniverse's sandbox. Get down: lies down, settled torso 0.06 m, peak contact 1.15 kN. Damping: torso 0.18 m, peak 1.10 kN |
| Native MuJoCo through the bundle's `policy.py`, 12 s | Standing start: stands about 3 s, then squats deep, sits and rolls onto the back with arms and legs spread; lying with the chest up (0.98–0.99) from 7 s. 1 m/s backward push: steps, squats, sits and rolls back; lying from 4 s. 1 m/s forward push: stands about 6 s, then the same sequence; lying from 10 s. No face-down or kneeling poses. Checkpoint 1400 stays standing for 8 s in all three starts |

Miniverse run `trn_c427aade76f0479b92d9364bd0087ea8` is marked `stopped`
with all 1454 samples acknowledged. Records are in
`runs/get-down-b-s2noadv-23000-records/` on the orb of this thread (not in
Git), verified against the host's sha256 (`records.sha256`): config,
ledgers, metrics, preservation log, the SDK spool, `resume.pt` (iteration
1400), `latest.pt`, `policy_0001000.pt`, export reports, the controls
report and the gzipped log. Vast instance 59942534 is destroyed after about
5.8 h, including setup and the smoke run (about $2.10 at $0.364/h; the
instance reported $0.471/h with storage at the end, about $2.75).

Swapped in for Safe-Fall in the crouch thread's walk/crouch/walk schedule
(0.8 m/s forward), checkpoint 1000 did not reach the floor in a 2 s window
in any of 4 seeds; with a 6 s hold, 3 seeds lay flat 3.1–3.9 s after the
switch and one sank only to 0.68 m.

Possible next steps (not agreed; hypotheses for the delay, not tested):
crop each reference clip's standing lead-in (about 1 s) so standing still
stops looking like the reference; raise gamma from 0.99 (about a 2 s
horizon at 50 Hz) to 0.995 so the lying reward counts when the policy
decides to start; cap the descent with a penalty on downward pelvis speed
above about 0.65 m/s or a weaker discriminator; and keep the best
checkpoint by evaluation, stopping after several declining evaluations.

Checkpoint 1000's native checkpoint (`policy_0001000.pt`, sha256
`98d331c8832cf7c5bfd9a664d87b5ff43587d949f1b158c2e0e4117a52a76b30`, with
the adapters, frozen prior and tracker) is committed with Git LFS at
`models/get-down/get_down_b_policy_0001000.pt` (owner request
2026-11-13; sha256 also in the `.sha256` next to it), loadable with
`safe_fall_run.policy_from_state`. Run `git lfs pull` after cloning to fetch
it.

## Speed experiments (2026-11-20)

Same prior, code, starts bank, host and command form as the Safe-Fall speed
experiments (see [safe-fall-implementation.md](safe-fall-implementation.md),
"Speed experiments"), with `gpc-train-get-down`, run B's settings and seed
1729. The fast recipe is now the `RlftCfg` default. Under it the
discriminator still samples the latest 1,048,576 policy transitions (16
rollouts) and makes the same number of updates per transition; the AMP
kinematics in `step` replay a CUDA graph in every configuration.

| Run | Settings | s/iteration | Settled on-back rate by evaluation (iteration: rate) |
| --- | --- | --- | --- |
| `gd-base` | source recipe, options off | 8.01 | 100: 0.81, 200: 0.31, 300: 1.00, 400: 0.88 (54 min) |
| `gd-opt` | source recipe, options on | 6.24 | 100: 0.75, 200: 0.98 (21 min) |
| `gd-fast` | fast recipe | 3.11 | 100: 0.99 (5 min), 200: 0.60, 300: 1.00, 400: 0.04, 500: 1.00, 600: 0.97, 700: 0.17 (38 min) |

In evaluations with an on-back rate of at least 0.97, the pelvis settled at
0.064–0.080 m with a peak floor force of 1.66–2.15 kN, as run B did
(1.9–2.1 kN). AMP style reward
in those evaluations was 0.32–0.49.

The fast recipe first lies on its back in a quarter of the wall time. None
of the three is stable: the evaluation swings between lying down and
standing in all of them, as run B's did after iteration 1000. The training
rollouts' on-back fraction swings with it (0.27–0.49 per 50-iteration window
for `gd-fast`, 0.14–0.56 for `gd-base`, from iteration 50) at a discriminator accuracy of
0.94–0.96 in both. The swing is a property of the task, not of the recipe,
and the fast recipe does not fix it. Pick a checkpoint from an evaluation
with a high on-back rate (as with run B's checkpoint 1000), for example
`gd-fast` 300 or 500.

Every evaluation preserved the training state (5, 3 and 8). Every export was
published (gd-base 100–400, gd-opt 100–200, gd-fast 100–700); at most 2 of
32 parity samples differed by a token. Some native-MuJoCo closed loops ended
standing (`gd-base` 100 and 200, `gd-opt` 100, `gd-fast` 200 and 400), in
line with the swings. The runs were stopped with SIGINT.

## Run without state-estimated inputs (2026-11-22)

Decision (owner, 2026-11-22): the get-down CoLA must not depend on state
estimation. Its task frame (shared with Safe-Fall) is now torso gravity and
torso angular velocity only, 30-D over five frames instead of 60-D; heights
and pelvis linear velocity moved to the critic (spec, "No state estimation in
CoLA inputs"). The exported graph's `past_task` input is 24-D instead of 48-D,
so a robot runtime built for the earlier get-down needs its export/wrap step
updated.

| Item | Value |
| --- | --- |
| Code | gpc-mjlab `8d29b26` on top of `aaf9166` |
| Prior | Stage 2 `run/cq-4ds-prior-cbcb` checkpoint 26000 (payload `57bec56e…`) |
| Starts | Safe-Fall start bank from the upright joystick CoLA checkpoint 1500 (sha256 `b5ed28ed…`) |
| Command | `gpc-train-get-down --prior …policy_0026000.pt --motions /root/data/motions --starts /root/data/safe_fall_starts.pt --run-dir runs/get-down-noest-cq4ds-26000 --iterations 800 --set numbered_interval=100` |
| Hardware | Vast RTX 5090 (GPU 1, Safe-Fall on GPU 0), 3.29 s/iteration, 49 min |
| Control | `run/get-down-cola-cq4ds-9f49` checkpoint 400 (same prior and recipe, 60-D state-estimated input) |
| Storage | HF `dollhouserobotics/dollhouse-g1-gpc` branch `run/get-down-noest-cq4ds-85c6`, checkpoints 100–800, exports at 700 and 800, latest 700 |

| Evaluation | Reward | AMP style | On back | Settled pelvis | Peak floor force |
| --- | --- | --- | --- | --- | --- |
| 100 | 0.04 | 0.68 | 0.94 | 0.08 m | 1.91 kN |
| 200 | 0.49 | 0.54 | 0.34 | 0.49 m | 1.47 kN |
| 300 | 0.68 | 0.62 | 0.93 | 0.09 m | 1.90 kN |
| 400 | 0.57 | 0.39 | 1.00 | 0.07 m | 1.83 kN |
| 500 | 0.50 | 0.47 | 0.41 | 0.45 m | 1.37 kN |
| 600 | 0.34 | 0.34 | 0.39 | 0.48 m | 1.44 kN |
| 700 (selected) | 0.56 | 0.36 | 1.00 | 0.07 m | 1.57 kN |
| 800 | 0.50 | 0.30 | 1.00 | 0.06 m | 1.57 kN |
| Control 400 (60-D input) | 0.77 | 0.66 | 0.99 | — | 1.87 kN |

The evaluation swings between lying and standing as in every earlier run.
Checkpoint 700 was selected: on-back 1.00, reward within 0.02 of the best
on-back evaluation (400) and lower peak floor force. In the native-MuJoCo
render from the bundle's ten named start/push conditions every rollout
settles with the pelvis at 0.064–0.068 m (control 400: 0.064–0.080 m), peak
floor force 1.03–1.64 kN, mean 1.25 kN (control: 1.37–2.13 kN, mean 1.68 kN).
The task reward is 28% lower and the AMP style reward fell from 0.68 to
0.30–0.39 over training (control 0.66), so the motion matches the reference
get-down less closely. Every evaluation preserved the training state. The
trained export graph is bitwise invariant to base position, height and linear
velocity in `robot_state` and responds to the gyro. Not verified: resume from
the uploaded checkpoint, hardware behavior.
