# Stage 1.5 implementation record

This file records how `src/gpc_mjlab` implements the Stage 1.5 contract in
[gpc-mjlab-stage1-spec.md](gpc-mjlab-stage1-spec.md#stage-15-acquisition-and-consolidation),
the engineering choices made where the spec leaves details open, and the
validation evidence. Engineering choices are ours. They are not Extreme-RGMT,
SuperMimic or Robo-GPC paper values. Every Stage 1 contract and engineering
choice in [stage1-implementation.md](stage1-implementation.md) still applies
unless this file says otherwise.

## Package map

| Module | Responsibility |
| --- | --- |
| `tasks/tracking/rl/stage15_cfg.py` | `Stage15Cfg(Stage1Cfg)`: role fraction, required consolidation weight, stage-transition choices |
| `tasks/tracking/rl/stratification.py` | Stage 1 freezing, 10 s segmentation, five-rollout evaluation, manifest helpers, evaluation and example clip selection |
| `tasks/tracking/rl/stage15.py` | `Stage15Trainer(Stage1Trainer)`: role sampler and environment, two role replays, world-model mixing, consolidation loss, role-separated evaluation, resume identity |
| `tasks/tracking/rl/stage15_run.py` | `Stage15Run(Stage1Run)`: Miniverse binding with mastered/challenging switcher references |
| `scripts/{stratify,train,evaluate}_stage15.py` | Thin CLIs |

Stage 1 code changes only through one hook: `Stage1Trainer.backward_actor`,
which Stage 1 implements as `loss.backward()`. Stage 1 numerics, metrics and
checkpoints are unchanged. The loop, imagination, critic fitting, world-model
rollout, export, parity, closed-loop check, telemetry and checkpoint
publication are reused as they are.

## Workflow

```bash
# 1. Stratify with the accepted Stage 1 run's resume.pt (freezes a copy).
uv run gpc-stratify-stage15 --motions data/motions \
  --stage1 runs/<stage1-job>/resume.pt --out runs/<strat> --envs 4096
# 2. Train; consolidation_weight is required and has no default.
uv run gpc-train-stage15 --motions data/motions \
  --stratification runs/<strat>/stratification.json --run-dir runs/<job> \
  --iterations <N> --set consolidation_weight=<value>
# Resume: rerun the same command (or without --set).
# 3. Matched-seed role evaluation plus the preservation report.
uv run gpc-evaluate-stage15 --motions data/motions --run-dir runs/<job> \
  --report runs/<job>/evaluation_report.json
# 4. Exercise a published checkpoint revision's switcher.
uv run gpc-check-miniverse BUNDLE@REVISION --motions 8 --report runs/<job>/check.json
```

Every policy checkpoint is exported, parity-checked and published by the
Stage 1 code path. There is no separate export CLI, the same as Stage 1.

## Stratification

- **Initialization file.** Stage 1 overwrites `resume.pt` in place, and its
  policy checkpoints hold no world model or critic. `gpc-stratify-stage15`
  therefore copies the tracker, world model, critic, optimizer states, config,
  iteration and vector steps into `<strat>/stage1_init.pt`. It records the
  copy's sha256, the tracker content digest and the source file's path and
  sha256. Stage 1 replay, sampler and RNG are not carried over.
- **Segmentation (partial clips).** A source motion with at most 500 policy
  steps (10 s) is one clip. A longer motion is split into consecutive 500-step
  clips from frame 0; consecutive clips share their boundary frame
  (`overlap_frames = 1`). If frames remain, one more 500-step clip is aligned
  to the motion end and overlaps its predecessor by `overlap_frames` frames. Every
  frame is covered, no clip exceeds 10 s, no tail is dropped and no clip
  shorter than 10 s is cut from a long motion. Segment names are
  `<source>@<start frame>`. Each segment inherits its source's split, group and
  category, so the source-disjoint split is preserved.
- **Rollouts.** These use a separate `RealEnv` with the Stage 1 reset
  perturbation, physical randomization and sensor noise, deterministic actions
  with the same ±5 numerical guard and no action noise. Each rollout starts at
  frame 0 of its clip. The episode limit is above the clip length, so reaching
  the clip end is a success and never a coincident timeout. Success means
  reaching the clip end without a SuperMimic physical failure. Mastered means
  at least 4 of 5 successes.
- **Seeds.** (clip, rollout) rows fill the env slots in order. Batch `b` forks
  the global RNG and seeds it with `seed + b`. The manifest records each
  rollout's batch seed, slot, outcome, steps and normalized return. Because
  the seed depends on the batch layout, an exact repeat needs the same `--envs`
  and device. Both are recorded in the protocol.
- **Manifest.** `stratification.json` (schema
  `gpc-mjlab/stage15-stratification/v1`) records the code revision, the init
  identity, the prepared-corpus identity (manifest sha256, revision and array
  checksums), the protocol, per-split/role clip counts and hours, and every
  segment. The CLI refuses to overwrite an existing manifest, because the
  partition is fixed for the first experiment.
- **Empty sets.** Stratification always writes the manifest and warns when a
  training role is empty. Training refuses a partition without at least one
  challenging and one mastered training clip. With no challenging clips there
  is nothing to acquire. With no mastered clips the consolidation term is
  undefined. Silently falling back to Stage 1 training or to pure acquisition
  would be a different experiment. Empty validation groups are skipped in
  evaluation.

## Training roles

- **Environment allocation.** `n_acq = floor(0.8 n + 1/2)`, clamped so each
  role keeps at least one env. At 4096 envs this gives 3277 acquisition and 819
  consolidation envs. Env slots `[0, n_acq)` are acquisition, the rest are
  consolidation, and roles never change during a run.
- **Library and sampling.** The training library is the train-split segments,
  challenging first. Acquisition resets use a Stage 1 `ReturnSampler` over the
  challenging bins only, which is restricted and renormalized, with the same
  50/40/10 mix, temperature, EMA and within-bin starts. Only acquisition
  episodes update it. Consolidation resets draw a mastered clip uniformly, then
  one of its bins uniformly, then a frame uniformly within that bin. Episode
  timeout, reset perturbation and randomization are the same as Stage 1.
- **Replay.** There are two FIFO replays of 1000 steps per env, one per role.
  A replay's role is implied by which replay holds the transition, and clip
  labels index the Stage 1.5 library. Replay starts empty at the stage
  boundary. Stage 1 transitions come from a different policy and a different
  clip distribution, and Stage 1 `resume.pt` replays are reconstructed from
  library indices that no longer apply. The normal 64-step collection-only
  fill runs before the first update, and normalizers are not refitted.
- **World model.** Each of the 10 batches of 2048 eight-step windows takes
  `round(2048 × n_acq / n)` windows from acquisition replay (1638 at default
  settings) and the rest from consolidation replay. This is uniform over all
  real transitions.
- **Actor.** Stage 1 `imagine()` draws its 4096 imagination starts from
  acquisition replay only, so the imagined-return loss is unchanged. In
  `backward_actor`, Stage 1.5 adds `consolidation_weight` times the gradient of
  the consolidation loss. Stage 1's global-norm clip of 1.0, elementwise clip
  of 0.1 and single Adam step then apply to the sum.
- **Consolidation loss.** This is the batch mean, over `consolidation_batch =
  1024` consolidation-replay starts, of the squared Euclidean distance between
  the current and frozen Stage 1 normalized actions. The inputs are identical:
  the noisy logged history reconstructed with reset padding, including the
  previous executed action, plus the reference window. Each policy encodes
  with its own encoder. Actions are compared before the ±5 numerical guard,
  so the guard cannot hide a gradient. The batch size is our choice and is not
  calibrated against the 4096 imagined rollouts. No code matching is applied;
  code agreement is only logged.
- **Critic.** The critic is fitted only on acquisition imagination, using the
  Stage 1 procedure.
- **Stage transition (LR and optimizer).** By default (`refinement_lr=None`)
  Stage 1.5 continues Stage 1's cosine schedule from the Stage 1 iteration,
  `lr = Stage1.lr_at(init_iteration + i)`, and loads the Stage 1 Adam moments
  for all three optimizers (`reset_optimizers=false`). Setting `refinement_lr`
  gives a constant LR; setting `reset_optimizers=true` starts fresh Adam
  states. Neither is a calibrated scientific choice.
- **Contract checks.** `action_clip`, `value_horizon_frames`, `gamma`, `lam`
  and `episode_seconds` must equal the Stage 1 checkpoint's values.
- **Not implemented.** Adaptive PACE, STAR, re-stratification and multi-GPU.

## Required, uncalibrated settings

| Setting | Status |
| --- | --- |
| `consolidation_weight` (lambda_con) | No default. The run refuses to start without it. Calibrate against `actor/acquisition_grad_norm` and `consolidation/grad_norm`, which are both logged. ER's PPO value of 0.3 does not carry over to this loss |
| `consolidation_batch`, `refinement_lr`, `reset_optimizers`, iteration budget | Engineering defaults, not validated; record any change |
| Numeric acceptance gates | Open, as in the spec |

## Evaluation, preservation and resume

- **Evaluation.** A separate `RealEnv` runs the stratification protocol on
  fixed clips: up to 64 per (split, role) group, chosen by name hash, one
  rollout each, with seed `eval_seed`. The frozen Stage 1 tracker is
  evaluated once on the same seeds, and that baseline is stored in the
  resumable state. Logged per group: completion, failure, normalized return,
  episode length and tracking errors; the Stage 1 completion rate and
  `completion_gain_vs_stage1`; `retained_fraction` (refined success on
  matched-seed rollouts Stage 1 completed) and `acquired_fraction` (on those
  Stage 1 failed). Held-out model errors are measured on the validation-split
  rollouts.
- **Preservation.** The evaluation environment and forked RNG never touch
  training episodes, motion clocks, histories, counters, randomized fields,
  either replay or the sampler. The Stage 1 fingerprint, extended with the
  consolidation replay count and the teacher digest, is compared before and
  after every evaluation and logged as `eval/training_state_preserved`.
  Stratification uses its own process and environment.
- **Native checkpoints.** `checkpoints/policy_*.pt` keeps Stage 1's
  `policy_state()` layout (`tracker`, `iteration`, `vector_steps`, `cfg`) and
  adds `stage: "1.5"`, `init_checkpoint`, `init_tracker_digest` and
  `stratification_sha256`. This is the teacher contract agreed with Stage 2.
  `iteration` counts Stage 1.5 iterations from 0.
- **Resume.** `resume.pt` adds the identity, the consolidation replay, the
  teacher and the evaluation baseline. On resume, the Stage 1 checkpoint
  sha256, its tracker digest, the stratification sha256 and the role env
  counts must match; the stored teacher must match the Stage 1 tracker; the
  stored config must match any overrides. `miniverse.json` fixes the
  Miniverse run and the switcher segments, so a resumed run reuses both.
  Live episodes restart with fresh segment ids, as in Stage 1.
- **Miniverse.** Bundle `gpc-mjlab-stage15-<job>`, tags `stage1.5`. The
  switcher lists `examples_per_role = 4` challenging and 4 mastered segments,
  labeled `challenging | <segment>` and `mastered | <segment>`. Validation
  segments over 4 s come first, then training segments. Run provenance
  records the Stage 1.5 identity, stratification counts and protocol.
  Metrics include `roles/*`, `real/{acq,con}/*`, `episodes/{acq,con}/*`,
  `model/{acq,con}/state_loss`, `consolidation/*` and
  `actor/acquisition_*`, in addition to the Stage 1 metrics.

## Validation evidence (mechanics only)

This evidence predates the 90-scalar sensor frame with base linear velocity (spec, Observations). It used the earlier 87-scalar frame, and its smoke teachers and checkpoints do not load in the current code.

These are bounded CPU runtime checks in an orb (2 vCPU, about 3.9 GB, no GPU,
`torch 2.15.0+cpu`, `compile=false`). They validate mechanics, invariants,
resume, export and publication. They say nothing about refinement quality.
There is no accepted Stage 1 teacher yet. The teacher here is an untrained
12-iteration CPU Stage 1 smoke run (Miniverse
`trn_087289179c084b9f92c4a5560f2f363d`). It masters nothing.

Data: a scratch subset of 95 source motions from shard 3 of the pinned corpus
revision `7dae6da0`. It was prepared with the real resampler and split rule:
78 train and 17 validation sources, 44,020 frames. This is not the
validation corpus.

| Check | Command / probe | Result |
| --- | --- | --- |
| Segmentation | `gpc-stratify-stage15 --envs 48` on the subset | 95 sources produced 143 clips, all ≤ 501 frames. Every source frame is covered, and each segment's split equals its source's |
| Stratification | same | 715 rollouts in 243 s. 1 rollout succeeded, every clip is challenging (124 train, 19 val). The empty training mastered set is reported with a warning |
| Empty-set refusal | `gpc-train-stage15` on that manifest | `ValueError: Stage 1.5 needs both training roles: 124 challenging and 0 mastered` |
| Missing weight | `gpc-train-stage15` without `consolidation_weight` | `ValueError: consolidation_weight is required` |
| Reproducibility | two independent stratifications, `--max-sources 6`, same seed | 18 clips, identical per-rollout outcomes and steps, identical frozen-init sha256 |
| Training smoke | scratch partition with roles assigned by name hash (mechanics only); 16 envs (13 acq / 3 con), `consolidation_weight=1.0`, reduced batches; iterations 0→6, then a resume to 12 | Miniverse run `trn_42f5f8eb52e34101b6700a3997a99e96`. Checkpoints at step 6 (`tck_bcb44429…`, `brv_59a29f09…`) and step 12 (`tck_ea4aa01a…`, `brv_c2d90e6f…`) are both ready. Zero flush failures |
| Role separation | `resume.pt` inspection at step 6 | Acquisition replay clips 0–75 are all challenging (< 77), consolidation replay clips 83–119 are all mastered. The sampler covers only the 594 challenging bins. Model windows split 52/12 per batch of 64 |
| Stage transition | same | Teacher equals the Stage 1 tracker. Tracker, world model and critic changed; all normalizers are bitwise unchanged. Actor Adam step went from 12 to 18 (moments carried). LR follows Stage 1's schedule at Stage 1 iteration 12 + i. Replay holds 64 fill + 15 vector steps |
| Consolidation | scratch probe on a fresh trainer | At init: loss 0.0, max gradient 0.0, code agreement 1.0. After a +0.05 decoder output bias: loss 0.0675 (expected 27 × 0.05² = 0.0675). The combined gradient equals grad(L_acq) + 0.37 grad(L_con) to 1.2e-7. The teacher gets no gradient and its digest is unchanged |
| Role rounding | same | 2 envs → 1/1, 5 → 4/1, 16 → 13/3, 1000 → 800/200, 4096 → 3277/819, 8192 → 6554/1638 |
| Preservation in training | `preservation.jsonl` | Preserved at steps 0, 6 and 12. A first version failed at step 0 (`rng_cpu` changed: held-out model-error window sampling ran outside the forked RNG). It was fixed and rerun |
| Preservation report | `gpc-evaluate-stage15 ... --collect-steps 37` | `fingerprint_equal` and `episodes_equal` are both true. Every env had nonzero progress, and the sampler, both replay counts (131/131), clips, frames, histories and returns were unchanged. One more training step advanced every episode by 1 |
| Export | `exports/iter_0000006.json`, `iter_0000012.json` | Native/ONNX parity ≤ 1.1e-7 with 0 code mismatches at both checkpoints. The closed-loop exported action matched the training code to 4.5e-8 on 2 challenging and 2 mastered switcher references. The step-12 ledger ONNX sha256 matches the local export file |
| Published checkpoint | `gpc-check-miniverse training-trn_42f5f8eb52e34101b6700a3997a99e96@brv_c2d90e6f5ea6460e88a242cb39b87db8 --motions 4` | Passed after 3 infrastructure retries. All 4 switcher references (2 challenging, 2 mastered) were selected and each ran 150 steps. The untrained policy falls at 0.96–1.0 s, the same as the untrained Stage 1 baseline |
| Resume identity | resume `s15-smoke2` with another partition | `ValueError: resume identity mismatch`. No checkpoint was added |

Not verified here: GPU throughput and memory at 4096 envs (the two role
replays together hold Stage 1's 1000 × 4096 rows, plus a second frozen
tracker and the consolidation forward/backward), `torch.compile` of the
inherited imagined step under Stage 1.5, stratification wall time on the full
corpus, any learning effect of acquisition or consolidation, the
consolidation weight, and the published checkpoint's behavior with a trained
teacher.

## Full-corpus Stage 1.5 run (launched 2026-11-05)

| Item | Value |
| --- | --- |
| Host | Vast.ai instance 59197940, one RTX 5090, $0.749/h |
| Code | 03fde1a (clean) |
| Stage 1 initialization | Contact-fix run `runs/stage1-full-union-contact`, stopped at iteration 8000; `resume.pt` at 8000 frozen to `stage1_init.pt` (sha256 `4be46785…`). Its tracker is published checkpoint 8000 (`tck_ab935370…`, `brv_3d6690f7…`) |
| Stratification | `gpc-stratify-stage15 --motions /root/data/motions --stage1 runs/stage1-full-union-contact/resume.pt --out runs/stage15-strat-contact-8000 --envs 4096`, 980 s. 32,878 clips (66.1 h): train 29,965 mastered (60.58 h) / 1,198 challenging (2.03 h), val 1,650 / 65 (3.40 h / 0.10 h). Manifest sha256 `9b28030e…`. Challenging share is highest in g1-getups (77%), advanced stunts (49%) and bones-floor (11%, 1.70 h) |
| Command | `gpc-train-stage15 --motions /root/data/motions --stratification runs/stage15-strat-contact-8000/stratification.json --run-dir runs/stage15-contact-8000-con1 --iterations 50000 --set consolidation_weight=1.0` |
| Miniverse | Run [trn_1a1a6b9328ac4517a00b248454c4cf43](https://miniverse.bot/training/trn_1a1a6b9328ac4517a00b248454c4cf43), source bundle `gpc-mjlab-stage15-stage15-contact-8000-con1@brv_87874da635ba4429b2e6a7f4d0d96e44`; roles 3,277 acquisition / 819 consolidation envs |
| Consolidation weight | 1.0, provisional, not calibrated. Over iterations 80–150 the weighted consolidation gradient norm was 3.4–5.0 against an acquisition gradient norm of 2.1–7.7 (Stage 1's actor gradient norm was about 2.0), so neither term dominated. 50,000 iterations is an upper bound, not a validated budget |
| Baseline (iteration 0, matched seeds) | Completion: train challenging 0.094, val challenging 0.078, mastered 1.0 on both splits |

### Paused at iteration 7000 and evaluated on the full corpus (2026-11-06)

Training was stopped at Carlos's request after `resume.pt` and policy
checkpoint 7000 were saved (native sha256 `25160dd5…`; Miniverse
`tck_8acb0d140d344ee2818395eac318441f`, `brv_b9d90b007f884fb988d960d78e64d9d4`, ready).
Re-running the same training command resumes from iteration 7000.
Iterations 750–1000 were repeated once after the standing-poses crash fixed
in 0c432b8.

The evaluation re-rolled every clip of the stratification manifest with
checkpoint 7000 using the manifest's own protocol: the same clips, five rollouts
each, batch seeds, 4096 envs, reset perturbation, physical randomization and
sensor noise, and the same ≥4/5 mastered threshold. Each clip's outcome is
therefore matched against its Stage 1 stratification outcome.

`gpc-evaluate-stage15 --motions /root/data/motions --run-dir runs/stage15-contact-8000-con1 --full-corpus --checkpoint runs/stage15-contact-8000-con1/checkpoints/policy_0007000.pt --report runs/stage15-fulleval-7000/report.json`
(code c99df29, clean; 986 s on the RTX 5090; report sha256 `c14ecfc7…`, per-clip
results `dc7a2447…`).

| Split / group | Clips | Stage 1 completion | Iteration 7000 completion | Mastered (Stage 1 → 7000) |
| --- | ---: | ---: | ---: | ---: |
| train challenging | 1,198 | 0.081 | 0.960 | 0 → 1,148 |
| train mastered | 29,965 | 0.995 | 0.996 | 29,965 → 29,902 |
| val challenging | 65 | 0.065 | 0.926 | 0 → 60 |
| val mastered | 1,650 | 0.996 | 0.995 | 1,650 → 1,642 |
| train all | 31,163 | 0.960 | 0.995 | 96.2% → 99.6% |
| val all | 1,715 | 0.961 | 0.992 | 96.2% → 99.2% |

By dataset (train completion, Stage 1 → 7000): bones-floor 0.887 → 0.991,
g1-getups 0.234 → 0.975, bones-advanced 0.988 → 0.997, g1-crawl 0.952 → 0.981,
15 h basic 0.995 → 0.996. The 71 mastered clips that now fall below threshold
(63 train, 8 val) are mostly borderline: 60 of them went from 4–5 to 3 of 5
successes. Most are bones-floor (41). Fifty train clips (0.22 h) remain
challenging; 63% of the still-challenging train clips are bones-floor.

After the evaluation the Miniverse run was set to `stopped` once every spooled
metric sample had been acknowledged, and Vast instance 59197940 was
destroyed. Before that, these directories were copied from the host to the
control orb (`runs/vast-59197940/` in the thread's workspace, not in Git), and
all 3,520 files were verified against host-side sha256 sums:

- `runs/stage15-contact-8000-con1`, complete: `resume.pt` at iteration 7000
  (sha256 `feddaa29…`), policy checkpoints 1000–7000 (7000: `25160dd5…`),
  exports, ledgers, metrics and the Miniverse spool.
- `runs/stage15-strat-contact-8000` (including `stage1_init.pt`, which holds
  the Stage 1 contact run's iteration-8000 networks and optimizers) and
  `runs/stage15-fulleval-7000`.
- The three full-union Stage 1 run directories without their `resume.pt`
  files. Their policy checkpoints, exports and ledgers are kept; their replay
  and RNG state are not.
