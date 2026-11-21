# Stage 2 implementation record

This file records how `src/gpc_mjlab` implements the Stage 2 prior contract in
[gpc-mjlab-stage1-spec.md](gpc-mjlab-stage1-spec.md) ("Stage 2 prior:
accepted decisions"), the engineering choices made where the specification is
silent, and the validation evidence. Accepted values (Robo-GPC settings,
pinned original-GPC code defaults and explicit decisions) are not repeated
except where an implementation detail depends on them. Engineering choices
are ours, not Robo-GPC or GPC paper values.

Status: implemented and checked mechanically on a CPU orb against a random
smoke teacher. No accepted Stage 1.5 teacher exists yet, so learned-prior
quality, the width comparison and GPU throughput are unverified.

## Package map

| Module | Responsibility |
| --- | --- |
| `rl/prior.py` | Token packing, running observation statistics, `CodePrior` (observation MLP, causal post-LN transformer, head), nucleus sampling |
| `tasks/tracking/rl/stage2_cfg.py` | `Stage2Cfg`: accepted values and engineering choices |
| `tasks/tracking/rl/stage2.py` | Teacher loading, expert collection, supervised optimization, held-out and generation evaluation, native state |
| `tasks/tracking/rl/stage2_run.py` | Run directory, Miniverse run binding, loop, checkpoints and resume |
| `tasks/tracking/rl/stage2_export.py`, `miniverse_prior_policy.py` | Fused ONNX policy step, Miniverse bundle/controller, parity, latency and closed-loop checks |
| `scripts/{train_stage2,evaluate_stage2,check_miniverse_stage2}.py` | Thin CLIs |

Stage 2 reuses Stage 1 code read-only: `RealEnv` (MJLab simulation, sensor
noise, physical randomization, reset perturbation, failures, timeouts,
history with reset padding), `Tracker`/FSQ, the observation and encoder
feature functions, kinematics, the evaluation-clip selection, embodiment
writer and provenance/bundle-upload helpers. The only shared-file change is
that `CheckpointPublisher` accepts a `models` mapping (Stage 1 entries
publish exactly as before).

## Teacher contract

`--teacher` is a Stage 1 or Stage 1.5 `policy_state()` file, as agreed with
the Stage 1.5 implementation: `tracker` (a `Tracker(690, 870, 27)` state
dict with its fixed encoder/history normalizers), `iteration`, `cfg` with
`action_clip` (5.0, checked) and, for Stage 1.5, `stage = "1.5"` with its
initialization and stratification identities. The teacher is loaded in eval
mode with gradients disabled, and only the prior's parameters are given to
the optimizer. Its file sha256, stage, iteration and weight digest are
recorded in the run binding, provenance, every native checkpoint, export
record and bundle metadata. `eval/teacher_unchanged` compares the digest at
every evaluation.

`--teacher-status` (`smoke`, `stage1`, `stage1.5-candidate`,
`stage1.5-accepted`) is the launcher's assertion of what the teacher is. It is
checked against the file: a smoke file only runs as `smoke`, `stage1.5-*`
needs `stage = "1.5"`. The code never decides that a teacher is accepted.
A run directory refuses a different teacher on resume.

## Engineering choices

### Tokens, prior and sampling

- Packing: token `g` is `sum_i (code[4g + i] + 3) * 7**i` (GPC-code
  `FSQTokenization`: consecutive groups, little-endian mixed radix over level
  indices). Unpacking uses float `Floor` arithmetic so it exports to ONNX.
- Prior input: the newest frame of the teacher decoder's history at the same
  state and time as the label, that is, the noisy 87-scalar sensor frame with
  the executed previous action. The deployment graph uses the clean frame with
  no calibration bias, as the Stage 1 export does.
- Observation statistics: float64 mean/variance updated by EMA 0.999 from each
  training minibatch before it is normalized (GPC-code `NormObsBase` order),
  epsilon 1e-5, initial mean 0 and variance 1, clamp +/-5. Fixed during
  collection, evaluation, generation and export; saved and resumed with the
  prior.
- Observation encoder `Linear(90, d) -> GELU -> Linear(d, d)`. Tokens of the
  earlier groups are embedded by a biased linear layer on their one-hot
  vectors (implemented as a column lookup), as GPC-code's token encoder.
  Sequence `[context, token0, token1, token2]` plus learned positions
  (`randn` initialization, as GPC-code), PyTorch default initialization
  elsewhere, causal mask; position `k` predicts token `k`.
- Nucleus sampling: softmax of logits / temperature, keep a token when the
  mass ranked strictly before it is at most top-p (GPC-code rule, ties to the
  lower index), renormalize, then invert the kept CDF in vocabulary order
  with an explicit uniform. This has GPC's distribution but makes each draw a
  deterministic function of the uniform, so the Miniverse controller owns and
  reproduces the randomness. Probabilities are fp32 and the exported contract
  declares fp32.
- Export ranking: `TopK` over 2400 of the 2401 tokens instead of a full sort,
  which TensorRT cannot compile. This is exact for top-p 0.9: the
  lowest-ranked token has probability at most 1/2401, so the mass ahead of it
  always exceeds top-p. ONNX Runtime breaks `TopK` ties by lower index, like
  the training stable sort.

### Collection and optimization

- Real collection: `num_envs` MJLab environments with the Stage 1 task
  (sensor noise, physical randomization, reset perturbation, SuperMimic
  failures, 10 s timeout, clip completion). The teacher action is
  `decode(encode(window), history) + N(0, 1e-4)`, clipped to +/-5, and that
  executed action becomes the next frame's previous action. Episodes continue
  across iterations; each iteration's 64-step buffer is discarded after its
  pass.
- Reset sampling: uniform over one-second bins (the uniform component of the
  Stage 1 sampler). The frozen expert does not adapt, so no return-based
  curriculum is used. Corpus coverage remains an open spec decision.
- One pass of `randperm` minibatches of `batch_size`; the final partial
  minibatch is kept (none at the defaults: 65,536 / 1,024 = 64). Loss is
  label-smoothed cross-entropy averaged over examples and the four positions.
  Unsmoothed CE, perplexity and per-position accuracy are logged too.
- Single-GPU. Distributed gradient averaging is specified but not
  implemented; the minibatch size is per rank.

### Evaluation and preservation

- A separate MJLab evaluation environment (Stage 1's eval clip selection:
  half held-out validation and half training clips longer than 1 s, frame 0,
  no reset perturbation, training physics randomization and sensor noise)
  runs two passes under a forked RNG:
  1. Teacher-driven without action noise: held-out `(frame, token)` pairs and
     the prior's eval-mode cross-entropy, perplexity and accuracy per split
     and position, plus the teacher's own success baseline.
  2. Prior-driven generation through the frozen decoder: survival and fall
     rate (pelvis below 0.4 m), SuperMimic reference failures, reward and
     tracking errors against the clip while it lasts (diagnostic only: the
     prior sees no reference), code/step agreement with the teacher's codes
     at the visited states, generated-code statistics and per-step latency
     at evaluation batch size.
- Before and after each evaluation the training environment (physics,
  randomized model fields, calibration, motion clip/frame/start, MJLab
  episode buffer, history, previous action, episode counters), sampler, RNG,
  prior, optimizer and teacher are digested; `eval/training_state_preserved`
  and `preservation.jsonl` record the comparison.

### Checkpoints, resume and Miniverse

- Every `latest_interval` (1000 since 2026-11-20; GPC-code's 10 before) iterations: `resume.pt` (prior with
  observation statistics, AdamW state, sampler, RNG, counters, teacher
  identity) and `checkpoints/latest.pt` (inference state). The latest policy
  is exported, parity/closed-loop checked and published to Miniverse at that
  same step, even when no numbered checkpoint is due. Each export and ledger
  entry keeps its step-specific model and native SHA256; the native latest
  file itself is overwritten at the next latest save. Live simulator episodes
  are not native state; on resume they restart with fresh episode ids, as in
  Stage 1.
- Every `checkpoint_interval` (1000) iterations and at the final iteration:
  retain a numbered `checkpoints/policy_*.pt` (prior, frozen tracker, teacher
  identity, config). Latest-only and numbered policy saves share one export
  and publication path, so coincident boundaries publish once per step. Each
  has an exported bundle, native/ONNX parity on 32 inputs, batch-1 ONNX Runtime
  latency, and a native-MuJoCo closed loop that runs the bundle's own
  `policy.py` and ONNX model for every start pose and two seeds while
  recomputing tokens and actions with the training code. The Miniverse
  checkpoint (model id `prior`) is published from the background ledger, with
  idempotency key `<job>:prior:<step>`. If Miniverse marks a checkpoint
  failed, the publisher retries it once under `<job>:prior:<step>:retry1`
  and then records it as `rejected` and moves on, so later checkpoints
  still publish. Network and API errors keep retrying in place.
- An export takes about 12 minutes and outlasts the 200-iteration save
  interval, so stopping a run always loses the export of the step held in
  `resume.pt`. On resume, that step is re-exported from the restored weights
  when the ledger has no entry for it.
- `evaluate_interval` (200) iterations; also at iteration 0 (untrained prior)
  and at the final iteration.
- The run stops at `--iterations` or at the 10^13-transition launcher ceiling,
  whichever comes first. Only `--iterations` acts as a budget.
- Miniverse bundle: one fused model, because each Miniverse model must have
  exactly one actuator-target output. A `Start pose` switcher over the
  held-out example clips' first frames and a `Sampler seed` switcher both
  restart the episode. The controller seeds `numpy.random.default_rng([seed,
  start])` per episode, draws four uniforms per step, keeps the nine past
  observations and previous action, and reports tokens, pelvis height and
  action RMS as step metrics.

## Validation evidence (mechanics only)

This evidence predates the 90-scalar sensor frame with base linear velocity (spec, Observations). It used the earlier 87-scalar frame, and its smoke teachers and checkpoints do not load in the current code.

Hardware: CPU-only Amp orb (2 cores, 3.9 GB RAM, no GPU). Dependencies are
the locked `uv.lock` (`uv sync --extra cpu`). Corpus: a 400-clip smoke subset
of the pinned corpus (`dollhouserobotics/bones-seed-50hrs-dollhouse-g1@7dae6da`,
`chunk_03.pt` sha256 `fd9605d6…ee87`, every 11th record, 384 train/16 val
clips) converted with the `gpc-prepare-motions` functions. Teacher: a
**random, untrained** `Tracker` with normalizers fitted on its own 32-step
rollout and saved in the Stage 1 `policy_state()` layout with
`stage = "smoke-random"` (sha256 `951070c5…5112`). It falls in about 1 s, so
none of these numbers measure prior quality. They show only that each path runs
and does what it should.

| Check | Command or probe | Result |
| --- | --- | --- |
| Token packing | Scratch probe: asymmetric codes `[-3,-2,-1,0 / 1,2,3,-3 / 0,0,0,3 / 3,3,3,3]`, 200k random code vectors, all 2401 tokens | Tokens `[1134, 333, 2229, 2400]` equal hand-computed values; exact round trip; reversed order gives a different token |
| Causal teacher forcing | Perturb token k, compare logits | Positions <= k change by exactly 0, later positions change; token 3 never read; observation changes all positions; generated-prefix logits equal teacher-forced logits exactly |
| Nucleus sampling | 400k draws at temperature 1 against GPC-code's sort/cumsum rule; boundary cases; temperature 2 | 0 draws outside the nucleus (174 kept tokens), TV distance 0.0066; dominant token kept alone; 1009 kept at temperature 2 |
| Export ranking | 800 random/peaked/flat/tied rows | TopK and sort masks equal except exact-tie rows under eager `torch.topk`; ONNX Runtime orders ties by lower index (checked), equal to training |
| Dropout and normalization | Train/eval logits; EMA update by hand | Dropout only in training; mean `0.001 * 11`, var `0.999 + 0.001 * 1`, clamp +/-5 |
| Optimization | `gpc-train-stage2 … --width 512 --iterations 10` then `--iterations 20` (16 envs, minibatch 64) | Label-smoothed loss 5.82 -> 3.93 at iteration 10 (ln 2401 = 7.78), 16 AdamW updates per iteration, parameter-update norm > 0 every iteration; seeded losses reproduce the scratch run exactly |
| Width 1024/4096 | Scratch 3 iterations at `d_model=1024`, 8 envs | 3 layers, 8 heads, ff 4096, 43.9 M parameters; loss 5.64 -> 5.14; widths other than 512/1024 and an unset width are refused |
| Frozen teacher | Probe after optimization; `eval/teacher_unchanged` | Optimizer holds exactly the prior's parameters; teacher `requires_grad` false, all teacher grads `None`, digest unchanged at every evaluation |
| Teacher contract | Probe with a Stage 1.5-layout file (real `Stage15Cfg`, `stage = "1.5"`, init/stratification keys) | Loads; extra metadata retained; `--teacher-status` combinations accepted only when consistent; the random smoke file is refused as `stage1` and `stage1.5-accepted` |
| Resume | Copy `resume.pt` at 10, resume to 20, reload probe | Same Miniverse run `trn_f6d7c497…f421`; loaded prior and observation statistics bitwise equal to saved; statistics updates and AdamW steps 160 -> 320, transitions 10240 -> 20480; metrics at every step 0..20; a different teacher is refused |
| Preservation | `preservation.jsonl`; `gpc-evaluate-stage2 … --export` | Fingerprints equal at iterations 0, 5, 10, 15, 20; standalone report: all 8 shown envs with nonzero progress (lengths 8..64, frames 48..292), identical episode state after evaluation |
| Export parity | Every checkpoint, 32 samples | 0 token and 0 FSQ-code mismatches; targets <= 6e-8, history 0 (512 and 1024) |
| Closed loop | Bundle `policy.py` + ONNX in native MuJoCo (with the training ground plane) vs training code | 4 starts x 2 seeds, 380 steps: 0 token mismatches, action difference <= 1.4e-9; smoke-teacher falls at 0.86..1.08 s, consistent with the Miniverse test |
| Combined, after rebasing on Stage 1.5 (`1f5481d`) and `1cb90ed` | Fresh `gpc-train-stage2 … --iterations 4`, run `trn_ac4da22c…84c9` | Seeded losses identical to the pre-rebase run; preservation 1 at 0, 2, 4; checkpoint 4 published ready |
| Miniverse | Strict `bundle validate`; publication ledger; `gpc-check-miniverse-stage2` | No errors or warnings (512 and 1024); checkpoints 10 and 20 ready (`brv_ffc5f7e8…`, `brv_b53c5759…`), published model sha256 equal to the local export; test passed on the exact step-20 revision (session bundle digest equal to the checkpoint's): 8 start/seed rollouts of 2 s, seeds change the sampled actuation, smoke teacher falls at 0.9..1.1 s |
| Telemetry | `metrics.jsonl` flush counters | 0 flush failures; one flush per 22.7 s on average (20 s flusher, also during evaluation and export) |
| Latency | Batch-1 ONNX Runtime, orb CPU | 10.5..11.6 ms per step at 512, 32 ms at 1024 (not the deployment hardware) |

The scratch probes were run from `/tmp` and are not committed. Before the
`1cb90ed` ground-plane fix was adopted here, the native closed loop free-fell
in 0.28 s; the earlier smoke run's closed-loop records predate the fix.

### Latest-checkpoint publication regression

Integration inspection found that `82dfdd8` saved latest inference checkpoints
every 10 iterations but published only numbered/final checkpoints. This
violated the requirement to publish every saved policy checkpoint. The loop
now exports and publishes on the union of latest and numbered boundaries,
once per step, while retaining numbered native files only at the selected
numbered/final boundaries.

This was reproduced and rerun through the real CPU MJLab CLI and Miniverse
service, using eight non-mirrored shard-3 motions from the pinned corpus, four
per split. The source shard passed its published SHA256 check. The teacher
was explicitly labeled `smoke-random`, initialized with seed 246 and default
normalizers, not a trained tracker. Both runs used identical data, teacher,
seeds and configuration; only the code and run directory differed.

- Before, run `trn_e723d35a7851472e87383248718990e1`: two iterations with
  latest interval 1 and numbered interval 3 produced only a ready step-2
  checkpoint. The intermediate step-1 latest policy was missing from Miniverse.
- After, run `trn_eb835a69e36d4b058026203b3f37c1ac`: the same two iterations
  produced ready checkpoints at steps 1 and 2. There was no numbered native
  file at 1, and the final step-2 numbered state matched the latest state.
- Resume to 3 reused that Miniverse run and added exactly one ready step-3
  checkpoint at the coincident latest/numbered/final boundary. An additional
  resume at the already-completed stop added no checkpoint. Earlier export
  files retained their hashes; all three server model hashes matched local
  exports and ledger hashes. The native numbered files were only steps 2 and 3.
- All evaluation preservation fingerprints matched. Each export had zero
  token/code mismatches; maximum target error was 2.98e-8 across the three
  checkpoints. The CPU native closed loops also ran for each export. Both
  smoke runs were marked completed after inspection.

Executed corrected-run command, repeated with stop values 2, 3 and 3:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 GPC_DEVICE=cpu .venv/bin/gpc-train-stage2 \
  --motions /tmp/gpc-stage2-publication/motions \
  --teacher /tmp/gpc-stage2-publication/teacher.pt --teacher-status smoke \
  --width 512 --run-dir /tmp/gpc-stage2-publication/after --iterations 2 \
  --set num_envs=2 batch_size=4 rollout_steps=2 eval_envs=2 eval_steps=8 \
    eval_interval=20 latest_interval=1 checkpoint_interval=3 demo_seeds=2
```

The before run used the same command at `82dfdd8`, with run directory `before`
and stop 2. The short collection/evaluation settings exercise publication
mechanics, not learned-prior quality. The correction means each latest save
now pays export/parity/closed-loop cost as required; GPU throughput and this
additional checkpoint overhead remain to be measured before full training.

## Throughput optimizations (fc3cde5)

Measured on 4 x RTX 5090 (Vast 59332015, EPYC 7B13) on the full five-dataset
union with a Stage 1 contact-run checkpoint 8000 teacher, width 512, 1024
environments and 64 steps per iteration per GPU:

| Setup | Seconds per iteration per GPU |
| --- | --- |
| Baseline 03fde1a, one GPU, serial collection | about 10.7 |
| 4 ranks, CUDA-graphed env terms, async collector | 2.52 |
| Same, with one CUDA MPS daemon for all GPUs (not used, see below) | 1.94 |
| Same plus MPS, with `env_groups=4` | 0.77 (about 0.95 wall average) |
| `env_groups=4` without MPS (full run) | about 1.33 |

- `RealEnv(cuda_graphs=True)` replays the encoder-feature and reward
  calculations and the reset-time `set_const` from CUDA graphs. Features and
  rewards are bitwise equal to eager on the same states; `set_const` differs
  at about 1e-5 relative, the same as eager-to-eager run noise.
  `compile_rewards` fuses the diagnostic reward terms (teacher tokens 100%
  identical over 20,480 states).
- Collection runs in one FP32 process per rank, one rollout ahead of
  optimization; buffers are shared by CUDA IPC and each is consumed once, in
  fill order. Evaluation and export run in background processes.
- The prior trains with TF32, a compiled loss and fused AdamW under DDP;
  observation statistics are all-reduced so every rank keeps the same ones.
  Against FP32 eager on identical data and minibatch order, the final weights
  differ by 0.38 (512) and 0.60 (1024) of one update's size; changing only the
  minibatch order gives 0.50 and 0.73. Since 2026-11-19 the feed-forward,
  head and observation-encoder Linears also train in BF16 (`bf16_linears`;
  see "Speed experiments"). Since 2026-11-19 attention is computed directly
  in exact FP32 instead of the fused kernel (`attention_math`; see
  "Attention options").
- One export with parity and the native closed loop takes about four minutes
  on two CPU threads, hence the 16-worker export pool.

## Full run (launched 2026-11-06)

| Item | Value |
| --- | --- |
| Host | Vast 59332015, 4 x RTX 5090, no MPS (see below) |
| Code | `fc3cde5` (rebased on `0c432b8`) |
| Teacher | Stage 1.5 run `stage15-contact-8000-con1` checkpoint 3000, sha256 `7f657d97f2d4…6039`, status `stage1.5-candidate` |
| Corpus | Five-dataset union, qpos `2b709396…`, qvel `637c6175…`, clips `370ce18e…` |
| Miniverse | Run `trn_4254059220ff41f788d63fae72a11bc0` |
| Budget | Unbounded (`--iterations 1000000000`; the transition ceiling stops it) |

```bash
torchrun --standalone --nproc-per-node 4 \
  -m gpc_mjlab.scripts.train_stage2 --motions /root/data/motions \
  --teacher /root/stage15_policy_0003000.pt --teacher-status stage1.5-candidate \
  --width 512 --run-dir runs/stage2-w512-s15c3000 --iterations 1000000000 \
  --set async_collect=true env_groups=4 export_workers=16 latest_interval=200
```

The first launch ran under CUDA MPS. At iteration 290 (00:34:52 UTC) MPS
reported a fatal GPU error on GPU 2, a CUDA illegal memory access in rank 2's
trainer/collector pair, and tore down the job. The step-200 export was still
in progress, so checkpoint 200 was never published. Standalone collectors without MPS
on the same teacher and corpus ran clean well past the crash point: 140
rollouts of 4096 envs (graphed and compiled), 110 graphed-only and 190 of
1024 envs. The run was resumed from `resume.pt` at iteration 200 without MPS,
with the same Miniverse run. The MPS fault has not been root-caused.

### MPS fault investigation (2026-11-06)

On a second host (Vast 59352271, 4 x RTX 5090, Xeon 8481C, driver
595.99.02, CUDA 13.0, torch 2.14.1+cu130, Warp 1.19.0) we ran scratch probes
under one MPS daemon for all GPUs. Each probe ran one rank's loop with
width 512 and no Miniverse, evaluation or export. The probes were not
committed.

| Probe (processes per GPU) | Graphed env terms | Compiled rewards | Faults / probes |
| --- | --- | --- | --- |
| Trainer + async collector, `env_groups=4` | yes | yes | 0 / 1 (19 min) |
| Same | yes | no | 2 / 3 (both on GPU 2, after 1.5 and 3 min; GPU 1 stopped clean at 4.5 min) |
| Same | no | no | 0 / 1 (19 min) |
| Same | no | yes | 1 / 1 (GPU 3, after 19 min) |
| Two independent synchronous trainers, no CUDA IPC | yes | yes | 1 / 4 GPUs within 2 min |
| Same, Warp mempool off (MJLab also disables its step graph) | yes | yes | 1 / 4 GPUs within 6 min |

Every fault was a sticky `cudaErrorIllegalAddress` that surfaced in torch's
`merge_sort` or Warp's `release_now`, and MPS tore down every client on that
GPU. Without MPS there have been no faults on either host: the
width-512 run has run more than 4,000 iterations on 4 GPUs, plus the
standalone collectors above. compute-sanitizer memcheck on one non-MPS
collector reported no invalid accesses. It could not track many torch launches
("Internal Sanitizer Error") and ran out of memory, so it does not clear the
code. So the fault needs MPS and two or more of our processes on one GPU. It
does not depend on our CUDA graphs, compiled rewards, CUDA IPC buffers,
Warp's mempool or the GPU index. The remaining explanations are an MPS or
driver defect on this platform, or a latent out-of-bounds access that faults
only under MPS. Do not use MPS for Stage 2 until one of them is confirmed.

### Width-512 run cancelled

The owner cancelled the width-512 run at iteration 9022 (04:56 UTC) after
selecting width 1024. All 43 ledger checkpoints, 400 to 8800, are ready in
Miniverse, and the run is marked `stopped`. Its host, Vast 59332015, was destroyed along with its native
`resume.pt`, so this run cannot be resumed. At iteration 8000, held-out
cross-entropy was 2.35 and survival 0.84.

## Full run, width 1024 (launched 2026-11-06)

| Item | Value |
| --- | --- |
| Host | Vast 59352271, 4 x RTX 5090, no MPS |
| Code | `4eeb288` (same training code as `fc3cde5`) |
| Teacher and corpus | Same as width 512; prepared arrays copied from the width-512 host (identical hashes) |
| Miniverse | Run `trn_cfa5a28b0ba74e4f9b974e2042c36235` |
| Budget | Unbounded |

Same command as width 512 with `--width 1024 --run-dir
runs/stage2-w1024-s15c3000`. Both runs are optimizer-bound (collector wait
0). The optimizer step takes a median 2.40 s at width 1024 versus 1.35 s at
width 512.

At 19:52 UTC Miniverse failed checkpoint 22400 with "preprocessing runtime
failed", although its upload matched the local ONNX hash and its parity and
closed-loop checks passed. The publisher at the time retried the same
idempotency key, received the same failed checkpoint, and held back every
later checkpoint. The newest ready checkpoint stayed at 22200 while 22600 to
24200 waited. The run was stopped at 21:39 UTC, with `resume.pt` at 24400 and
only that step's export in flight. It resumed at `e8a7c00`, which adds the
fresh-key retry, the move-on and the resume re-export described above.

## Unconditional quality evaluation (2026-11-06)

The owner stopped the width-1024 run at iteration 25488, because training
loss had plateaued at about 1.87 (cross-entropy 1.75) since about 20000.
Checkpoint 25400's export was in flight and was lost; 25200 is the newest
published checkpoint. `gpc-evaluate-stage2-quality` (`556bf9c`) then sampled
numbered checkpoints 1000 to 25000 unconditionally, following Robo-GPC
Table 1 / Appendix A.5 and GPC Table 9 / Appendix C.3.

- Starts: frame 0 of 32 clips spread over the sorted corpus, with nominal
  physics and no reset perturbation. Each start gets 8 samples at top-p 0.9,
  T 1.0, for 20 s, under three conditions: no push, and root-velocity impulses
  of 2.4 and 9.8 m/s at 4 s. Push directions are seeded per (start, sample),
  and seeds 0 and 1 give the same directions for every checkpoint.
- Fallen: pelvis below 0.45 m or uprightness below 0.6. Stuck: 50 fallen frames
  in a row with less than 0.20 m of horizontal pelvis movement. Robo-GPC's fall
  rate is the stuck rate over 10 s; we also report 20 s.
- APD pose: RMS distance between samples of the pelvis-relative, heading-frame
  body positions, averaged over 10 s. APD root: distance between pelvis xy paths
  over the common non-stuck prefix, skipping pairs with less than 50 common
  frames. Normalized jerk: Hogan-Sternad over 0.4 s windows, skipping windows
  with less than 1 cm of travel.
- 4 of the 32 starts are crawl poses (floor starts). They are reported
  separately, because they start out "fallen".

Upright starts (28 x 8 rollouts), mean of two seeds. The seed spread is at most
0.04 for every value shown.

| Iteration | No push: stuck 20 s | 2.4 m/s: stuck 20 s | 2.4 m/s: ever fallen | 9.8 m/s: stuck 20 s | 9.8 m/s: recovered | APD pose (m) | APD root (m) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1000 | 9.8% | 13.8% | 19.2% | 60.3% | 39.7% | 0.061 | 0.26 |
| 3000 | 11.2% | 14.5% | 20.1% | 59.8% | 40.2% | 0.052 | 0.25 |
| 8000 | 10.7% | 15.2% | 21.2% | 51.6% | 48.4% | 0.045 | 0.21 |
| 14000 | 6.9% | 12.5% | 18.1% | 58.9% | 41.1% | 0.038 | 0.21 |
| 20000 | 11.6% | 13.8% | 21.9% | 56.0% | 44.0% | 0.052 | 0.20 |
| 23000 | 8.7% | 14.5% | 20.1% | 55.1% | 44.9% | 0.051 | 0.22 |
| 25000 | 7.8% | 13.2% | 18.8% | 61.6% | 38.4% | 0.053 | 0.25 |

APD pose and root are for the no-push condition. Full results for all 10
checkpoints (including 5000, 11000 and 17000) are in the JSON reports.

- No checkpoint after 3000 is clearly better. The rates move by a few points
  with no trend, and median normalized jerk stays at 52 throughout (foot jerk
  at 117-129). More training did not improve unconditional quality.
- Most no-push "falls" come from low starts that stay low. The kneeling start
  is stuck in 100% of samples, two crouch starts in about 40%, a limping-jog
  start in 39% and a turning crouch in 23%. Every other upright start is at most 6%.
  Robo-GPC reports 2.0%; its starts are not published.
- None of the 4 crawl starts ever stands up: their stuck rate is 100% at every
  checkpoint and in every condition. Some of this is crawling in place, which the
  stuck rule cannot tell apart from lying still. Robo-GPC's Figure 7 shows
  recovery from fallen states.
- Diversity is low. With no push, root APD is 0.2-0.3 m, against Robo-GPC's
  1.47 m: the prior mostly stays near its start. Pose APD, 0.04-0.06 m, uses a
  different definition from Robo-GPC's 0.103 and is not directly comparable.
- Push response: at 2.4 m/s, about 81% of upright rollouts never fall. GPC
  reports 68% survival for its character model, so the protocols differ. At
  9.8 m/s every rollout falls and 38-48% get back up. GPC reports more than 50%
  survival, by a definition it doesn't spell out.

Reports: `.amp/in/artifacts/stage2-quality/gpu*.json` in the orb workspace and
`/root/quality/` on Vast 59352271. They are evaluation evidence only. No
acceptance gate has been set.

## Full run without bones-advanced (launched 2026-11-07)

Owner decision: train on the motion-quality-filtered corpus (commit `4e5e00c`
dataset pins) without bones-advanced, which needs fixing first; the corpus
is 31.47 h, all training data (no split). Teacher
`stage15_policy_0003000.pt` (`stage1.5-candidate`), width 1024, unbounded
iterations, on Vast 59505105 (4x RTX 5090) at `c9012a8`, Miniverse run
`trn_0e4f34acecad44f89aa269692456828b`:

```bash
torchrun --standalone --nproc-per-node 4 -m gpc_mjlab.scripts.train_stage2 \
  --motions /root/data/motions --teacher /root/stage15_policy_0003000.pt \
  --teacher-status stage1.5-candidate --width 1024 \
  --run-dir runs/stage2-w1024-noadv --iterations 1000000000 \
  --set async_collect=true env_groups=4 export_workers=16 latest_interval=200
```

The 40-iteration smoke run (`runs/stage2-smoke-noadv`, all intervals 20)
before it showed: all four ranks training (prior loss 4.6 to 3.26),
`eval/training_state_preserved=1` and `eval/teacher_unchanged=1` at 0, 20
and 40, checkpoints 20 and 40 published `ready`, 12 switcher starts drawn
from train clips, and one in-training quality evaluation taking 130 s
(192 s for the first, including setup), well within a 1000-iteration interval.

Metric flushes fail intermittently with HTTP 400 `private RRD query failed`
on RRD layer finalize. Repeated single-metric probe runs failed about one in
three times regardless of metric name, and the smoke run's 85 KB layer never
committed in 15 attempts. This is a Miniverse server fault: metrics remain in
`metrics.jsonl` and the SDK spool and are retried, and checkpoint
publication is unaffected.

### Plateau rule

Training stops once both hold (owner asked to stop at plateau; thresholds
are ours, calibrated on the earlier width-1024 run, whose 200-iteration loss
drop over 5000 iterations was 0.90 % at 20000 and 0.53 % at 25400):

- Quality: from iteration 10000, the 3-evaluation moving average of each
  primary metric over the last 5 quality evaluations is not better than its
  best earlier value by more than the tolerance: free and 2.4 m/s upright
  fall/stuck rate (0.02), 9.8 m/s upright recovered rate (0.03), free upright
  10 s root APD (0.02 m) and free normalized jerk median (2.0).
- Loss: the 200-iteration mean of `prior/loss` dropped by less than 1 %
  relative to 5000 iterations earlier.

On plateau the run is interrupted, its Miniverse run marked stopped, the
checkpoints and run records copied off the host and the host destroyed.

### Result (stopped 2026-11-07)

The rule held at iteration 23132, the first check after both conditions were
met: the 200-iteration `prior/loss` was 1.638, 0.81 % below 5000 iterations
earlier, and quality had been flat since about 4000. The 5000-iteration loss
drop was 10.5 % at 7200, 3.1 % at 11900, 1.7 % at 16400 and about 1.05 % at
18600 to 21000. Steady state was about 2.9 s per iteration (18 h 03 m wall
clock).

| Quality at 23000 | Value |
| --- | --- |
| Free upright fall/stuck rate | 0.156 |
| 2.4 m/s push upright fall/stuck rate | 0.201 |
| 9.8 m/s push upright recovered rate | 0.370 |
| Free upright 10 s root APD | 0.855 m |
| Free normalized jerk median | 53.6 |

SIGINT stopped training at 23134. The last saved state is step 23000 (`latest.pt`,
`resume.pt`, `policy_0023000.pt`). All 115 checkpoints were published `ready`
(the last, 23000, is `tck_a36fdbc7…`, revision `brv_54ef12d9…`), training
state was preserved in all 116 evaluations, metrics flushed with no failures,
and the Miniverse run is `stopped`. Native checkpoints every 1000
iterations, `resume.pt`, the ledger, metrics, export records and the filtered
log are in the orb under `runs/stage2-w1024-noadv-records/` (sha256 verified,
146 files); Vast 59505105 was destroyed.

Checkpoint 23000 is committed with Git LFS (owner request 2026-11-13) as
`models/stage2/stage2_w1024_noadv_policy_0023000.pt` (sha256
`6619dfc65c73ca7ca007779cb2973e028bbb31e485b74b6f49747dd5618ea811`, next to
it in `.sha256`), a copy of `policy_0023000.pt`. It holds the prior, the
frozen tracker and teacher, the observation normalizer and the run config. It
is the prior under the joystick, crouch, Safe-Fall and get-down CoLAs. Its
`cfg` has `quality_interval` and `quality_seeds`, which `Stage2Cfg` has had
since `c9012a8`. Run `git lfs pull` after cloning to fetch it.

Miniverse served these checkpoints through a TensorRT 10.9 plan that
miscompiled the observation's quaternion rotation (gravity and base velocity
came out unrotated), so the robot fell immediately there. Miniverse fixed it
on 2026-11-07 (TensorRT 10.16, TF32 off for fp32 contracts, an ONNX Runtime
parity guard on every new plan) and rebuilt this run's plans; checkpoints
14000, 16200 and 18000 then stood for 12 s from start 0. Earlier Miniverse
viewings of Stage 2 checkpoints are not representative.

## Full run on the CQ Stage 1 teacher (2026-11-20 to 2026-11-21)

Started on the same host immediately after the Stage 1 run of 2026-11-19
stopped at its plateau (owner request). This is a Stage 1 teacher, not an
accepted Stage 1.5 one.

| Item | Value |
| --- | --- |
| Host | Vast 61516759: one RTX 5090, EPYC 9655 48 vCPU, 110 GB RAM, $0.761/h |
| Code | `e5daaa4` (before `63dc17d` and `6489b43`), so the stored config has `attention_math=false` and `latest_interval=200` |
| Teacher | `runs/stage1-full-4ds-20261119/checkpoints/policy_0104334.pt`, sha256 `48c8e12d…`, `--teacher-status stage1` |
| Command | `gpc-train-stage2 --motions /root/data/motions --teacher TEACHER --teacher-status stage1 --run-dir runs/stage2-full-4ds-20261120 --iterations 1000000000 --set async_collect=true env_groups=4 latest_interval=200` |
| Corpus | The Stage 1 run's four-dataset union (24,467 clips, 55.8 h) |

Throughput was about 1.56 s per wall iteration (stream collection). Vast
stopped the instance once, at about 18:32 UTC on 2026-11-20 with ample credit
and no cause visible in the container; the run resumed from `resume.pt` at
12,600. `eval/training_state_preserved` and `eval/teacher_unchanged` were 1 at
all 129 evaluations.

The plateau rule above ("Plateau rule") was applied unchanged, except that
the untrained iteration-0 quality evaluation is excluded from the "best
earlier" values: that prior jitters in place and never falls. Quality was
flat from the first eligible check; the loss condition held at iteration
25,874 (200-iteration `prior/loss` 1.994, 0.85% below 5000 iterations
earlier). SIGINT after numbered checkpoint 26000 stopped the run at 26,014.

| Upright quality | 1000 | 25000 |
| --- | --- | --- |
| Free fall/stuck rate (20 s) | 0.095 | 0.047 |
| 2.4 m/s push fall/stuck rate | 0.119 | 0.050 |
| 9.8 m/s push recovered rate | 0.677 | 0.672 |
| Free 10 s root APD | 0.745 m | 0.350 m |
| Free normalized jerk median | 47.5 | 44.8 |

Held-out training-clip token cross-entropy went from 7.98 at 0 to 2.24 at
25,800; generation survival there was 0.859 and code agreement with the
teacher 0.261. These quality numbers beat the earlier width-1024 runs at
similar iterations, but the teacher, corpus, start clips and data per
iteration (one GPU here, four before) all differ.

| Artifact | Identity |
| --- | --- |
| Final policy | `policy_0026000.pt`, sha256 `7cd923c01063fd508f3fb435491a1bee765a2577ed0871ce6343491515bbc4bb` |
| Final `resume.pt` | sha256 `703af4d969546f55267addfe5c93a47d73ab3d3c1a57110f007839d8c84ad3e1` |
| Run directory | Private dataset `dollhouserobotics/gpc-mjlab-stage1-20261117-backups`, `runs/stage2-full-4ds-20261120/run/` |
| Orb copy | `.amp/in/orb-backup/stage1-full/final2/`: final policy (sha256 checked), config, metrics |

The host was destroyed after the upload was verified. No Miniverse checkpoint
was opened in the served view or recorded for this run.

## Speed experiments (2026-11-18 to 2026-11-19)

The owner asked where Stage 2 time goes and whether more GPUs, other
interconnects, other precisions or tinygrad speed it up. Every run below
uses the accepted recipe at width 1024 with `async_collect=true`,
`env_groups=4`, `latest_interval=200` and seed 1, and these inputs:

- Teacher: the Stage 1.5 checkpoint 3000 tracker extracted from
  `models/stage2/stage2_w1024_noadv_policy_0023000.pt`, sha256
  `34fe52e0…7d06`, tracker digest `1c19ed013153ff92`, equal to the digest
  the original teacher recorded.
- Corpus: the four datasets without bones-advanced, qpos `a76fc357…`, qvel
  `90d34047…`, clips `ac56b2b4…`.
- Code: `c9012a8`, the code of the committed checkpoint's run. That teacher
  has the 90-scalar sensor frame, which `00856e9` removed (spec,
  Observations), so these runs cannot use later code. Apart from the prior's
  three fewer inputs, the model and the optimization are the same on `main`.

The Miniverse training API returned 404 at the time, so a host-only scratch
patch disabled run creation, metric upload, export and publication. Training,
evaluation, quality evaluation, `metrics.jsonl`, `preservation.jsonl` and
native checkpoints were unchanged. The benchmark patches were scratch code and
are not committed. The records are kept outside Git.

### One GPU against four

The single-GPU run used `c9012a8` on one RTX 5090 for 4000 iterations
(2.25 h). The four-GPU numbers are from `stage2-w1024-noadv` (Vast 59505105,
4 x RTX 5090 without P2P, same code, the original teacher), the run that
produced the committed checkpoint.

| | 1 x 5090 | 4 x 5090 DDP |
| --- | --- | --- |
| Median s/iteration (optimization) | 1.77 (1.77) | 2.94 (2.94) |
| Average wall s/iteration, with evaluations | 2.03 | 3.12 |
| Transitions/s | 32,300 | 84,100 |

Both are optimizer-bound. Collector wait is under 1 ms. On four GPUs every
step waits for a 176 MB gradient all-reduce, so the step time grows by
two thirds.

| 100-iteration training loss | 1 GPU | 4 GPUs, same wall clock | 4 GPUs, same transitions |
| --- | --- | --- | --- |
| 0.56 h, 66 M transitions | 2.294 | 2.205 (it 683) | 2.491 (it 250) |
| 1.13 h, 131 M | 2.152 | 2.033 (it 1382) | 2.266 (it 500) |
| 1.69 h, 197 M | 2.065 | 1.947 (it 2066) | 2.171 (it 750) |
| 2.25 h, 262 M | 2.007 | 1.886 (it 2762) | 2.095 (it 1000) |

Four GPUs reach a given loss about 40 % sooner at four times the hourly
price, so each unit of loss costs about twice as much. The four-GPU run
stayed ahead of one GPU at equal wall clock but behind it at equal
transitions. Unconditional quality, which the spec uses to judge a prior,
was equivalent. One GPU at 4000 falls within the range of the four-GPU run,
whose quality was flat from about 4000 to 23000 (Result above):

| Quality | 1 GPU, it 4000 | 4 GPUs, it 4000 | 4 GPUs, it 23000 |
| --- | --- | --- | --- |
| Free upright fall/stuck rate | 0.159 | 0.122 | 0.143 |
| 2.4 m/s push fall/stuck rate | 0.208 | 0.180 | 0.174 |
| 9.8 m/s push recovered rate | 0.391 | 0.445 | 0.370 |
| Free upright 10 s root APD | 0.633 m | 0.625 m | 0.855 m |
| Free normalized jerk median | 54.9 | 54.4 | 53.6 |

Recommendation, not an accepted decision: train each prior on its own
1 x 5090 and stop at about 4000 single-GPU iterations, then judge it by
quality. Finite budgets remain open in the spec.

### Interconnect

- A Minnesota 4 x 5090 offered as P2P-capable had no P2P (`nvidia-smi topo
  -p2p r`: not supported). A 176 MB all-reduce took 55 ms (4.8 GB/s bus
  bandwidth), with or without `NCCL_P2P_DISABLE=1`.
- 4 x A100 SXM4 40 GB with NVLink (NV12, Vast 61318182):

  | Setup | Median s/iteration |
  | --- | --- |
  | 1 x A100 | 2.98 |
  | 4-GPU DDP over NVLink | 4.02 |
  | 4-GPU DDP, `NCCL_P2P_DISABLE=1` | 8.92 |
  | Four independent one-GPU runs at once | 2.73 to 3.00 each |

NVLink only shrinks the DDP penalty. Per GPU, DDP never beat independent
single-GPU jobs on either box, and an A100 is slower than a 5090 here.

### Single-GPU options

Measured on one RTX 5090 (Vast 61340002, EPYC 9755, driver 610.57) with
in-training evaluations off.

| Variant | Wall s/iteration | Outcome |
| --- | --- | --- |
| TF32 base | 1.876 | |
| Whole update captured in one CUDA graph | 1.863 | Under 1 %; not adopted |
| Reset `set_const` skipped (upper bound only; wrong physics) | 1.722 | Not usable |
| CUDA MPS, collector and trainer sharing the GPU | 1.683 | Illegal memory access at iteration 344, as in the MPS fault investigation above |
| BF16 autocast over the whole prior | 1.204 | Diverged: the gradient norm climbed from about iteration 100, and the loss was 5.03 at 200 |
| Whole-prior BF16 plus the CUDA graph | – | NaN |

With the GPU to itself, one 64-minibatch pass took 2.03 s in FP32 eager,
1.315 s in TF32 and 0.70 s in whole-prior BF16.

tinygrad was tried as the optimization backend on branch `stage2-tinygrad`
(`0dbbce5`, not merged). It matched PyTorch's training (300-iteration loss
2.555 against 2.505, held-out cross-entropy 3.066 against 3.056) but took
2.33 s per iteration against PyTorch's 1.77 s on the same host. Its matmul
kernels were the gap. That branch's copy of this file has the details.

### Partial BF16 (adopted)

Two variants keep attention, LayerNorm, the residual stream, the token
embedding and the loss in FP32/TF32:

- FFN: only the six transformer feed-forward Linears in BF16.
- FFN+head: those, plus the output head and the two observation-encoder
  Linears (nine layers).

They ran on Vast 61350474 (4 x RTX 5090, driver 595.58) at `c9012a8`, with a
scratch patch whose layer change is identical to the committed
`bf16_linears`. The test was four 1000-iteration runs side by side, one per
GPU: TF32, FFN, FFN+head, and TF32 with seed 2 for run-to-run noise. Quality
was evaluated at 1000.

| GPU-alone pass | s/pass | Drift after 4 passes |
| --- | --- | --- |
| FP32 eager | 1.852 | reference |
| TF32 | 1.283 | 0.064 |
| FFN | 1.049 | 0.071 |
| FFN+head | 1.030 | 0.066 |
| TF32, different minibatch order | | 0.704 |

Drift is the weight distance from FP32 eager after four identical passes, in
units of FP32 eager's own weight change.

| 1000-iteration runs | TF32 | TF32 seed 2 | FFN | FFN+head |
| --- | --- | --- | --- | --- |
| Median s/iteration | 1.740 | 1.728 | 1.419 | 1.401 |
| Average wall s/iteration | 1.977 | 1.987 | 1.718 | 1.706 |
| Transitions/s | 33,155 | 32,979 | 38,149 | 38,409 |
| Training loss, iterations 901 to 1000 | 2.295 | 2.295 | 2.295 | 2.294 |
| Largest gradient norm, iterations 901 to 1000 | 2.0 | 2.0 | 2.0 | 2.0 |
| Held-out cross-entropy at 1000 | 2.626 | 2.683 | 2.628 | 2.611 |
| Free upright fall/stuck rate | 0.164 | 0.172 | 0.214 | 0.156 |
| 2.4 m/s push fall/stuck rate | 0.174 | 0.180 | 0.255 | 0.154 |
| 9.8 m/s push recovered rate | 0.318 | 0.318 | 0.253 | 0.336 |
| Free upright 10 s root APD | 0.658 m | 0.604 m | 0.774 m | 0.626 m |
| Free normalized jerk median | 57.0 | 55.9 | 57.2 | 56.8 |

The runs shared one host's CPUs, so compare the speed rows with each other.
Neither BF16 variant shows the whole-prior variant's gradient-norm growth.
The 100-iteration loss means ending at 100, 200, 400, 600, 800 and 1000
stay within 0.002 of TF32. FFN+head is
inside the TF32 range on every quality measure. FFN alone scored worse on
quality despite equal loss and cross-entropy. That is one evaluation of one
seed, likely noise, but it is not ruled out. The owner made FFN+head the
default on 2026-11-19 (spec, Accepted throughput decisions).

### Validation of the committed `bf16_linears`

Host: Vast 61360000 (1 x RTX 5090, EPYC 9755, driver 610.57), Miniverse
disabled as above. The diff was applied unchanged to two revisions.

- **Layer probe.** These were checked on the GPU against a plain prior:
  - The swap converts exactly the nine intended layers, with the same
    initialization and state-dict keys.
  - Eval-mode logits are bitwise equal.
  - Train-mode logits differ from FP32 by 3.2e-3 relative and equal a
    hand-written BF16 reference exactly.
  - Gradients and parameters stay FP32.
  - `Stage2Cfg()` has `bf16_linears=True`, and a pre-BF16 `config.json`
    loads with `False`.
- **`c9012a8` with the real teacher.** The runs used
  `torchrun --nproc-per-node 1 -m gpc_mjlab.scripts.train_stage2 --width 1024
  --teacher-status stage1.5-candidate --iterations 300 --set
  async_collect=true env_groups=4 latest_interval=200`, plus
  `bf16_linears=false` for the control:

  | 300 iterations, seed 1 | BF16 (default) | TF32 control |
  | --- | --- | --- |
  | Median s/iteration (optimization) | 1.444 (1.427) | 1.805 (1.792) |
  | Training loss, means of iterations 1-100 / 101-200 / 201-300 | 3.554 / 2.822 / 2.632 | 3.555 / 2.823 / 2.630 |
  | Held-out cross-entropy at 200 / 300 | 3.185 / 3.047 | 3.192 / 3.047 |
  | Largest gradient norm | 3.65 | 3.67 |

  The 1000-iteration FFN+head run gave 3.556 / 2.822 / 2.633 over the same
  windows, matching the committed version. Rerunning the BF16 command with
  `--iterations 320` resumed at 300 with `bf16_linears=true` from the stored
  config and reached 320.

  The loss rose to 3.05–3.12 for the first four iterations after the
  resume, then returned to 2.53. Resume restarts every simulator episode, so
  that first collection holds only episode starts; this is not a BF16
  effect.

  Training state was preserved at 0, 200, 300 and 320. `gpc-evaluate-stage2
  --export` passed:
  - 0 token mismatches in 32 parity samples;
  - closed loop of 4242 steps with 0 token mismatches;
  - action difference 4.3e-6.
- **`main` (`acbabcd`).** No 87-frame teacher exists, so this used a random
  untrained 87-frame tracker (`--teacher-status smoke`, mechanics only, 60
  then 80 iterations):
  - training ran at 1.42 s per iteration;
  - the resume at 60 worked;
  - training state was preserved at every evaluation;
  - the export had 0 token mismatches in parity and in 782 closed-loop steps.

  Learned-prior quality on `main` waits for an 87-frame teacher. The later
  commits `cf35fc7` to `b3a3039` change telemetry and reference offsets, not
  the prior's optimization.

### Stream collection (default since 2026-11-19)

With `async_collect=true` on CUDA, `stream_collect` (on by default;
`stream_collect=false` restores the collector process) replaces the
collector process with `StreamCollection` (`stage2_async.py`), which works
like this:

- The collector runs in the trainer process and keeps the legacy default
  stream, which MJLab's Warp stream already synchronizes with.
- Optimization runs on a non-blocking stream.
- After every third minibatch is queued, the host queues one collection
  step. That is 21 steps per pass, against the 65 calls per 4 passes the
  collector needs.
- CUDA events order the rollout buffers instead of IPC queues.
- Collection steps run with TF32 off. The flag is read when each matmul
  is launched, and one host thread launches both workloads, so the frozen
  teacher stays FP32.
- The collector shares the trainer's random generators, so runs are
  statistically equivalent to process mode but not identical.
- Without MPS, kernels from both workloads overlap in one CUDA context.

It ran on the same 1 x 5090 host (Vast 61360000) at `c9012a8` with the BF16
default and the real teacher, 300 iterations then a resume to 320, against
the process-mode BF16 run above:

| | Stream | Collector process |
| --- | --- | --- |
| Wall time, iterations 100 to 300 | 298.9 s (1.49 s/iteration) | 334.4 s (1.67 s/iteration) |
| Wall time, iterations 1 to 300 | 539 s | 585 s |
| Iterations waiting for the collector (51 to 300) | 0 | 62, about 0.73 s each |
| Training loss, means of iterations 1-100 / 101-200 / 201-300 | 3.549 / 2.806 / 2.628 | 3.554 / 2.822 / 2.632 |
| Held-out cross-entropy at 300 | 3.079 | 3.047 |

The cross-entropy difference is within the 0.057 spread between the two
TF32 seeds in the partial-BF16 comparison.

In process mode, time-slicing between the two CUDA contexts leaves the
collector unable to finish one 64-step, 4096-environment rollout within
four passes, so every fourth iteration waits.

A scratch benchmark measured the parts in isolation:

- An optimization pass on the side stream takes 1.07 s with nothing else
  running.
- A rollout alone takes 1.93 s, all of it on the host: each step blocks on
  the GPU 47 times.
- Interleaved passes take 1.50 to 1.55 s.

Other checks:

- A scratch assertion confirmed that TF32 was off at every teacher call in
  all 80 rollouts.
- Training state was preserved at 0, 200, 300 and 320.
- The resume worked.
- On `main` (`757cced`) with the random smoke teacher, stream mode took 1.61
  s per wall iteration against 1.79 s, and resumed at 60.

The owner made stream collection the default on 2026-11-19 (spec, Accepted
throughput decisions). Multi-GPU DDP with stream collection and runs longer
than 320 iterations are untested. Run configurations stored before then
resume with the collector process.

### Where the optimizer pass goes

A `torch.profiler` trace of one 64-minibatch pass with the GPU to itself
(1 x RTX 5090, Vast 61377027, `c9012a8` with the BF16 and stream defaults)
took 1.046 s:

| Part | Time |
| --- | --- |
| FP32 memory-efficient attention kernels (`fmha_cutlassF` 145 ms, `fmha_cutlassB` 220 ms) | 365 ms |
| TF32 attention input/output projections | about 234 ms |
| BF16 feed-forward and head | about 230 ms |
| AdamW and gradient clipping | about 65 ms |

The attention arithmetic itself is a tiny fraction of the pass's FLOPs. The
fused kernel is tiled for long sequences and wastes nearly all of its work on
4 positions. Interleaved with stream collection the pass takes about 1.63 s:
the MuJoCo Warp kernels add about 0.41 s on the GPU, and a collection step
spends about 33 ms on the host with 47 host synchronizations, several of them
inside MJLab.

### Attention options

`train_attention` (`stage2.py`) swaps each layer's `nn.MultiheadAttention`
class for `TrainAttention`, which keeps the parameters, their initialization
and state-dict keys. Eval mode is the plain FP32 layer, so evaluation,
generation and export are unchanged (eval logits bitwise equal on the GPU).
In training it offers two options (owner, 2026-11-19; spec, Accepted
throughput decisions). `attention_math` is on by default since the
4000-iteration runs below; `bf16_attention` is off, and run configurations
written before the change resume with the fused kernel:

- `attention_math`: compute the 4-position attention directly instead of
  `scaled_dot_product_attention`. Scores and the weighted sum are elementwise
  FP32 products, so the trainer's TF32 setting does not reach them.
- `bf16_attention`: run the input and output projections in BF16 and return
  FP32.

All runs used `c9012a8` with the real teacher and code identical to the
committed class, one RTX 5090 per run, 1000 iterations, quality at 1000.

**Speed.** GPU-alone optimizer pass (64 minibatches, TF32, compiled loss,
`bf16_linears`); drift is after 4 passes, as in "Partial BF16":

| Variant | s/pass | Drift |
| --- | --- | --- |
| FP32 eager | 2.128 | reference |
| Fused kernel (previous default) | 1.062 | 0.090 |
| Direct attention with matmuls (first version) | 0.777 | 0.101 |
| `bf16_attention` | 0.926 | 0.101 |
| Both (matmul version) | 0.648 | 0.099 |
| Both, with `torch.compile` max-autotune | 0.609 | 0.094 |
| Fused kernel, different minibatch order | | 0.701 |

A second host measured the fused kernel at 1.025 s, the matmul version at
0.711 s and the elementwise `attention_math` at 0.658 s.

**TF32 in the first version.** Its `Q·Kᵀ` and attention·V were matmuls,
which the trainer's TF32 context reaches; the fused kernel keeps them FP32.
Against FP64, with TF32 on (eager and compiled alike):

| Attention core | Forward rel. error | Gradient rel. error |
| --- | --- | --- |
| Fused kernel | 2.9e-7 | 2.5e-6 |
| Matmul version | 1.4e-7 | 2.9e-4 (6.0e-7 with TF32 off) |
| Elementwise (committed) | 1.2e-7 | 5.5e-7 |

**Quality, three seeds.** Wall s/iteration, held-out cross-entropy, and
free upright fall / 2.4 m/s push fall / 9.8 m/s push recovered rates. Speed
compares only within seed 2, whose four runs had the same CPU type; the
other seeds' runs were on different hosts.

| Seed | Fused (previous default) | BF16 + matmul | Matmul (TF32) | Elementwise (exact FP32) |
| --- | --- | --- | --- | --- |
| 1 | 1.501 s, 2.661, 0.141 / 0.172 / 0.344 | 1.123 s, 2.576, 0.188 / 0.211 / 0.266 | 1.171 s, 2.611, 0.122 / 0.164 / 0.383 | 1.312 s, 2.573, 0.151 / 0.195 / 0.336 |
| 2 | 1.527 s, 2.610, 0.151 / 0.172 / 0.326 | 1.098 s, 2.634, 0.229 / 0.302 / 0.240 | 1.184 s, 2.649, 0.206 / 0.273 / 0.255 | 1.110 s, 2.648, 0.174 / 0.201 / 0.331 |
| 3 | 1.647 s, 2.696, 0.198 / 0.237 / 0.346 | 1.307 s, 2.653, 0.242 / 0.333 / 0.271 | 1.317 s, 2.635, 0.279 / 0.323 / 0.143 | 1.097 s, 2.614, 0.240 / 0.336 / 0.221 |

Training loss (100-iteration mean at 1000: 2.291 to 2.308) and the largest
gradient norm (2.0 to 2.1) matched in every run.

**Seed-3 replicates.** Same-seed runs are not bitwise reproducible (losses
differ from iteration 5), so replicates measure run-to-run noise. Four runs
on one 4 x RTX 5090 host (Vast 61483006), seed 3, `quality_seeds=8`:

| Run | Wall s/iteration | Held-out CE | Free fall | 2.4 m/s fall | 9.8 m/s recovered |
| --- | --- | --- | --- | --- | --- |
| Fused, a | 1.832 | 2.671 | 0.188 | 0.209 | 0.355 |
| Fused, b | 1.835 | 2.664 | 0.216 | 0.250 | 0.261 |
| Elementwise, a | 1.478 | 2.621 | 0.271 | 0.322 | 0.242 |
| Elementwise, b | 1.493 | 2.637 | 0.227 | 0.329 | 0.197 |

The agreed rule was to adopt `attention_math` if the spread between the two
fused runs was at least the gap between the two variants' means on each
measure. The gaps were +0.047 free fall (spread 0.028), +0.096 push fall
(0.041) and −0.089 recovery (0.094), so it failed on the fall rates. The fall
rates were also higher than the fused kernel's in every seed above.

**Dropout probe.** The remaining difference between the two exact paths is
how attention dropout is drawn. On an RTX 5090 (Vast 61492975), FP32 with
identical weights and dropout 0.1:

- Over 400 samples of layer-0 attention, both paths' means matched the
  no-dropout output within sampling noise, and the variance ratio
  (elementwise / fused) was 1.0005 (0.999 to 1.0014 per position).
- Over 96 full-prior samples, the mean losses were 7.95263 and 7.95249, and
  the mean gradients differed by 5.5e-2 relative. Two independent means are
  expected to differ by about 5.6e-2 at that sample count (half-split noise
  3.9e-2 per path).

The two paths are therefore numerically and statistically the same as far as
measured, yet the 1000-iteration results above favoured the fused kernel.

**Compiled dropout probe.** The same comparison on the trainer's compiled
loss (TF32, `bf16_linears`, dropout 0.1), on an RTX 5090 (Vast 61494813):
both paths' attention matched the no-dropout output with relative bias
1.68e-2, the sampling noise; mean variance was 1.0067e-2 (fused) and
1.0074e-2 (elementwise), equal per position; masks drawn by consecutive calls
and by two calls in one compiled graph were uncorrelated (−0.003 to +0.004).
The mean gradients differed by 5.58e-2 relative against 5.57e-2 expected from
noise, and no parameter's difference exceeded 1.09 times its noise.

**4000-iteration runs.** To check whether the 1000-iteration gap holds with
training length, one fused and one elementwise run per seed trained 4000
iterations, `quality_seeds=8`, quality at 0, 1000, 2000, 3000 and 4000.
Code `c9012a8` with the committed class and real teacher, torch 2.14.1,
`--width 1024 --iterations 4000 --set async_collect=true env_groups=4
stream_collect=true quality_seeds=8 seed=<seed> [attention_math=true]`, one
RTX 5090 per run: fused seed 1 on Vast 61494813 (EPYC 9474F), elementwise
seed 1 on 61497432 (EPYC 9655), fused seed 2 on 61494818 (Ryzen 7950X) and
elementwise seed 2 on 61497435 (EPYC 7642). Training state was preserved at
every evaluation of every run.

Quality as free upright fall / 2.4 m/s push fall / 9.8 m/s push recovered
(lower, lower, higher is better):

| Iteration | Fused, seed 1 | Elementwise, seed 1 | Fused, seed 2 | Elementwise, seed 2 |
| --- | --- | --- | --- | --- |
| 1000 | 0.150 / 0.192 / 0.328 | 0.167 / 0.191 / 0.363 | 0.188 / 0.232 / 0.272 | 0.189 / 0.210 / 0.241 |
| 2000 | 0.150 / 0.184 / 0.324 | 0.180 / 0.212 / 0.329 | 0.164 / 0.199 / 0.342 | 0.132 / 0.160 / 0.360 |
| 3000 | 0.159 / 0.199 / 0.388 | 0.141 / 0.175 / 0.337 | 0.118 / 0.158 / 0.363 | 0.152 / 0.173 / 0.417 |
| 4000 | 0.122 / 0.160 / 0.359 | 0.113 / 0.157 / 0.341 | 0.111 / 0.138 / 0.399 | 0.159 / 0.192 / 0.415 |

The elementwise-minus-fused difference changed sign four times across the
eight paired checkpoints; its mean was +0.009 free fall, +0.001 push fall and
+0.004 recovery. A single run moves as much between checkpoints (fused seed
2's free fall went from 0.188 to 0.111). Training loss (100-iteration mean)
at 4000 was 2.007 / 1.992 (seed 1, fused / elementwise) and 1.996 / 2.009
(seed 2); held-out cross-entropy was 2.284 / 2.249 and 2.280 / 2.294.

Wall s/iteration was 1.885 / 1.522 (seed 1) and 1.721 / 1.635 (seed 2); the
CPUs differ within each pair, so the same-host seed-2 ratio above (1.527
against 1.110 s) is the speed comparison. At matched wall clock the
elementwise runs had the lower training loss (at 3000 s: 2.139 against 2.207
and 2.168 against 2.186), and quality at matched wall clock (fused at 3000
against elementwise at 4000) again split by seed.

So no systematic quality difference is visible over longer training, and the
1000-iteration gap, including the seed-3 replicates, is attributed to
run-to-run noise in the closed-loop evaluation. A difference smaller than
about 0.02 cannot be resolved with eight quality seeds at single checkpoints;
averaging several late checkpoints or more quality seeds is needed for that.
`attention_math` became the default on this evidence (owner, 2026-11-19).

**Mechanics.** These were checked with the option on:

- The GPU probe passed: layer swap, eval logits bitwise equal, gradients FP32.
- Training state was preserved at every evaluation of every run.
- A resume from 1000 to 1020 kept the setting.
- On `main` (`93bacef`), with a random 87-frame smoke teacher, the trainer
  ran 60 iterations and resumed to 80.

### Other speed ideas tried (2026-11-19)

All on 1 x RTX 5090 per run at `c9012a8` with the real teacher, 1000
iterations unless stated, compared with a default run on the same host.
None was adopted, and the spec's recipe is unchanged.

| Idea | Result |
| --- | --- |
| Collection in a background thread (needs TF32 off) | 1.33 s wall/iteration against 1.19 s for stream collection at 300 iterations: the pass gets faster but waits 0.48 s for collection |
| Collection on a high-priority CUDA stream | 1.18 s, no change; with the thread, 1.29 s |
| TF32 off with both attention options | 1.19 s, no change: almost no TF32 matmuls remain |
| `torch.compile` max-autotune | 1.135 s against 1.185 s (4 %); not adopted |
| Minibatch 2048 (LR 1.41e-4), 4096 (2e-4 or 4e-4), 3000–4000 iterations | Same wall time per iteration (each still processes 65,536 transitions); batch 1024 has the lowest loss at every matched wall clock; at equal data, held-out cross-entropy at 2000 was 2.454 (1024), 2.439 (2048), 2.454 (4096, √ LR) and 2.612 (4096, linear LR) |
| 8 or 16 environment groups (default 4) | 1.414 and 1.408 s against 1.548 s wall (−9 %); held-out cross-entropy 2.657 and 2.628 against 2.693 and 2.638 (two seeds of 4 groups); quality mixed within noise. Measured before the attention defaults; would change the spec's environment groups |
| LR 2e-4, 4e-4, 8e-4 with a 2000-step linear warm-up | Held-out cross-entropy 2.769, 2.964, 3.078 against 2.678 at 1e-4 |
| Warm-up alone at 1e-4 | 2.666 against 2.690, no effect |
| Dropout 0 | 1.488 s against 1.531 s wall (−3 %); held-out cross-entropy 2.661 against 2.690; free fall 0.214 against 0.128 |
| Dropout 0 with LR 4e-4 and warm-up | Loss NaN at iteration 558 after normal training (gradient norm 1.6–3.0 just before) |

A literature review of attention and architecture options for this shape is in
[this artifact](https://ampcode.com/artifacts/stage-2-prior-ranked-speed-and-efficiency-candidates-for-one-928cfe64-3b64-4d36-80fd-827094715606).
Its untested candidates include grouped-query attention, a parallel
attention+feed-forward block and a depth-transformer split; each changes the
accepted architecture.

## Launch commands

Width 512 was removed on 2026-11-18 (spec, Width), and `--width` with it; every
run is width 1024. The commands recorded above that pass `--width` ran on
earlier commits. Run on the GPU host at the commit that contains this file:

```bash
uv sync --extra cu130
TEACHER=runs/<stage15-job>/checkpoints/policy_<N>.pt
uv run gpc-train-stage2 --motions data/motions --teacher $TEACHER \
  --teacher-status stage1.5-accepted --run-dir runs/stage2 --iterations <BUDGET>
uv run gpc-evaluate-stage2 --motions data/motions --run-dir runs/stage2 \
  --teacher $TEACHER --report runs/stage2/eval_report.json \
  --export runs/stage2/local_export
uv run gpc-check-miniverse-stage2 BUNDLE@REVISION --starts 6 --seeds 2 \
  --report runs/stage2/check.json
```

Before that, a Stage 1 tracker can exercise the full pipeline on the GPU with
`--teacher-status stage1`; that is not the accepted teacher.

## Not yet verified

- Any learned-prior quality: held-out token loss, closed-loop generation,
  recovery need an accepted Stage 1.5 teacher and
  GPU runs at the specified 1024 environments and 1024-example minibatches.
- CUDA execution, GPU throughput and memory, and CUDA resume (RNG states are
  moved to the CPU before restoring, as Stage 1 does since `af1e875`).
- Inference latency on the intended deployment hardware.

## Remaining decisions

- Finite quick-validation and full budgets and numeric acceptance gates.
  Deployment-hardware latency at width 1024 was not measured.
- Expert-collection corpus coverage, filtering and reset sampling.
