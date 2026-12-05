# Motion-quality audit of the training corpus (2026-11-07)

> Historical `gpc-mjlab` record, copied unchanged at `75625da`. It describes the FSQ (16x7) tracker and `gpc-mjlab` paths and commands (`src/gpc_mjlab`, `gpc-*` entry points); in this repository the package is `src/super_adapter`, the entry points are `sa-*`, and the tracker uses SuperMimic's continuous 32-D latent ([stage1-spec.md](stage1-spec.md)).

This audit covers the five-dataset union used by Stages 1, 1.5 and 2: 24,870
clips, 56.8 h, at the revisions pinned before 2026-11-07. It looks for motion a
deployed robot should never learn to express. The clip-level results are in
[motion-quality-audit.json](motion-quality-audit.json), in four categories.

**Decision (owner, 2026-11-07):** remove the first three categories and keep
the review tier. The 380 distinct clips (one snap is also a convulsion clip)
were removed from the Hugging Face datasets as new revisions. Each revision
lists every removed clip and its category under `motionQualityRemoval`:

| Dataset | Prior revision | New revision | Removed |
| --- | --- | --- | --- |
| `dollhouse-g1-bones-15hrs-basic` | `fe408321` | `940f7173` | 29 |
| `dollhouse-g1-bones-advanced` | `831bfecf` | `230a5580` | 313 |
| `dollhouse-g1-bones-floor` | `7f05f58f` | `164c84a2` | 38 |

Every removed snap, and every removed convulsion clip, is one of
bones-advanced's CSV-converted clips. 207 of its 488 CSV-converted clips had
a confirmed snap, which points to the CSV Euler-angle conversion as the
source of the flips.

| Category | Clips | Hours | Share | Proposal |
| --- | --- | --- | --- | --- |
| `involuntary_convulsing` | 26 | 0.05 | 0.09% | Remove |
| `acted_shaking_borderline` | 147 | 0.24 | 0.43% | Owner decision |
| `retarget_joint_snap` | 208 | 0.43 | 0.75% | Remove, or repair the snap frames |
| `retarget_joint_snap_review` | 942 | 1.87 | 3.3% | Keep |

The categories are:

- **Involuntary convulsing** (all in bones-advanced): `postmortem_convulsions_*`,
  `toxic_gas_death_*` and `burning_start_*`. These are seizure-like
  full-body twitching on the floor, a collapse into thrashing, and spasmodic
  flailing.
- **Acted shaking, borderline**: `freezing_cold_*` (shivering),
  `get_rid_of_bug_*`, `toxic_gas_start/loop/stop_*`, `burning_stop_*` and
  `panic_run_away_*`. These contain real shaking or flailing, but it is acted
  and controlled.
- **Retarget joint snaps** (all in bones-advanced): a joint jumps at least
  1.5 rad in one 30 Hz frame, which is at least 45 rad/s. It is almost always
  shoulder pitch or yaw with the arm raised, and the joint often jumps back a
  few frames later. This is a retargeting branch flip, not human motion.
- **Snap review tier**: the largest single-frame joint step is between 1.0
  and 1.5 rad. In a random sample of 9 clips, all 9 were continuous, so this
  tier is mostly genuinely fast motion. It also holds the mirror partners of
  many confirmed snaps, which show the same artifact just below the threshold.

## Method

The audit reads the 30 Hz source shards (`dps` joint angles and `gts` body
positions) before 50 Hz resampling, so interpolation does not add jerk.
Scripts, raw per-clip features and renders are kept untracked in
`runs/motion-quality-audit/` and `.amp/in/artifacts/motion-audit/`.

- **Features.** RMS joint speed above 3 Hz (zero-phase Butterworth
  high-pass), Hogan-Sternad normalized jerk over 0.4 s windows (the GPC
  metric), pelvis height, and the largest one-frame joint, body and root
  steps.
- **Calibration.** The 22 labeled `postmortem_convulsions` clips were the
  positive controls.
  - On the floor (pelvis median below 0.45 m), high-frequency speed times
    normalized jerk separates them well: convulsion and toxic-gas-death
    families take 11 of the top 14 of 94 floor families.
  - Upright, no kinematic feature separates erratic motion from intentional
    fast motion. Hip-hop, cheering, enthusiastic clapping and chest beating
    rank above the convulsions on every feature tried, including high-frequency
    speed, normalized jerk, spectral centroid, periodicity and reversal rate.
- **Selection.** The erratic categories are therefore family-level decisions
  from rendered review, not thresholds. Candidates were:
  - the top floor families by that score;
  - the top families by high-frequency speed;
  - a name search of all 1,108 families for involuntary or distress motion
    (114 families).

  About 45 candidate families were rendered on the Dollhouse G1 and reviewed.
  The families reviewed and kept are listed in the manifest. They include
  crawling and all-fours turns, floor exercises, flips and rolls, controlled
  faints and stunt falls, coughing, rage, crying, itching and screaming.
- **What is not a problem.** The corpus has no root teleports: the largest
  pelvis step is 0.16 m per frame. The highest normalized jerk in the corpus
  belongs to near-still floor idles (kneeling, sitting and all-fours loops).
  That is millimetre capture jitter divided by almost no path length, not
  erratic motion.

## Limitations

- Visual verdicts came from rendered video reviewed by a model. Two of its
  verdicts were wrong: it called fast sit-downs and stand-ups "teleports", and
  the root-step data refuted both.
- The snap thresholds are cut-offs, not reviewed decisions; only 6 confirmed
  snaps and 9 review-tier clips were rendered.
- Upright erratic motion outside the reviewed families can only be found by
  name or by viewing it.
