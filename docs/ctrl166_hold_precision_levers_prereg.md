# CTRL-166: three hold-precision levers on the base TWTMMG — preregistration (19/12/2026)

**Status: FROZEN 19/12/2026 ~18:05 EST (Luiz: "frozen"). Planned 19/12 ~17:45 EST (Luiz: "let's plan for them"); the earlier ~20:00/20:30 stamps in this draft were wrong clock readings.**
Plane CTRL-166 (58775e69-179f-4de7-ba74-31ec44f2e42c). Spec `experiments/controller/ctrl166.toml`, 'C166Q' lines; queued after 'C164Q DONE queue'.

## Why

TWTMMG (CTRL-159 A1, ADOPTED 19/12 at n=5) is the base. TEST, mocap, means over s1..s5: all-in err 1.043 deg, steady 0.781 deg,
pos 0.162 m, 0/17500 fails; track RMSExy 0.155 / 0.259 / 0.313 m at T = 15 / 5.5 / 3.5, T = 3.5 succ 99.5 %. B88 MPCOF tuned
(reference): err 0.432, steady 0.313. The CTRL-165 hold read: the student's own hover equilibrium parks at about +-0.45 deg roll /
pitch, where the teacher label asks for a restoring rate but the RAM decodes about 0; the hold residual carries a 3-3.5 Hz cycle,
and the yaw loop runs at 2-2.4x the teacher's gain with in-band yaw noise. Three single-flag levers aim at those three findings.

## Arms (each ONE flag-value change vs the flown TWTMMG sN; nothing else differs)

| arm | registry arm | flag (base -> arm) | hypothesis |
|---|---|---|---|
| A1 TWTMMGH "hover coverage" | `l2bnmp_mocap_trpl2h5otb10twtmmgh` | `--track-hold-frac 0.25` -> `--track-hold-frac 0.5` | More student-flown hover writes the restoring trim into the off-centre hover addresses, so hold bias, steady and the 3-3.5 Hz cycle shrink. |
| A2 TWTMMGA "inward attitude twins" | `l2bnmp_mocap_trpl2h5otb10twtmmga` | `--obs-mid-twins gyro=0.026:0.8,att=0.00785:0.0436` -> `--obs-mid-twins gyro=0.026:0.8,att=0.0035:0.0262` | The att mid twin resolves roll / pitch error inside the band where the student parks, so the RAM can address (and write) a restoring command there; steady drops. |
| A3 TWTMMGY "yaw delta cap" (low confidence) | `l2bnmp_mocap_trpl2h5otb10twtmmgy` | `--delta-max-yaw 0.5` -> `--delta-max-yaw 0.3` | A smaller yaw-bank step caps the yaw over-gain and in-band yaw noise, so heading error after the first second drops. |

What the flags do (verified in code 19/12):
- `--track-hold-frac` (`tracking.py`, `TrackConfig.hold_frac`, Rust `track_spec.rs::draw`): the TRAIN fraction of episodes drawn as
  HOLD (u0 < hold_frac -> hold, else a figure-8). The base flies 0.25 (= the default). TEST / VAL pools are fixed tables, untouched.
  The draw count is fixed (six uniforms per episode), so only the kind of the episode changes, never the rng stream. Side effect:
  the calibration flies the training mix (CAL regime 'flown'), so the quantile ladders also see more hover; that is part of the arm.
  The driver reports EpisodeConfig field `track` changed (allowed in the spec).
- `--obs-mid-twins` att group (`mid_twins.py::MidTwins.cuts`): h = bpf // 2 = 5 cuts per side, m_k = C (B/C)^(k/6), k = 1..5.
  Base att=0.00785:0.0436 rad -> +-0.60 / 0.80 / 1.06 / 1.41 / 1.88 deg. Arm att=0.0035:0.0262 rad -> +-0.28 / 0.39 / 0.55 / 0.77 /
  1.07 deg (rad 0.00490 / 0.00685 / 0.00958 / 0.01339 / 0.01873). The gyro twin (0.026:0.8 rad/s) and the source rows are unchanged;
  same row count, same bits.
- `--delta-max-yaw` (`controller.rs::delta_max_bank`, ABI 57): the yaw bank's (CTBR r) largest single delta of the delta-law output
  alphabet (decode and DAgger label encoding); the other banks keep `--delta-max 0.6`. The base flies 0.5. With `--delta-leak 0.7`
  (no yaw leak override) the largest sustainable yaw offset scales the same way, delta_max / (1 - leak): 1.67 -> 1.0 (x0.6), and the
  alphabet step gets finer by the same factor.

No new code: controller ABI 102 and the same `HEAD:src/wnn/control` (d74cb766) TWTMMG flew on, so the lineage is mode "tree"
(the driver agrees: "lineage tree: PASS", no determinism gate needed for a flag-value change).

## Predictions (expected direction, paired vs TWTMMG sN)

- A1: all-in steady and err below TWTMMG; hold bias and 1-10 Hz part of the hold residual below TWTMMG (hold_gap_trace +
  hold_gap_decomp, diagnostic); pos no worse. Track RMSExy at T = 3.5 and T = 3.5 succ held (risk: fewer figure episodes, 75 % -> 50 %).
- A2: all-in steady below TWTMMG on 3/3; err below or equal; track unchanged within seed noise (the twin only adds resolution near 0).
- A3: all-in err (it includes heading) below TWTMMG; heading error over t = 2-10 s below TWTMMG and over t = 0-1 s not worse
  (diagnostic, from the hold traces; not a driver stage); roll / pitch steady and track unchanged.

**Would refute:** A1 steady not below TWTMMG on at least 2/3 seeds, or T = 3.5 succ lost on 2/3; A2 steady not below TWTMMG on at
least 2/3; A3 err not below TWTMMG on at least 2/3.

## The read and the decision rule

- The standard all-in table + mocap and the figure-8 track (T = 15 / 5.5 / 3.5), TEST only (35 CF2.1 units), the whole vector
  (err / stable / steady / pos / fails, RMSExy, succ, track err), each arm paired vs TWTMMG sN.
- ADOPT = consistently better in the expected direction on the whole vector, no magnitude bar, judged by Luiz. A T = 3.5 loss is
  weighed, not a veto. n=3 first, n=5 if ambiguous.
- A1 + A2 combined (and any other pairing) is decided after this read, not preregistered here.

## Setup and cost

- s1..s3, seed-major interleave (s1 of A1, A2, A3, then s2, then s3), `--num-eval-folds 5`, each built from the flown TWTMMG sN
  (C159Q) with only the arm flag changed; every TWTMMG invariant kept.
- Scoring stages = the parent's: `track:all`, `track:nom`, `allin`, `allin_pos`, `probe`, `sat`, `sat_pair`, `satobs`, `hold_trace`.
- Cost ~2.7 h per run (TWTMMG walls 155-164 min), 9 runs ~24 h. Queue: C166Q after C164Q; one controller run at a time beside the
  IDS worker.

## Amendment 1 (20/12/2026, before any CTRL-166 run): control tree d74cb766 -> 608190e8

Luiz 20/12: main must carry every update before the restart. main 4e8848c18 = d74cb766 + CTRL-163 (batched VAL hold
reads for --select-hold gate) + CTRL-162 (--select-screen, default off). The CTRL-163 determinism gate flew TWTMMG s1
(gate budget) on the old tree d74cb766 and twice on the merged tree: identical gen digests, checkpoint fingerprints,
STAGE TABLE rows (fit / p99 / hold / R / veto), HEADLINE pick and its held-out numbers (PASS, 43/43 lines; the solo
path's report-only per-candidate VALHOLD blocks are no longer printed). So the CTRL-166 arms stay one flag-value change
vs TWTMMG on the same lineage (mode "tree"), only faster (~-35 min per run). Arms, seeds, reads and rulings unchanged.
