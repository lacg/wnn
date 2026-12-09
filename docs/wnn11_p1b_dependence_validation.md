# WNN-11 P1b — does the data agree with the physics coupling table?

09/12/2026. Branch `wnn11-p1b`. Gate from `docs/wnn11_flight_dynamics_review.md` §4: the physics **H** pairs of
§2 must rank in the **top quartile** of the label-aware **synergy** table (and the review predicts |Spearman| ranks
them low). Report-only; no flight scoring, no selection.

## Verdict

**The gate fails: physics and data disagree on synergy.** Over OTB10 s1–s3 (pooled regime), **1 of 13** physics H
pairs ranks in the synergy top quartile (T1 `alt_err–vz`, at the 100th percentile, 0.60 bits — the single most
synergistic pair of the T bank on every seed). The attitude and yaw PD/PI pairs (P1, P2, R1) sit at the **bottom**
of the synergy table (percentiles 0–25, interaction information −0.05 to −0.32 bits): on closed-loop tracking
records they are **redundant**, not synergistic, because the loop drives `roll_err` and `gyro_x` together
(|Spearman| 0.74 pooled, 0.91 at T = 3.5). The review's premise that x and x-dot are uncorrelated holds for a
stationary signal, not for a regulated tracking loop: **Spearman and NMI rank P1/P2/R1 in the top quartile (9/13
and 8/13 H pairs)**, so a rank correlation does find them here. The pairs only the physics sees are the T-bank
thrust pairs T2/T3 (`vz–acc_z`, `acc_z–coll_cmd`, `ar_*–acc_z`): no measure puts them in its top quartile, and
`ar_x–ar_y` is found only by NMI (97th percentile; Spearman 0.000, as predicted for orthogonal harmonics).

Consequence (the review's own rule): a `mix` arm must **not** use synergy (it would actively demote P1/P2/R1);
**arm 1 stays physics-only** (`fsn_tables/p1b_physics_v1.json`). The `p1b_v1.json` mix table (alpha 0.5) is built
and committed so the comparison is possible, but this report does not recommend flying it.

| H pairs in the top quartile (s1–s3 mean pct) | NMI | synergy | joint MI I(a,b;y) | Spearman |
|---|---|---|---|---|
| pooled (T = 3.5 + 5.5 + 15) | 8/13 | **1/13** | 8/13 | 9/13 |
| T = 3.5 only (the agile regime) | 7/13 | **1/13** | 7/13 | 9/13 |

## Data

- Records: `ram_controller.sample_student_records` (ABI 87): the published OTB10 winner of each seed
  (`logs/controller/ctrl48/C-S2-..._trpl2h5otb10_full_s{1,2,3}_winner.yaml.gz`) flying its own training rollout
  (the DAgger trainer's `rollout_and_label_inner`, the student flying, the run's training plant: mocap, L4C, wear,
  mass), CPU only, figure-8 pinned to T = 3.5 / 5.5 / 15 s (ramp start, no rotation, laps 4 / 4 / 2 = cap 30 s),
  24 episodes per period, seed 111. One row = one decision step (100 Hz): the 37 feature values step() encodes and
  the teacher's bank label [T, p, q, r] the trainer would write. Rows after an episode's first observed |e| > 1 m and
  the 1 s ramp are dropped: 158,400 rows per seed kept (33,600 / 52,800 / 72,000).
- Units: 28 = the 37 rows with the outer twins merged into their source (review §5.1). Each unit is discretised at
  its rows' thermometer cuts (the run's own address function, `bit = value >= cut`; a merged unit's code is the
  joint code), each label into 8 equal-frequency bins. Entropies Miller–Madow corrected.
- Measures (Rust, `ram_core::feature_specialisation::DependenceTables`): NMI = I(a;b)/sqrt(H(a)H(b));
  synergy_k = I(a,b;y_k) − I(a;y_k) − I(b;y_k) (interaction information: > 0 synergy, < 0 redundancy); joint MI
  I(a,b;y_k); |Spearman| of the units' source rows (diagnostic).
- Percentile = mid-rank position of the pair among the bank's 378 unordered unit pairs; s1–s3 mean.
  Per-seed tables: `experiments/wnn11/dep_l2bnmp_mocap_trpl2h5otb10_s{1,2,3}.json`.
- Reproduce (per seed, ~3 min CPU):
  `nice -n 15 python -m wnn.control_bench.probes.fsn_dependence measure l2bnmp_mocap_trpl2h5otb10_s1 --eps 24`;
  `... validate dep_*.json [--regime T=3.5]`; `... combine dep_*.json --alpha 0.5 --trace-out ... --out ...`.

Seed stability (synergy, bits, pooled / T = 3.5): `alt_err–vz` T 0.567 / 0.568 / 0.673 and 0.465 / 0.362 / 0.421;
`roll_err–gyro_x` p −0.251 / −0.304 / −0.282 and −0.849 / −0.882 / −0.712; `ar_x–ar_y` T −0.010 / −0.033 / −0.013;
`yaw_err–gyro_z` r −0.059 / −0.031 / −0.062. The sign pattern is the same on all three seeds.

## Tables (pooled regime, s1–s3 mean; "pct (value)")

| bank T (pooled) | group | s | NMI pct (val) | synergy pct (bits) | joint MI pct (bits) | Spearman pct (val) |
|---|---|---|---|---|---|---|
| alt_err-vz | T1 | H | 41 (0.016) | 100 (0.603) | 100 (1.437) | 79 (0.107) |
| vz-acc_z | T2 | H | 34 (0.011) | 15 (-0.004) | 81 (0.265) | 80 (0.118) |
| acc_z-coll_cmd | T2 | H | 25 (0.003) | 74 (0.038) | 89 (0.476) | 50 (0.018) |
| ar_x-ar_y | T3 | H | 97 (0.281) | 2 (-0.019) | 67 (0.141) | 10 (0.000) |
| ar_x-acc_z | T3 | H | 57 (0.034) | 5 (-0.013) | 63 (0.133) | 43 (0.013) |
| ar_y-acc_z | T3 | H | 52 (0.026) | 20 (-0.003) | 67 (0.142) | 54 (0.029) |
| coll_cmd-alt_err | T4 | M | 96 (0.266) | 0 (-0.281) | 96 (0.722) | 92 (0.553) |
| ar_y-roll_err | T5 | M | 83 (0.103) | 74 (0.036) | 75 (0.166) | 82 (0.176) |
| ar_x-pitch_err | T5 | M | 73 (0.072) | 69 (0.034) | 70 (0.148) | 82 (0.150) |
| alt_err-ar_x | T6 | LM | 47 (0.021) | 99 (0.130) | 99 (0.842) | 54 (0.025) |
| alt_err-ar_y | T6 | LM | 41 (0.016) | 99 (0.143) | 100 (0.854) | 44 (0.014) |

| bank p (pooled) | group | s | NMI pct (val) | synergy pct (bits) | joint MI pct (bits) | Spearman pct (val) |
|---|---|---|---|---|---|---|
| roll_err-gyro_x | P1 | H | 95 (0.252) | 1 (-0.279) | 80 (0.475) | 96 (0.737) |
| roll_err-roll_i | P2 | H | 98 (0.358) | 0 (-0.322) | 95 (0.605) | 97 (0.836) |
| ar_y-gyro_x | P3 | M | 81 (0.091) | 49 (0.005) | 83 (0.507) | 87 (0.331) |
| ar_y-roll_err | P3 | M | 83 (0.103) | 82 (0.061) | 98 (0.659) | 82 (0.176) |
| e_y-v_y | P4 | M | 77 (0.077) | 87 (0.045) | 88 (0.554) | 86 (0.283) |
| ev_y-v_y | P4 | M | 92 (0.190) | 18 (-0.022) | 88 (0.561) | 92 (0.597) |
| acc_y-v_y | P5 | M | 100 (0.450) | 0 (-0.343) | 80 (0.494) | 100 (0.953) |
| abp_r-roll_err | P6 | M | 93 (0.206) | 8 (-0.055) | 92 (0.573) | 94 (0.687) |
| ar_x-roll_err | P7 | L | 85 (0.120) | 10 (-0.043) | 93 (0.581) | 46 (0.017) |
| acc_z-roll_err | cross | L | 52 (0.026) | 18 (-0.018) | 75 (0.446) | 53 (0.037) |

| bank q (pooled) | group | s | NMI pct (val) | synergy pct (bits) | joint MI pct (bits) | Spearman pct (val) |
|---|---|---|---|---|---|---|
| pitch_err-gyro_y | P1 | H | 77 (0.081) | 25 (-0.000) | 26 (0.072) | 91 (0.493) |
| pitch_err-pitch_i | P2 | H | 98 (0.369) | 16 (-0.022) | 51 (0.122) | 99 (0.877) |
| ar_x-gyro_y | P3 | M | 67 (0.055) | 54 (0.017) | 58 (0.140) | 87 (0.319) |
| ar_x-pitch_err | P3 | M | 73 (0.072) | 94 (0.072) | 88 (0.230) | 82 (0.150) |
| e_x-v_x | P4 | M | 64 (0.045) | 96 (0.080) | 97 (0.303) | 67 (0.040) |
| ev_x-v_x | P4 | M | 96 (0.275) | 17 (-0.053) | 91 (0.251) | 97 (0.803) |
| acc_x-v_x | P5 | M | 100 (0.467) | 0 (-0.138) | 63 (0.181) | 100 (0.959) |
| abp_p-pitch_err | P6 | M | 80 (0.096) | 68 (0.028) | 80 (0.193) | 89 (0.450) |
| acc_z-pitch_err | cross | L | 37 (0.012) | 35 (0.003) | 25 (0.072) | 47 (0.020) |

| bank r (pooled) | group | s | NMI pct (val) | synergy pct (bits) | joint MI pct (bits) | Spearman pct (val) |
|---|---|---|---|---|---|---|
| yaw_err-gyro_z | R1 | H | 77 (0.075) | 5 (-0.051) | 89 (0.382) | 84 (0.200) |
| yaw_err-yaw_err_i | R1 | H | 82 (0.099) | 2 (-0.078) | 97 (0.480) | 87 (0.328) |
| gyro_z-yaw_err_i | R1 | H | 86 (0.136) | 16 (-0.023) | 77 (0.272) | 87 (0.344) |
| gyro_y-ar_y | R2 | M | 48 (0.025) | 44 (0.006) | 47 (0.176) | 37 (0.011) |
| acc_z-gyro_z | R3 | LM | 49 (0.023) | 18 (-0.014) | 19 (0.110) | 32 (0.007) |
| coll_cmd-gyro_z | R3 | LM | 33 (0.010) | 92 (0.059) | 90 (0.387) | 38 (0.009) |

T = 3.5 only (same layout; full tables: `validate ... --regime T=3.5`): T bank H in the top quartile NMI 1/6,
synergy 1/6, joint MI 2/6, Spearman 2/6; p 2/2, 0/2, 2/2, 2/2; q 2/2, 0/2, 1/2, 2/2; r 2/3, 0/3, 2/3, 3/3. The P1
redundancy deepens in the agile regime (`roll_err–gyro_x` synergy −0.81 bits, Spearman 0.91).

What the data ranks highest that the physics table does not list (pooled synergy, s1–s3 mean): T `coll_cmd–vz`
0.28, `coll_cmd–ar_x/ar_y` 0.13; p `abp_r–ar_y` 0.22, `e_y–abp_r` 0.14; r `coll_cmd–ar_x` 0.19, `coll_cmd–abp_p`
0.16. **Caveat:** `coll_cmd` is a per-episode constant, so with 72 episodes per seed it acts as an episode
identifier: pairing it with anything conditions on the episode, which a finite-sample information estimate rewards.
Its prominence in every bank's synergy top list (including r) is most likely that artefact, not physics.

## Why synergy fails here (and what would not)

Interaction information is NET synergy minus redundancy. On closed-loop data the regulated error rows and their
rates are strongly coupled (the loop makes them so), which makes the P1/P2/R1 pairs redundant about the label even
though a PD law uses both. A measure that separates the two parts (a partial-information decomposition) would be
the next candidate; joint MI I(a,b;y) ranks P1/P2/R1 high (8/13 H pairs) but is dominated by the more relevant single
unit (it is relevance, not "must share a neuron"). Neither changes the recommendation: the data sets at most a prior,
the physics table is the arm-1 prior, and the closed-loop scorer decides.

## Combination rule (`src/wnn/control/fsn_combine.py`)

`C_b = alpha * P_b + (1 - alpha) * D_b`, then `C_b[i, j] = 1` for every co-occur pair of bank b (`ar_x`/`ar_y` in T).
`P_b` = the physics table (H 1.0, M 0.6, LM 0.45, L 0.3, 0 unlisted). `D_b` = the bank's pooled synergy as a
percentile rank in [0, 1] among off-diagonal pairs, 0 where synergy <= 0, mean over s1–s3
(`fsn_tables/trace_otb10_v1.json`). alpha = 1 is physics-only (`fsn_tables/p1b_physics_v1.json`, the comparison
arm); `fsn_tables/p1b_v1.json` is alpha = 0.5. Both carry the per-bank quanta, level masks, co-groups and
sign-symmetric flags of `fsn_tables/physics_v1.json` (review §1–§3).

### NMI mix (`p1b_nmi_v1`, added at the WNN-11 merge, 09/12/2026)

Because NMI is the measure that finds the P1/P2/R1 pairs (8/13 H in the top quartile) and the only one that finds
`ar_x–ar_y`, a second data option sits beside synergy: `C_b = 0.5 * P_b + 0.5 * N`, co-occur pairs forced to 1, with
`N` = the pooled NMI (label-free, so one table shared by every bank) as a percentile rank in [0, 1] among the
off-diagonal pairs, mean over s1–s3 (`fsn_tables/trace_nmi_otb10_v1.json`). **Rule: `coll_cmd` is excluded from every
data-derived rank** (`fsn_combine.DATA_EXCLUDED_UNITS`): its row and column are 0 in `N` and it never enters the rank
population, because as a per-episode constant it is an episode identifier (caveat above). Its physics pairs (T2, T4, R3)
still enter through `P_b`. Reproduce: `... combine dep_*.json --measure nmi --alpha 0.5 --trace-version
trace_nmi_otb10_v1 --trace-out fsn_tables/trace_nmi_otb10_v1.json --out fsn_tables/p1b_nmi_v1.json`. The synergy table
`p1b_v1` keeps its original rule (re-running `combine` reproduces it byte for byte). Arm 1's prior is not yet chosen:
`--fs-correlation p1b_physics_v1` (physics-only, the recommendation above) or `--fs-correlation p1b_nmi_v1`.
