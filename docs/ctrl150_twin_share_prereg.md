# CTRL-150 A2: the hold attitude limit cycle on TWTM — arm "twin share" — preregistration (13/12/2026)

**Status: FROZEN 13/12/2026 07:00 EST — Luiz: freeze; R=0.5,P=0.5; the conditional parent rule (STACK / COMBINE / ALONE) approved.** Luiz approved A2 = variant 1 of
`docs/ctrl149_a2_a3_drafts.md` on 13/12/2026 ~02:15 EST ("only a fraction F of the neurons in each axis bank may sample the
outer-twin rows"). The driver refuses a live start until the status line reads FROZEN.
Plane CTRL-150 (ba16adbb-3df7-4f1a-bb43-fe62d81db514). Branch `ctrl150-twin-share` (off `origin/ctrl149-inner-cuts`).
Specs `experiments/controller/ctrl150.toml` (ALONE), `ctrl150_combine.toml` (COMBINE), `ctrl150_stack.toml` (STACK);
'C150Q' lines. Exactly one of them flies, picked by the declared parent rule below.
Diagnosis: `docs/ctrl_hold_attitude_gap_twtm.md` (cause 2, "twin dilution"). A1: `docs/ctrl149_inner_cuts_prereg.md`.

## The lever

**One new flag:**

    --rf-twin-share R=0.5,P=0.5

- **What it does.** In the roll and pitch output banks, only the first ceil(0.5 x n_bank) output neurons (by rank: 32 of 64)
  may wire an outer-twin row (the CTRL-132 `--obs-outer-twins` rows `*_o`). For the other half every twin row is an
  EXCLUDED feature: never in family, never as a cross connection, so all their address bits fall on the base rows.
  It is a permission, not a quota: an open neuron is never forced onto a twin.
- **What it does not change.** The T and Y banks are untouched (F = 1). Same 37 rows, 370 bits, 256 neurons, 24 bits per
  neuron, the same cross budget (4/24), the same thresholds. Cells and the FPGA/MCU size are unchanged.
- **Where.** The axis receptive-field projection (`controller/receptive_fields.rs`, `TwinShare`), the single repair site
  every GA operator ends in (init, mutate, both crossovers, genesis). A host-side GA operator: no kernel, scorer, trainer
  or exporter change. The flag value is 'F' (every bank) or 'BANK=F,...' over T/R/P/Y (`wnn/control/rf_twin_share.py`).
- **Controller ABI 96** (95 = CTRL-147 r2long, 97 = the stiffer-teacher arm). Flag-off = ABI 94 bit-identical (tests below).
  The wheel is a PRIVATE site `/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site96_ctrl150`, never the shared venv
  (DEPLOY-1212 installs ABI 94 there): every driver call runs with `WNN_CTRL_SITE=<that site>`.
- **Refused combinations** (loud, at arg-parse): `--receptive-fields off`, no twin rows, `--feature-specialisation on`.
  **Open item (Rule 6b):** the WNN-11 FSN projection replaces the RF projection and does not carry the share yet;
  `FsnRuntime.project` would need the per-neuron twin exclusion. Not needed for this arm (FSN was not adopted); raised on
  CTRL-150 so it gets scheduled if FSN returns.
- **Model-free** (standing rule): a connectivity constraint only. No observer, no MPCOF part.

## How F was chosen (train-side data only, never TEST)

Data: `/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/data/ctrl150/` (`twin_stats.py`, `twin_stats.yaml`).

1. **Address statistics** of the flown TWTM s1-s3 winners (the GA's own maps, no flight): per output neuron, bits on twin
   rows and on the inner damping rows (gyro and attitude error of the bank's axis).
2. **Twin activity** on the TWTM student's own samples on the TRAINING plant (student sampler, seed 150, nominal run
   config, 16 eps per regime, ramp and post-crash rows dropped, hover's first 2 s dropped). A twin row is constant (one
   code) inside +-m1, its first cut past the source's outer cut, so it carries information only when |x| > m1. Regimes are
   weighted as the training mix flies them: hold 0.25 (`--track-hold-frac`); fast U[3.5, 4.5] 0.225 (fastmix P = 0.3 of
   0.75); loguniform [3.5, 20] 0.525 (3 equal log bins).

```
TWTM s1 / s2 / s3                     roll bank            pitch bank           T bank
twin bits per neuron (of 24)          6.94 / 7.05 / 7.45   6.63 / 7.30 / 6.64   3.66 / 3.95 / 3.80
  = share of address bits             0.29 / 0.29 / 0.31   0.28 / 0.30 / 0.28   0.15 / 0.16 / 0.16
inner bits per neuron (gyro + att)    3.16 / 3.20 / 2.98   3.17 / 2.94 / 3.50   -
neurons holding >= 1 twin bit         100 % (all seeds)    100 %                97-100 %
twin informative, HOLD samples        0.000 (all seeds)    0.000 (all seeds)    0.196 / 0.504 / 0.401
twin informative, T=3.75 samples      0.69 / 0.58 / 0.59   0.37 / 0.47 / 0.36   0.45 / 0.42 / 0.38
twin informative, training mix        0.177 / 0.144 / 0.136  0.088 / 0.150 / 0.087  0.329 / 0.382 / 0.373
```

- In hover the roll and pitch twins are constant on every sample, yet they hold ~29 % of every attitude neuron's address
  bits. That is the dilution: the inner damping rows get ~3.1 bits per neuron, against 20 x 2 / 9 = 4.4 expected before OT
  (9 base rows in the family instead of 13).
- **Rule (stated before any CTRL-150 run):** give a bank's twin rows the share of its address bits that matches the share of
  training-mix samples on which they carry information: F_b = (informative share) / (twin share of address bits), pooled
  over the two attitude banks (roll and pitch are the same axis class; their per-axis differences here are seed spread),
  taken at the worst (largest) seed, rounded UP to a multiple of 1/8 (toward keeping twins, the T=3.5 side), capped at 1.
  - Attitude banks, per seed: 0.469 / 0.492 / 0.380 -> max 0.492 -> **F = 0.5**.
  - T bank: 0.36 / 0.16 = 2.3 > 1 -> **F_T = 1** (the vz twin is informative on 20-50 % of hover samples; closing it
    would touch altitude hold, the WNN's advantage over MPCOF).
  - Y bank: its family has no twin row (its twin bits are cross bits only, 1.1/24) -> untouched, F_Y = 1.
- **Expected effect on the maps** (the flag-on test, TWTM s1 spec, init): closed roll neurons 2.69 -> 3.81 inner bits,
  closed pitch neurons 3.16 -> 4.00; the open half keeps its twin bits exactly (same draws).
- **Disclosed difference from the approved wording.** Luiz's wording is "each axis bank"; the rule gives F = 1 for T and Y,
  so the flown value is `R=0.5,P=0.5`. The literal every-bank variant is the one-token value `0.5` (it also closes the vz
  twin in half the T bank). Luiz picks at freeze; the default here is `R=0.5,P=0.5`.

## The parent rule (DECLARED; frozen with this prereg, before any CTRL-149 result exists)

A2 is queued after A1 (CTRL-149, `trpl2h5otb10twtmc` = TWTMC). Which parent it flies on is decided mechanically after
Luiz rules on CTRL-149, by

    python -m wnn.control_bench.scoring.conditional_parent l2bnmp_mocap_trpl2h5otb10twtmc \
        --base l2bnmp_mocap_trpl2h5otb10twtm --ruling adopted|not-adopted --seeds 1,2,3

on the standard TEST caches (mocap, 35 CF2.1 units x 100 eps; hold all-in `<k>_s<N>__all+pos-mocap-087307d6__10s`, track
all-in `<k>_s<N>__track_all+pos-mocap-087307d6_fig8_T3.5`), Δ = TWTMC − TWTM on the same seed:

- **M1** hold all-in 10 s steady: mean Δ < 0 AND Δ < 0 on at least 2 of the 3 seeds (A1's own hold prediction).
- **M2** track all-in T=3.5 success: mean Δ >= −1.0 point (A1's guarded component).

| CTRL-149 ruling | M1 and M2 | variant | spec | arm (registry) | paired vs (the adoption read) |
|---|---|---|---|---|---|
| adopted | (not read) | **STACK** | `ctrl150_stack.toml` | TWTMC + `--rf-twin-share R=0.5,P=0.5` (`..twtmcs`) | TWTMC sN |
| not-adopted | both hold | **COMBINE** ("ambiguous") | `ctrl150_combine.toml` | TWTM + `--dense-inner-cuts gyro_xy=0.026:0.08:0.25:0.8,tilt=0.2:0.45:1.2` + `--rf-twin-share R=0.5,P=0.5` (`..twtmcs`) | TWTM sN |
| not-adopted | otherwise | **ALONE** (A1 refuted on hold, or bought it with T=3.5) | `ctrl150.toml` | TWTM + `--rf-twin-share R=0.5,P=0.5` (`..twtms`) | TWTM sN |

- A pending ruling (e.g. "n=5 first") is not an input: CTRL-150 waits for adopted / not-adopted.
- A missing cache means NO LAUNCH.
- STACK and COMBINE train the same argv (TWTMC = TWTM + the A1 flag). They differ only in the comparator and the lineage
  (STACK's parent flew on ABI 94). In COMBINE, A2's own increment is reported vs TWTMC sN on the same seeds, labelled as
  secondary; the adoption read is vs TWTM.
- STACK launch prerequisite: a snapshot of the tree TWTMC flew at `/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/src_twtmc/src`
  (the C149Q START commit), for the lineage gate's ref_src.

## Setup

n=3, seeds s1..s3, seed-major, each run paired with its parent sN. `--num-eval-folds 5`, no memory stage (as the base).
Lineage determinism gate before the first run (`--gate`, flag off: ABI 96 + this tree reproduces the parent's ABI + tree on
s1). Scoring stages as CTRL-148/149: `track:all, track:nom, allin, allin_pos, probe, sat, sat_pair, satobs, hold_trace`,
mocap, periods 15 / 5.5 / 3.5.

## Hypothesis

The CTRL-132 outer twins diluted the attitude neurons' address bits: inner damping rows got 3.1 instead of ~4.4 bits per
neuron while the twins they lost them to are constant in hover. That roughly doubled the 1.5-3 Hz roll limit cycle (the
1-10 Hz steady tilt term went 0.41 TRPL2H5O -> 0.89 OTB10 -> 1.14 TWTM on the same TEST units and episodes). Closing the
twins to half of each attitude bank restores the pre-OT sampling odds on that half, while the open half keeps the range
T=3.5 needs.

## Prediction (n=3, paired vs the variant's parent sN)

1. **Mechanism, report-only.** The steady-window (t >= 8 s) 1-10 Hz tilt-deviation rms falls on 3/3 seeds, toward the
   O level (~0.4 deg; TWTM 1.14 on TEST units 99990101 + 99990118, eps 0-15), measured with the diagnosis decomposition
   (`/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/data/ctrl149/gap_hold_scripts`, the same pre-named units and episodes).
   The roll / pitch amplitude ratio and the 1-5 Hz share of steady power drop.
2. **Hold, all-in mocap, 35 TEST units x 100 eps.** steady and err down on 3/3 seeds (TWTM: steady 0.738 / 1.211 / 1.209,
   err 1.053 / 1.468 / 1.509). Stable not worse.
3. **Track (figure-8, all + nom, T=15 / 5.5 / 3.5).** T=15 / 5.5 held; T=3.5 success and RMSExy not worse beyond seed noise.
   The CTRL-121 / 128 / 137 bar applies: a T=3.5 loss decides against adopting.
4. **Address check (genome, report-only).** On the flown winners the closed attitude neurons hold 0 twin bits and their
   mean inner bits rise (twin_stats.py genome part on the new arm).

**Adopt** = consistently better in the expected direction across the seeds, no magnitude bar, judged by Luiz on the whole
vector: the hold all-in + mocap table and the track table, all + nom, T=15 / 5.5 / 3.5. n=3 first; n=5 only if ambiguous.

**Would refute the hypothesis:** the 1-10 Hz term does not fall (or falls on fewer than 2/3 seeds) while prediction 4
shows the inner sampling share per closed neuron did rise. The limit cycle is then not sampling dilution; what is left is
selection (A3) or a loop-gain property of the learned table.

## Tests (done on the branch, before this freeze)

- `cargo test -p ram_controller --lib --no-default-features`: **771 passed, 0 failed** (35 ignored, pre-existing), every
  CPU/GPU parity sweep included. New in `receptive_fields.rs`: twin share off = the old projection draw for draw (four
  off forms), closed ranks twin-free and open ranks = the off projection, per-bank independence, fixed point and
  determinism, count rounding (ceil, 0.5 x 64 = 32), refusals.
- `tests/controller_ctrl150_twin_share.py` on the flown TWTM s1 recipe: **flag OFF across trees AND wheels**, CTRL-149 tree
  on the ABI-94 wheel vs this tree on the ABI-96 wheel: 301 parsed arguments, 68 spec fields, the rf token and the output
  maps of init + 36 GA operators (mutate NEURONS / CONNECTIONS / BITS / CLUSTER, crossover, crossover_average; 256 neurons)
  identical. Flag ON: closed ranks twin-free after every operator, open ranks and banks T/Y = the flag-off maps at init,
  counts and widths unchanged. Parse, refusals, registry key, adapter refusal.
- `tests/control_bench_conditional_parent_test.py`: STACK / COMBINE / ALONE / NO LAUNCH on synthetic caches.
- Regression: `controller_receptive_fields`, `controller_wnn11_fsn`, `controller_ctrl45_head_parity`,
  `control_bench_driver_test` pass on this tree + the ABI-96 site.

## Launch notes (for whoever launches; NOT launched by the author)

- Not before CTRL-148's queue and CTRL-149 (A1) are done and A1 is ruled. One controller run at a time, never next to a
  second heavy runner; IDS 7752 is never stopped or paused.
- Order: evaluate the parent rule -> `WNN_CTRL_SITE=.../site96_ctrl150 python -m wnn.control_bench.experiment <spec>
  --dry-run` -> `--gate` -> freeze (if not yet) -> live.
- Never install the ABI-96 wheel into the shared venv. It merges into main with an ABI renumber only at a deploy, like
  every other private-site ABI.

## Amendment 1 — n=5 (Luiz 14/12/2026 ~21:05 EST, after the n=3 read; before any s4/s5 data)

Luiz, on the n=3 read: TWTMS is **PROVISIONALLY ADOPTED**, with an n=5 extension before it becomes the base.

**Extension:** TWTM s4/s5 already flew on ABI 99 in C149X (CTRL-149 Amendment 1), so only TWTMS flies s4 and s5.
- Each run is built from the flown TWTM s1 recipe with `--base-seed 31337000+s` (`[parent] seed = 1`) plus the arm flag
  `--rf-twin-share R=0.5,P=0.5`, exactly as CTRL-152 Amendment 1 built TWTMW2 s4/s5.
- Same flag, same ABI 99 (site `/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site99`), same lineage verdict as C150Q / C152X
  (control tree e7532bc77, the tree C152X flew from). Spec `experiments/controller/ctrl150_n5.toml`; run lines 'C150X'.
- Queue: right after C152X DONE (scoring included), before CTRL-155 (C155Q).

**Unchanged:** the read and the adopt rule are the same, now on n=5, paired vs TWTM s1..s5, on the whole vector: hold all-in
+ mocap, and track all + nom at T=15 / 5.5 / 3.5. The CTRL-155..158 levers keep TWTM as their parent (Luiz 14/12 ~21:05).

## Outcome (Luiz 15/12/2026 ~09:30 EST): A2 TWTMS NOT ADOPTED at n=5
The n=3 provisional adopt did not hold once s4 and s5 landed (C150X DONE 15/12 05:34 EST). All-in mocap over 35 CF2.1 units,
TWTMS vs TWTM:
- err 1.13 vs 1.53° and steady 0.87 vs 1.29°, but each is better on only 4/5 seeds (s1 is worse on both);
- pos 0.157 vs 0.175 m, better on only 3/5 (s1 and s5 worse); att-fails 1/17500 vs 0;
- figure-8 at T=3.5 s: succ 97.1 vs 98.6 %, RMSExy 0.318 vs 0.275 m, err 10.67 vs 7.84° (s5: 40 track-fails).
That is not consistently better in the expected direction, so TWTM stays the tracking base. Levers 155-159 are built on TWTM,
so the queue is unchanged. The ruling is also recorded on Plane CTRL-150.
