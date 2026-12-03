# CTRL-106 — TR + slow altitude integrator (TRP = TR + `--alt-integral pi`): prereg

**Status: FROZEN (Luiz 03/12/2026 ~03:05 EST: "freeze CTRL-106"; controller ABI 82).** Arm approved by Luiz 03/12/2026 ~02:10 EST.

Driver: `logs/controller/ctrl106/queue_trp.sh`. It has been run DRY only (see "DRY"). A dry run needs EXACTLY
`C106Q_DRY=1`; without it the script arms the queue. A live start refuses unless this file's status line reads
`**Status: FROZEN`, the prereg / driver / scorers are committed and clean, and `ram_controller` + the facade report
the pinned ABI (81).

Base: CTRL-103 (`docs/ctrl103_tr_alt_integral_prereg.md`, FROZEN, its Amendment 1 and its "Read (03/12)"). Everything
below that is not stated is CTRL-103's, unchanged.

Vocabulary (CLAUDE.md):
- TRAIN = DAgger + the GA search folds.
- VAL = stage-select on the 20 VAL units (tuning, never reported).
- TEST = the 35 CF2.1 units 99990101–99990135, read once by `ctrl101/track.py` and `ctrl83/allin.py`.

In-run HEADLINE and gen lines are TRAIN/VAL numbers. They never decide anything.

## Why

CTRL-103 read (03/12, n = 3, TEST) ended in **outcome 4, a trade**:
- TRI (TR + pole3) cut the tracking all-in fails by −82 % at T = 15 (Σ 1312 → 236) and −81 % at T = 5.5
  (Σ 2023 → 378), and every accuracy column improved (P1, P2 pass).
- It paid **21 hold fails** in 10 500 episodes on the 10 s hold all-in under mocap (TR: 0). P3 failed.

`docs/ctrl101_fail_probe_findings.md`, section "CTRL-103 TRI hover fails" (ABI-81 hold trace, gated against the
cached fails):
- Every TRI hold fail starts in the first ~0.3–0.7 s.
- pole3 feeds the student ~3× the raw altitude error (k_e = 3; s2 ep81 at t = 0: raw −0.176 m, fed −0.529).
- The student's collective swings hard (pwm mean 0.53 → 0.90), the altitude overshoots, the motors approach
  saturation and the attitude loses authority: flips (≈ 180°) or near-misses (peak 56–58°, mean just over 5°).
- TR, fed the raw error, flies the SAME episodes at peak attitude 9° and recovers.
- It is not integrator windup: the integral is still small that early.

So the hold cost is the **×3 proportional stiffening**, not the integral.

**pi** (`phased_ga.py --alt-integral` help; `altitude_integrator.rs`) keeps the PD's poles and adds only the integral:
- k_e = 1, k_v = 1 (the PD's proportional and damping are TR's), k_i = ω³/4 (1/8 of the Routh limit), ω = 2.
- The student's input is e_eff = e + (ω/4)·I. At t = 0 (I = 0) it equals TR's raw error exactly, so the early
  transient that flips TRI is fed the same signal as TR.
- The same anti-windup clamp (|I| ≤ INTEGRAL_ACCEL_SHARE·g / k_i) and the nominal-airframe gains as pole3; the same
  model-free check as CTRL-103 (it integrates a MEASURED error; no observer, no disturbance estimate, no MPCOF part).

What TRI's crash cut was made of (crash-time split of the CTRL-103 fail-probe dumps, all cell; launch = crash
t < 2 s, drift = t ≥ 2 s; `fail_probe.py report` SPLIT line, added for this prereg):

| T | arm | s1 launch / drift | s2 | s3 | Σ launch / Σ drift |
|---|---|---|---|---|---|
| 15 | TR | 179 / 285 | 191 / 312 | 65 / 280 | 435 / 877 |
| 15 | TRI | 60 / 55 | 26 / 7 | 20 / 68 | 106 / 130 |
| 5.5 | TR | 351 / 487 | 279 / 407 | 227 / 272 | 857 / 1166 |
| 5.5 | TRI | 114 / 118 | 18 / 10 | 26 / 92 | 158 / 220 |

pole3 cut both kinds. The drift climbs (the slow +0.07–0.14 m/s runaways, 16–47 s on unit 99990127) are the
integral's natural target; the launch climbs (~1.4 s) are what the ×3 proportional catches and what pi gives up.

## Hypothesis

TRP keeps most of TRI's drift-climb fix (crash t ≥ 2 s) while removing pole3's early over-reaction:
1. TRP fails fewer tracking all-in episodes than TR at T = 15 and T = 5.5 (the P1 of CTRL-103), mostly by cutting
   the drift crashes; the launch crashes (< 2 s) may fall less than under TRI, or not at all.
2. Hold fails go back to ~0 (P3 of CTRL-103 = zero).

Risk named before the read: the student's `alt_err` thresholds are fitted on the shaped input, whose range grows with
I; resolution near e = 0 may coarsen (pole3 had the same issue at 3×). This is part of what the hover read measures.

## Arm and lineage

| arm | what it tests | recipe | tag / scorer id |
|---|---|---|---|
| **TRP** | does the slow altitude integrator keep the drift-climb fix without pole3's early collective over-reaction (hold fails back to 0) | the flown a78 `l2bnmp_mocap_tr_full_sN` argv (deduped by `ctrl48/rebuild_argv.py argv`), save paths renamed to `_a82_…_mocap_trp_full_sN`, + `--alt-integral pi` | `C-S2-d_wposx2_a82_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_trp_full_sN` / `l2bnmp_mocap_trp_sN` |
| TR (control, NOT re-flown) | the pairing partner (primary) | flown a78 | `…_a78_…_mocap_tr_full_sN` / `l2bnmp_mocap_tr_sN` |
| TRI (NOT re-flown) | the secondary comparison (what pi gives up vs pole3) | flown a80 (CTRL-103) | `…_a80_…_mocap_tri_full_sN` / `l2bnmp_mocap_tri_sN` |

- Seeds s1–s3 (31337001–003), paired by seed with TR (and TRI). Order s1, s2, s3; one run at a time. The driver
  refuses s4+ (neither TR nor TRI flew them).
- Everything else is TR's, token for token (`--num-eval-folds 5` accumulate, `--val-units 20 --select-tail p99`,
  BINARY E/I pairs, h2 `--steps 2000`, the mocap sensor, the privileged teacher, the TR tracking flags
  `rows:ev+ar` with VAL figure T = 5.5, `--max-cells 1000000000` = no cell cap in force).
- The driver checks the TRP argv resolves like the flown TR sN AND like the flown TRI sN beyond `alt_integral` and
  the save paths (one resolver hash for all three per seed; see "DRY").

### Lineage call

- **Controller ABI as installed at launch: 81** (installed 03/12 01:40 EST, `C103H` line). The a78 TR runs remain the
  pair, by the same logic as CTRL-103 §Lineage:
  - ABI 80 passed the controller determinism gate vs ABI 79 on the TR s1 base (flag-off; `C103I`, 02/12 20:40 EST),
    and ABI 79 was bit-identical to 78 on the TR s1 re-dump (CTRL-103 §Lineage).
  - ABI 81 passed the same gate vs ABI 80 on the TR s1 base (`C103H`, 03/12 01:40 EST; `ctrl103/gate_abi81.compare.log`).
  - ABI 81 changed only the opt-in per-step trace on HOLD scoring; the trainer and the `pi` path are ABI 80's.
- **If the col-34 trace bugfix lands first as ABI 82:** it must pass the same determinism gate vs ABI 81 on the TR s1
  base; then the three a81 tokens (the driver's `ABI=`, the `l2bnmp_mocap_trp` line in `ctrl83/cells.py`, and this
  file's tag) move to a82 in one commit BEFORE the freeze. The tick table pattern (`_a8[0-9]_`) already accepts both.
  The pairing argument is unchanged (flag-off identical by gate).
- TRP vs TRI is a cross-ABI comparison (81 vs 80), flag-on on both sides; it is valid on the same grounds (81 = 80 on
  the training path) and it decides nothing.

## TEST read (report-only, touched once per controller; mocap for every row)

| read | what | command / cache |
|---|---|---|
| 1. Tracking all-in = THE read | 35 × 100 per T ∈ {15, 5.5, 3.5}; cell `all` | `track.py score l2bnmp_mocap_trp_sN --T 15,5.5,3.5 --cell all` (the run's argv carries pi) |
| 2. Nominal tracking | context, does not decide | the same with `--cell nom` |
| 3. Hover = the 10 s hold all-in under mocap | P3 + secondary | `ctrl83/allin.py score l2bnmp_mocap_trp_sN --horizon 10 --pos-sensor mocap` + `allin_pos.py` |
| 4. Mechanism | crash-time split, H1 z split, strong band; all cell, T = 15 and 5.5; TRP sN vs TR sN and vs TRI sN | `ctrl101/fail_probe.py dump/report` (WHEN + SPLIT + H1 + PAIRED) |
| 5. Hold-fail trace | on ANY TRP hold fail: the (up to 3) units carrying them, most first | `ctrl103/hold_trace.py l2bnmp_mocap_trp_sN --unit U` (gated: recomputed verdict == cached fails) |

The reference, crash line, metrics, window, aggregation and units are CTRL-101's, unchanged.

TR's and TRI's values are their existing caches (CTRL-103 prereg tables + "Read (03/12)"). Hover base
(l2bnmp_mocap, err ° / steady ° / pos m / fails): s1 0.693 / 0.519 / 0.221 / 0 · s2 0.760 / 0.537 / 0.195 / 0 ·
s3 0.732 / 0.536 / 0.254 / 0.

### Rivals (context rows, never pairing partners, never deciding)

Re-scored ONCE with `--alt-integral pi` (the integrator changes their altitude law too) and shown beside the
unchanged and the `+pole3` rows:
- `mpcofA`, `pid` (derived-outer diagnostic), `lqi`, and `mpcofB` (rows B / B88 via the ABI-80 fixture, as in
  CTRL-103 Amendment 1): `track.py score <k> --T 15,5.5,3.5 --cell {all,nom} --alt-integral pi`.
- Caches `+ai-pi`; `scripts/ctrl_seed_table.py --experiment track --pos-sensor mocap` already prints them as
  `<row> +pi`.
- Expectation (context): MPCOF's bounded z offset shrinks less than under pole3; RMSExy unchanged.

## Decision rule (to be frozen)

> Pairs are TRP sN vs TR sN, seeds s1–s3, on the TEST read only. The standard is "consistently better in the
> expected direction and not worse elsewhere", read over the whole vector, with no magnitude bar. Flat counts as
> "not better". Succ / stable is floored from fails.
>
> **P — TRP is the better tracking controller** (CTRL-103's P1/P2/P3, verbatim, TRI → TRP). On the tracking all-in,
> at EACH of T = 15 and T = 5.5:
> - (P1, the climb crashes) TRP's total fails over s1–s3 are LOWER than TR's total (T = 15: Σ 1312; T = 5.5:
>   Σ 2023), AND TRP has fewer fails than TR on ≥ 2 of 3 seeds.
> - (P2, not worse) RMSE3, RMSExy, MEDxy and max are each NOT higher than TR's on a majority of seeds (higher on at
>   most 1 of 3). The expected direction is RMSE3 down and RMSExy flat.
> - (P3, not worse on hover fails) on the 10 s hold all-in, TRP's total fails over s1–s3 do not exceed TR's (= 0)
>   by more than 5 % proportional, so zero; AND TRP has more fails than TR on at most 1 seed.
>
> P1, P2 and P3 must all hold.
>
> T = 3.5 is the authority edge; REPORTED for every metric and read through the pairing, it does not decide. A TRP
> fail increase at 3.5 on ≥ 2 seeds is flagged to Luiz in the read (TRI raised it on s1 and s3).
>
> Tracking attitude err / steady are reported and weighed by Luiz, not a mechanical fail (as in CTRL-101 / 103).
>
> **Disclosure on P2** (as CTRL-103): RMSE / MED / max are success-conditioned; the read also reports RMSE3 /
> RMSExy over the episodes BOTH arms survive (paired by unit and episode, from the fail-probe dumps, T = 15 and 5.5).
> It does not decide.
>
> **S — secondary, hover (does not decide adoption as the tracking controller).** On the 10 s hold all-in under mocap:
> - (S1, vs TR: does the hover cost shrink?) "Shrinks" = err lower on ≥ 2 of 3 seeds AND steady lower on ≥ 2 of 3 AND
>   pos not higher on ≥ 2 of 3. "Grows" = err or steady higher on ≥ 2 of 3. Anything else is mixed.
> - (S2, vs l2bnmp_mocap sN: one controller?) CTRL-101's R2 letter: (D) total fails do not exceed the base's (0)
>   by more than 5 %, i.e. zero; (E) more fails than the base on at most 1 seed; (F) err not higher on a majority,
>   steady not higher on a majority, and pos (non-failed episodes) not higher on a majority.
>
> **V — TRP vs TRI (report-only: what pi gives up vs pole3).** Per seed and in total, on the same columns: tracking
> all-in fails / RMSE3 / RMSExy / MEDxy / max at T = 15, 5.5 (3.5 reported), the crash-time split (launch / drift),
> and the hold all-in err / steady / pos / fails. Plus the PAIRED line of `fail_probe.py report --vs TRI` (both fail /
> only TRP / only TRI). V decides nothing; it is the table Luiz reads beside P when choosing between two trades or a
> trade and a pass.
>
> **M — mechanism (report-only).** From the fail-probe dumps (all cell, T = 15 and 5.5), per seed, TRP vs TR:
> - (M1, the drift fix is kept) drift crashes (t ≥ 2 s) are lower than TR's on ≥ 2 of 3 seeds, AND Σ drift falls by
>   at least half of TRI's Σ drift cut (T = 15: TRP Σ drift ≤ 877 − (877 − 130)/2 = 503; T = 5.5: ≤ 1166 −
>   (1166 − 220)/2 = 693).
> - (M2, the launch kind) launch crashes (t < 2 s) vs TR and vs TRI: reported; the expectation is a smaller cut than
>   TRI's (TRP Σ launch between TRI's and TR's: T = 15 106–435, T = 5.5 158–857). No pass/fail.
> - (M3, CTRL-103's M1–M3) strong-unit crashes (mean asym ≥ 1.05) fall; the z-dominated share of the windowed crashes
>   falls; the survivors' strong-band z RMS falls.
> - (M4, the hold transient) on any TRP hold fail, `hold_trace.py`: whether the fail is again an early (< 1 s)
>   collective overshoot → flip / near-miss (then the over-reaction is not pole3-only), or something else.
>
> "Consistent" = M1 at T = 15 (seed count AND Σ bar) and hold fails = 0.
>
> **Outcomes.**
> 1. **P passes, M consistent:** TRP replaces TR as the tracking controller. Claim: a slow altitude integrator removes
>    the drift-climb runaways without a hover-fail cost; pole3's hold fails were its proportional stiffening. The hover
>    base stays l2bnmp_mocap unless S2 passes. TRI stays a closed trade.
> 2. **P passes, M not consistent:** TRP replaces TR by the rule (Luiz confirms). The mechanism claim is NOT made; the
>    read says what moved instead (e.g. the cut came from launch crashes).
> 3. **P passes and S2 passes:** TRP is the candidate for ONE controller (the "tracking winner vs hover winner on
>    hover" question). Luiz decides; an n = 5 extension is his call (it needs TR s4/s5 first).
> 4. **P1 passes but P2 or P3 fails:** a trade, like TRI. Not adopted mechanically; Luiz reads TRP and TRI side by side
>    (V) on the whole vector. If P3 is the miss, M4 says whether the hold fails share TRI's early-transient mechanism.
> 5. **P1 fails:** pi as built is not enough. The read states which crash kind survived (SPLIT vs TR and TRI) and
>    whether the drift crashes fell at all:
>    - drift fell (M1 seed count) but the total did not → the launch crashes dominate; TRI remains the trade on the
>      table, and the gap between pi and pole3 is the launch transient (hand to flight-dynamics if a model-free lever
>      for the launch is wanted);
>    - drift did not fall → check that the student reads the shaped `alt_err` (trace column 31) before any claim.
>
> In every case Luiz reads the whole vector and may overrule a hair-thin miss (house practice). Every overrule is
> written into this file next to the numbers. Nominal tracking, the in-run HEADLINE / gen lines and every VAL number
> never decide anything.

## Stop / extend

- One run at a time, nice 5, idle-gated (`pgrep … phased_g[a]`); refuses to arm while the C103Q driver is alive.
- The controller yields to the IDS worker: it waits for ≥ 13 GB available (TRI peak RSS 12.06 / 8.54 / 9.05 GB,
  TR 6.75 / 8.17 / 7.23 GB).
- No automatic stop on results. Luiz reads at n = 3.
- Stop files in `logs/controller/ctrl106/`: `stop` (stop before the next run), `stop_after_s<N>`.
- Attempt-3 rule: a run that fails 3 times for the same reason is DEFERRED; a new, fixable failure is fixed first.
- The live driver runs from the main checkout (`/Users/lacg/wnn`); branch `ctrl106-trp` must be merged there first
  (cells.py mapping, the fail_probe SPLIT line, the driver).

## Leakage notes

As CTRL-103:
- TEST units are disjoint from TRAIN and VAL (`val_units.checked_val_unit_seeds`).
- Thresholds are the run's own TRAIN-seed calibration, refitted on the shaped `alt_err`.
- The student's integrator reads the MEASURED altitude (ABI 80 two-integrator trainer); only the privileged training
  teacher sees the truth.
- The TR / TRI / l2bnmp_mocap rows and the rival `+pi` rows are pairing partners or context; none is tuned on TEST.
- The TRI crash-time split above was computed from TEST dumps that CTRL-103 already read; it sets the M1 bar and does
  not tune TRP (no TRP hyper-parameter is chosen from it: pi is the code's fixed setting).

## Compute (estimate; the END lines measure it)

| item | estimate |
|---|---|
| Training | 3 × ~1.0–1.25 h (TR walls 77.3 / 71.8 / 63.8 min, TRI 73.5 / 49.1 / 58.9 min; driver budgets 1.25 h each) ≈ **3.1–3.75 h** |
| Post-END scoring per seed, background, nice 15, shared score lock `/tmp/c101q_score.lock` | tracking all ~4–8 min + nom ~4–8 min + hold ~1.5 min + 2 fail-probe dumps ~4–7 min (TRI's C103Q lines: 22–27 min per seed) + hold traces ~3–4 min per unit with fails (0 expected; ≤ 3 units) ≈ **25–40 min**, overlapping the next run |
| At arm | rival `+pi` rows mpcofA / pid / lqi / mpcofB × {all, nom} × 3 T (~1.5–2 min each → ~15 min); the TR / TRI SPLIT reports from cached dumps (seconds) |

**Wall ≈ 4–4.5 h from "go" to the n = 3 read.** RAM: one controller run (peak ≤ ~12 GB) beside the IDS worker; it
waits for 13 GB available.

## DRY (03/12/2026 ~03:00 EST, ABI 81 installed; `C106Q_DRY=1 C106Q_CODE=<the ctrl106-trp worktree>`, log `logs/controller/ctrl106/dry.log`, rc 0, at commit 0bc318a8)

All 3 argv validated against the flown TR sN AND the flown TRI sN:
- Token diff vs TR −2 / +4: the two save paths, plus `--alt-integral pi`.
- Resolver hash, excluding `alt_integral` and the save paths, equal for TRP, TR and TRI per seed: s1
  `451aec9ff7da34c6`, s2 `d3cf3cf059cbd0f2`, s3 `b7c8556e4c6a2367` (the CTRL-103 hashes).
- `ALT pi | PSK ok` (the ABI-80 trainer accepts the integrator with the mocap sensor); same tracking token
  `rows:ev+ar`, tilt 40, HOLD-REF zero, ctbr, AR 10, 5 folds, 35 units, val 20 p99, the privileged teacher, `MOCAP=1`.
- TR + TRI tracking / hold caches, their fail-probe dumps and the hover-base caches are present; `cells.py` maps
  `l2bnmp_mocap_trp_sN` → the a82 tag. ABI installed `82 82`.
- `DRY OK (C106Q): 3 runs validated …, ~3.75 h of training; caches present (tag +pos-mocap-087307d6)`.
- The two DRY warnings (each would abort a live run): not FROZEN; code root is the worktree (branch not yet merged
  into the main checkout). No uncommitted-edit warning.

## Frozen before TEST (at freeze)

- The CTRL-101 reference, crash line, metrics, window, aggregation, units and episodes; mocap for every row.
- The TRP argv (TR sN + `--alt-integral pi`) and the resolver hashes above.
- The decision rule above (P, S, V, M, outcomes).
- The blob hashes of the driver and scorers, taken at the freezing commit:
  - `logs/controller/ctrl106/queue_trp.sh`
  - `logs/controller/ctrl101/track.py`, `logs/controller/ctrl101/fail_probe.py`
  - `logs/controller/ctrl103/hold_trace.py`
  - `logs/controller/ctrl83/cells.py`, `allin.py`, `allin_pos.py`
  - `scripts/ctrl_seed_table.py`

## Open at READY (for Luiz)

1. **Freeze** (the status line). The driver refuses a live start until it reads `**Status: FROZEN`.
2. **ABI 81 vs 82**: if the col-34 hold-trace fix is to land first, it goes in (with its gate) before the freeze and
   the a81 tokens move to a82 (see §Lineage); otherwise TRP flies on 81.
3. **The M1 "most" bar** (half of TRI's Σ drift cut) is a report-only definition for the mechanism claim; it does not
   enter P.

## Read (03/12/2026 ~07:00 EST, n = 3, TEST, mocap; C106Q DONE 06:49 EST)

Sources: `logs/controller/ctrl48/runs.log` (C106Q TRACK / ALLIN / PROBE lines), `scripts/ctrl_tick_table.sh --pos-sensor
mocap`, fail-probe dumps `logs/controller/ctrl101/data/failprobe/l2bnmp_mocap_{tr,tri,trp}_s{1,2,3}__all_T{15,5.5}.json`.

**Tracking all-in fails (/3500), s1 | s2 | s3 | Σ**
```
T = 15  : TRP 306 | 137 | 170 | 613    TR 464 | 503 | 345 | 1312    TRI 115 | 33 | 88 | 236
T = 5.5 : TRP 300 | 326 | 195 | 821    TR 838 | 686 | 499 | 2023    TRI 232 | 28 | 118 | 378
T = 3.5 : TRP 3496 | 3219 | 3242       TR 2541 | 3499 | 2404         TRI 3496 | 3470 | 3413
```
**P1 PASS** (both T: Σ lower, fewer fails 3/3 seeds).

**P2 (success-conditioned, TRP vs TR per seed; "higher" count)**
```
T = 15  RMSE3   .140/.115/.112 vs .188/.150/.172  higher 0/3
        RMSExy  .116/.101/.089 vs .120/.077/.112  higher 1/3 (s2)
        MEDxy   .102/.089/.079 vs .108/.067/.098  higher 1/3 (s2)
        max     .371/.364/.353 vs .371/.377/.362  higher 0/3 (s1 equal)
T = 5.5 RMSE3   .192/.197/.172 vs .239/.234/.224  higher 0/3
        RMSExy  .161/.174/.148 vs .157/.177/.154  higher 1/3 (s1)
        MEDxy   .143/.160/.130 vs .135/.156/.136  higher 2/3 (s1 +.008, s2 +.004)  <- MISS
        max     .410/.399/.394 vs .424/.424/.421  higher 0/3
```
**P2 FAILS on one cell: MEDxy at T = 5.5, higher on 2 of 3 seeds by +0.008 / +0.004 m.**
Disclosure (does not decide): over the episodes BOTH arms survive (paired by unit + episode, n 2660 / 2810 / 2989),
MEDxy at T = 5.5 is TR .133/.154/.134 vs TRP .139/.156/.126 — still higher on s1, s2 (+.006 / +.002 m), so the miss is
not a survivor-selection artifact; RMSE3 stays lower on every seed at both T (paired).

**P3 PASS**: hold all-in 10 s fails 0 | 0 | 0 (TR 0 | 0 | 0).

**Outcome (mechanical): 4 — P1 passes, P2 misses (MEDxy T = 5.5, hair-thin), P3 passes → a trade, Luiz reads the whole
vector.** If Luiz overrules the P2 miss, M is consistent (below) → outcome 1.

T = 3.5 flag (rule): TRP fails MORE than TR on 2 seeds (s1 3496 vs 2541, s3 3242 vs 2404), as TRI did.

Tracking attitude (Luiz weighs): T = 15 err 1.393/1.183/1.262 vs TR 1.350/1.173/1.209 (higher 3/3, ≤ +0.05°); steady
1.552/1.297/1.378 vs 1.422/1.386/1.340 (higher 2/3). T = 5.5 err 3.244/2.935/3.133 vs 3.419/3.780/2.948 (lower 2/3).

**S1 (hover vs TR): GROWS** — err 0.996/1.063/1.053 vs 0.97/0.97/1.13 (higher 2/3); steady 0.860/0.958/1.025 vs
0.86/0.83/1.21; pos 0.198/0.192/0.172 vs 0.243/0.294/0.235 (lower 3/3). **S2 (vs l2bnmp_mocap): FAILS** (F: err
μ1.037 vs base μ0.728). Hover base stays l2bnmp_mocap.

**M (TRP vs TR, crash split from the dumps; TR split recomputed from its dumps = the prereg's Σ 435/877, 857/1166)**
```
            launch (t<2s) s1|s2|s3  Σ     drift (t>=2s) s1|s2|s3  Σ
T=15  TRP   54 | 59 | 43        156       252 | 78 | 127       457   (bar ≤ 503)
      TR   179 | 191 | 65       435       285 | 312 | 280      877
      TRI                       106                            130
T=5.5 TRP   35 | 141 | 47       223       265 | 185 | 148      598   (bar ≤ 693)
      TR   351 | 279 | 227      857       487 | 407 | 272     1166
      TRI                       158                            220
```
M1 PASS at both T (drift lower 3/3, Σ under the half-of-TRI bar); M2 launch Σ between TRI and TR at both T, as
expected. M4: no TRP hold fails, nothing to trace. **M consistent.**

**V (TRP vs TRI)**: tracking fails T = 15 613 vs 236, T = 5.5 821 vs 378; paired "only TRP / only TRI" T = 15 204/13,
117/13, 93/11; T = 5.5 138/70, 311/13, 106/29. Hold: fails 0 vs 21; err μ1.037 vs 1.159; steady 0.948 vs 1.022; pos
0.187 vs 0.186. pi keeps the hover clean and roughly half of pole3's drift fix; pole3 removes ~2.6x more tracking
crashes at the price of 21 hold fails.

Decision: Luiz (pending).

## Amendment 1 — n=5 extension (Luiz 03/12)

Luiz 03/12/2026 ~08:05 EST: "let's do a n=5 for TR, TRI and TRP". This authorizes seeds **s4 and s5** (base seeds
31337004, 31337005) for all three tracking controllers. Nothing else changes: same recipe, same TEST read, same
decision rules.

**Seeds and order.** Six runs, seed-major: TR s4, TRI s4, TRP s4, TR s5, TRI s5, TRP s5. One run at a time.

**Recipes.** Each recipe is derived mechanically from a flown argv:
- TR sN = the flown a75 `l2bnmp_mocap_full_sN` hover base (CTRL-100 flew s1–s5) + the CTRL-101 TR tracking flags.
  This is the same derivation as `ctrl101/queue_track.sh`.
- TRI sN = the TR sN argv as flown by this queue + `--alt-integral pole3`.
- TRP sN = the TR sN argv as flown by this queue + `--alt-integral pi`.

TRI sN and TRP sN start only after TR sN has ENDED rc=0. If TR sN does not end rc=0, TRI sN and TRP sN are skipped
and logged. Before each TRI or TRP run, the driver checks that the flown TR sN argv equals the argv it built.

The DRY proves the derivation. The same code reproduces the flown TR s1–s3 (a78), TRI s1–s3 (a80) and TRP s1–s3
(a82) argv token for token, save-path tags aside (`logs/controller/ctrl106/dry_n5.log`).

**Lineage (a82).** All six new runs fly on controller ABI 82 and carry the `_a82_` tag, for example
`C-S2-d_wposx2_a82_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_tr_full_s4`.
- **TR s4–s5 are a82; TR s1–s3 are a78.**
- **TRI s4–s5 are a82; TRI s1–s3 are a80.**
- TRP is a82 at every seed.

ABIs 79, 80, 81 and 82 each passed the flag-off determinism gate against their predecessor on the TR s1 base: 79 = 78
on the TR s1 re-dump, then 80 vs 79 (`C103I`), 81 vs 80 (`C103H`) and 82 vs 81 (`ctrl103/gate_abi82.compare.log`).
So a82 is flag-off identical to a78 and a80 on the training path, and the s4–s5 runs pool with s1–s3 as one arm
each. `ctrl83/cells.py` maps `l2bnmp_mocap_tr_s4/s5` and `l2bnmp_mocap_tri_s4/s5` to the a82 tags
(`EXTRA_WNN_SEED`). The tick table accepts `_a(78|82)_` for TR and `_a(80|82)_` for TRI, over seeds 1–5.

**Driver.** `logs/controller/ctrl106/queue_n5.sh` writes 'N5Q' lines to `ctrl48/runs.log` and is cloned from
`queue_trp.sh`. The s1–s3 drivers are unchanged and still refuse s4/s5. The n=5 driver keeps the same guards:
- resolver-hash checks (TR vs the hover base beyond the tracking keys; TRI/TRP vs TR sN beyond `alt_integral`);
- the ABI pin (82) and the committed + clean check;
- this amendment must be present;
- stop files `ctrl106/stop_n5` and `stop_n5_after_s<N>`;
- NEED_GB 13, nice 5, and the idle gate.

**Scoring** runs after each END rc=0, in the background under the shared `/tmp/c101q_score.lock`, with mocap
sensing for every row:
- the tracking all-in + nominal at T ∈ {15, 5.5, 3.5};
- the 10 s hold all-in;
- fail-probe dumps at **T ∈ {15, 5.5, 3.5}** (3.5 is new for these seeds: Luiz wants the 3.5 s period studied). The
  reports are: TR alone, TRI vs TR sN, and TRP vs TR sN and vs TRI sN;
- `ctrl103/hold_trace.py` on any hold fail.

At arm, the driver scores T0 = `l2bnmp_mocap` s4/s5 on the figure with clamp 40. These are CTRL-101 R1's pairing
partners, and C101Q scored T0 only for s1–s3.

**Decision rules.** The CTRL-101 (R1/R2), CTRL-103 (P1/P2/P3) and CTRL-106 (P1/P2/P3, M, S1/S2) rules are re-read at
n = 5 **unchanged**. The seed counts translate by the same majority logic:
- "on ≥ 2 of 3 seeds" becomes "on ≥ 3 of 5".
- "higher on at most 1 of 3" (a majority not higher) becomes "higher on at most 2 of 5".
- "more fails on at most 1 seed" becomes "on at most 2 of 5".
- The Σ comparisons sum over s1–s5 on both sides. The fixed TR totals quoted in the rules (Σ 1312 / 2023) are the
  n=3 values. At n=5 the comparison is TR's own Σ over s1–s5.
- The M1 bar ("half of TRI's Σ drift cut") is recomputed over s1–s5.

The n=3 reads above stand as recorded, and the n=5 read is appended as its own section.
