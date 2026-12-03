# CTRL-107 lever 1 — the tracking rows' ladder over their physical range (TRL / TRPL): prereg

**Status: FROZEN (Luiz 03/12/2026 ~15:10 EST: "freeze CTRL-107"; arms TRL, TRPL, TRL2; spec ar=0.1:7,ev=0.01:2; TRL2 adds --track-T-dist fastmix:0.3:3.5:4.5).** Lever approved by Luiz 03/12/2026 ~09:40 EST: "lever 1
first ... then 1+2 together ... fly it as a TR arm and a TRP arm paired by seed — agreed, please proceed".

Driver: `logs/controller/ctrl107/queue_trl.sh` ('C107Q' lines in `logs/controller/ctrl48/runs.log`). It has been run DRY
only (see "DRY"). A dry run needs EXACTLY `C107Q_DRY=1`; without it the script arms the queue. A live start refuses
unless:
- this file's status line reads `**Status: FROZEN`, and this file names `--track-input-range ar=0.1:7,ev=0.01:2` (the
  spec the driver flies);
- the prereg, the driver and the scorers are committed and clean;
- `ram_controller` and the facade both report ABI 82 (pre-install) or 83, and this file names
  `--track-T-dist fastmix:0.3:3.5:4.5` (Amendment TRL2).

After arming, it waits for `N5Q DONE`, then for the C107I install's outcome (Amendment TRL2: ABI 83, or fallback (a) on
82), then runs the flag-off determinism gate (below) before its first run.

Base: CTRL-101 / 103 / 106 (`docs/ctrl106_tr_alt_integral_pi_prereg.md`, FROZEN, with its Amendment 1, the n=5
extension). Everything not stated here is theirs, unchanged. The diagnosis is in `docs/ctrl107_t35_investigation.md`
(commit 7c1c17ab).

Vocabulary (CLAUDE.md):
- TRAIN = DAgger + the GA search folds.
- VAL = stage-select on the 20 VAL units (tuning, never reported).
- TEST = the 35 CF2.1 units 99990101–99990135, read once by `ctrl101/track.py` and `ctrl83/allin.py`.

In-run HEADLINE and gen lines are TRAIN/VAL numbers. They never decide anything.

## Why

The investigation's cause 1: the tracking rows take the quantile ladder fitted on the training mix (25 % hold, log-uniform
T on [3.5, 20]). On TR s1 the cuts are:

| row | TR s1 cuts (train-seed fit) |
|---|---|
| ar_x (m/s²) | −0.784 −0.295 −0.084 0 0 0.100 0.364 0.907 |
| ar_y (m/s²) | −0.943 −0.361 −0.098 0 0 0.103 0.365 0.857 |
| ev_x (m/s) | −0.125 −0.072 −0.034 −0.007 0.018 0.050 0.085 0.131 |
| ev_y (m/s) | −0.133 −0.082 −0.041 −0.006 0.024 0.055 0.090 0.135 |

On the T = 3.5 s TEST figure (`sat_probe.py`, TR s1, all cell; ar over the 14 000-step metric window, ev on unit 99990101
× 32 episodes, true velocity):
- ar_x: 83.1 % of samples past the outer cut (|a| p95 3.21 m/s²);
- ar_y: 91.1 % past (|a| p95 6.43 m/s²);
- ev_x: 79.5 % past (|ev| p95 0.55 m/s);
- ev_y: 76.8 % past (|ev| p95 1.14 m/s).

So the student reads 1 m/s² and 6 m/s² of demanded acceleration as one address and cannot scale its tilt with the demand.
T = 3.5 success is 0–31 % (TR fails s1–s3 2541 | 3499 | 2404 of 3500; TRP 3496 | 3219 | 3242). B88 MPCOF tuned flies
99.3 % on the same units. The privileged training teacher flies T = 3.5 at 99.9 % (3 / 3500 fails; investigation H2,
commit fe49c562), so the gap is the student, not its label.

## The lever (`--track-input-range`, Python-only)

**Where the calibration lives.** The thermometer ladder is fitted in Python: `evaluator._thresholds_from_samples`,
reached from `fit_calibration` through `ThresholdCalibration` (`calibration_from_args`). That is the one fit point
for every site: GRID, NEURONS, MEMORY, every held-out, stage-select, and the TEST scorers (`track.py`, `score_cell.py`
re-fit through `phased_ga._test_thresholds` from the run's own argv). The ladder crosses PyO3 only as the flat threshold
list. So the lever is Python-only:
- `src/wnn/control/track_input_range.py` (`TrackInputRange`);
- the `track_range` field on `ThresholdCalibration`;
- one branch in `_thresholds_from_samples`;
- the CLI flag in `tracking.add_track_args`, with its refusal in `resolve_track_args`.

**No ABI bump, no wheel install.** The runs fly on the installed controller ABI 82.

**The ladder.** For a row group with inner resolution C and physical bound B, the h = bpf/2 = 4 cut magnitudes are
log-uniform:

  m_k = C · r^k,  k = 0 … h−1,  r = (B/C)^(1/h),

mirrored to ±m_k. An even ladder spends no cut on 0, so the dead band is ±C.

| group | spec | cuts per side | r |
|---|---|---|---|
| ar_x, ar_y | `ar=0.1:7` | 0.100, 0.289, 0.837, 2.42 m/s² | 2.89 |
| ev_x, ev_y | `ev=0.01:2` | 0.0100, 0.0376, 0.141, 0.532 m/s | 3.76 |

THE FLAG: **`--track-input-range ar=0.1:7,ev=0.01:2`**

Every other row's thresholds are byte-identical (test below). Flag off, nothing moves.

**Why this spacing.**
- **Equal relative resolution.** Every bin spans the same factor r. The tilt a demand calls for is
  θ = atan(a/g) ≈ a/g, so a 10 % error in a costs the same 10 % of tilt at 0.3 and at 3 m/s². This is the log
  (μ-law-like) compander. It is the natural spacing for a quantity whose consequence scales with its size.
- **B is the overload point, the top of the last bin.** The outermost bin [B/r, B] has the same log width as the
  others, so no cut is spent where nothing ever crosses. A cut AT B = 7 would never fire: the reference peaks at
  6.85 m/s².
- **B from physics, not from TEST.**
  - ar: B = 7 m/s², the peak of the figure-8 reference at the shortest TRAINING period T_lo = 3.5 s (6.85 m/s²,
    investigation H1). This is a property of the task definition.
  - ev: B = 2 m/s, the range Luiz named. The peak v_ref at 3.5 is 2.54 m/s.
- **Today's inner resolution is kept.**
  - C is TR s1's innermost |cut| (train-seed fit), rounded to one significant figure: ar 0.084–0.103 → 0.1;
    ev 0.006–0.024 → 0.01.
  - ar: today's per-side magnitudes ≈ 0.10 / 0.36 / 0.88 become 0.10 / 0.29 / 0.84, plus the new 2.42. The cut lost is
    the duplicated 0: 25 % hold episodes pin ar ≡ 0, so the quantile fit puts two cuts at exactly 0.
  - ev: ≈ 0.014 / 0.045 / 0.082 / 0.13 become 0.010 / 0.038 / 0.141 / 0.53. One cut in 0.05–0.13 m/s gives way to
    0.53. Hold-scale velocity resolution stays available in the v_x / v_y rows, which are unchanged.
- **The same rule for both groups and every seed.** It is fixed (seed-independent), as the block-10 dense ladders are.

**The trade, stated before the read.** Four magnitudes per side cannot resolve 0.1 → 7 finely. On the reference
(controller-independent, ar_x + ar_y pooled), the fraction past the outer cut is:

| spec | cuts per side | T = 5.5 | T = 3.5 |
|---|---|---|---|
| today (TR s1 quantile) | 0.10 / 0.36 / 0.88 | 66.3 % | 87.1 % |
| **`ar=0.1:7` (proposed)** | 0.10 / 0.29 / 0.84 / 2.42 | **12.2 %** | **60.7 %** |
| `ar=0.3:7` | 0.30 / 0.66 / 1.45 / 3.19 | 0.0 % | 38.5 % |
| `ar=0.1:17` | 0.10 / 0.36 / 1.30 / 4.71 | 0.0 % | 23.9 % |

Per row at T = 3.5 under the proposal: ar_x 45.9 %, ar_y 75.4 % past ±2.42. The proposal resolves the whole T = 5.5 demand and
the 0.9 → 2.4 m/s² band at T = 3.5, which today is one saturated code. The 2.4–6.4 band stays one bin.

The two alternatives move cuts into the fast band:
- `ar=0.3:7` gives up today's 0.1 hold-scale cut.
- `ar=0.1:17` keeps today's own 0.1 / 0.36 and continues its ratio (3.6) outward, so its overload point lies past the
  physical range. Its top bin [4.7, ∞) holds only ~2–3 % of the training steps: |a_ref| > 5 m/s² is 2.06 % of
  them (investigation cause 2). Under lever 1 alone, its cells would be nearly untrained.

The proposal keeps every bin populated by today's training mix. Lever 2 is what fills the fast band (see "Next").
This is Luiz's call at the freeze ("Open at READY" 2). Changing the spec is an edit to this file and to the driver's
`RANGE`, with no code change.

## Hypothesis

With the tracking rows resolving the demand, the student can scale its tilt with a_ref. Then:
1. T = 3.5 tracking fails fall vs the same recipe without the flag, for both the TR and the TRP lineage.
2. T = 5.5 improves or is flat: 12 % of its ar samples stay past the outer cut, versus 66 % today.
3. T = 15 and the 10 s hold are unchanged in expectation. Their ar lies within ±0.35 m/s², where the inner cuts are
   ~today's.

Risks named before the read:
- ev loses one cut in 0.05–0.13 m/s, which is where the slow figures and the hold live. If T = 15 or hold get worse,
  that cut is the first suspect.
- The 2.4–6.4 m/s² band is still one code. If T = 3.5 does not move, the next step is lever 2 (coverage), not a finer
  ladder alone.

## Arms and lineage

| arm | what it tests | recipe | tag / scorer id |
|---|---|---|---|
| **TRL** | does a tracking-row ladder spanning the physical range cut the T = 3.5 fails (TR lineage) | the FLOWN TR sN argv (`ctrl48/rebuild_argv.py argv` of its .out; a78 s1–s3, a82 s4–s5), save paths renamed to `_a83_…_mocap_trl_full_sN` (`_a82_` under fallback (a), Amendment TRL2), + `--track-input-range ar=0.1:7,ev=0.01:2` | `C-S2-d_wposx2_a83_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_trl_full_sN` / `l2bnmp_mocap_trl_sN` |
| **TRPL** | the same lever on the slow-integrator tracking controller (TRP lineage) | the FLOWN TRP sN argv (a82 s1–s5), save paths renamed to `_a83_…_mocap_trpl_full_sN` (`_a82_` under fallback (a)), + the same flag | `…_a83_…_mocap_trpl_full_sN` / `l2bnmp_mocap_trpl_sN` |
| **TRL2** (Amendment TRL2) | does fast-period training coverage (lever 2) cut the T = 3.5 fails beyond lever 1 | the TRL sN argv + `--track-T-dist fastmix:0.3:3.5:4.5` (= TR sN −2 / +6), save paths `_a83_…_mocap_trl2_full_sN`; ABI 83 only | `…_a83_…_mocap_trl2_full_sN` / `l2bnmp_mocap_trl2_sN` |
| TR (NOT re-flown) | TRL's pairing partner | flown a78 (s1–s3) / a82 (s4–s5, N5Q) | `l2bnmp_mocap_tr_sN` |
| TRP (NOT re-flown) | TRPL's pairing partner | flown a82 (s1–s5; s4–s5 N5Q) | `l2bnmp_mocap_trp_sN` |

- Seeds s1–s5 (31337001–005). **Order, seed-major:** trl:1 trpl:1 trl:2 trpl:2 trl:3 trpl:3 trl:4 trpl:4 trl:5 trpl:5.
  One run at a time.
- TR / TRP s4–s5 are flying now in N5Q (`ctrl106/queue_n5.sh`). The queue waits for `N5Q DONE` before its first run.
  A run whose parent has not ENDED rc=0 is SKIPPED and logged.
- Each argv is its parent's, token for token, −2 / +4: the two save paths, plus `--track-input-range <spec>`.
- The driver checks, per run:
  - the resolver hash with `track_input_range` and the save paths excluded equals the parent's (ctbr dict, every parsed
    argument, every EpisodeConfig field);
  - the calibration token is the parent's + `,track:ar=0.1:7+ev=0.01:2`;
  - TRACK token `rows:ev+ar`, tilt 40, HOLD-REF zero, ALT off (TRL) / pi (TRPL), PSK ok, `MOCAP=1`, 35 units,
    5 folds, val 20 p99, the privileged teacher.

### Lineage call

- **Flag off is identical to today**, tested two ways:
  1. `tests/controller_ctrl107_track_input_range.py`: on the flown TR s1 argv, the fitted thresholds (224), the
     calibration token, the ctbr dict and all 278 pre-existing parsed arguments are EQUAL between the pre-CTRL-107
     tree (7c1c17ab) and this tree, on the same wheel.
  2. **The flag-off determinism gate** (`scripts/ctrl_determinism_gate.sh`, the C103 pattern) on the TR s1 base: the
     7c1c17ab tree vs the HEAD tree twice, same ABI-82 wheel. Gen lines, stage-select, held-out and checkpoint
     fingerprints must be identical. The gate script refuses while any phased_ga runs, so the driver flies it after
     `N5Q DONE` and before TRL s1; a FAIL aborts the queue. Result: logged as `C107Q GATE`; recorded here at the read.
- **ABI.** TR s1–s3 are a78, and a78 → a82 is flag-off identical by the C103I / C103H / ABI-82 gate chain (CTRL-106
  Amendment 1, "Lineage"). TRL s1–s3 at a82 therefore pair with TR a78 as TRP did. TR / TRP s4–s5 and every
  TRL / TRPL run are a82.
- **The pairs differ ONLY by the flag:** the same seed, the same argv, the same wheel lineage.
- **ABI 83 (Amendment TRL2).** The queue re-pins to controller ABI 83 (lever 2, `--track-T-dist`). TRL / TRPL do not set
  `--track-T-dist`, so they run the default `loguniform` = the ABI-82 draw verbatim (7-float kwarg, same six uniforms).
  Flag-off identity 83 = 82 is tested three ways:
  1. `tests/controller_ctrl107_track_T_dist.py`: e6ae0a3b tree on the ABI-82 wheel vs `ctrl107-lever2` on the ABI-83
     wheel. These are all EQUAL: 224 thresholds, calibration token, ctbr, 279 arguments, track kwarg and provenance,
     and a 64-episode `track_fold_tables` fold sha1.
  2. The C107I install gate: the pre-merge main tree on 82 vs the merged tree on 83 ×2 (TR s1 base). It must PASS
     before the queue flies; a FAIL rolls back to 82.
  3. This driver's own lever-1 gate: on 83, its OLD leg runs 7c1c17ab on the ABI-82 wheel (unpacked, shadowing the
     installed 83), and NEW1 / NEW2 run HEAD on 83. That covers lever-1 and lever-2 flag-off together.
  The TRL / TRPL tags carry the flown ABI (`_a83_`), and they pair with TR a78 / a82 and TRP a82 by the same
  gate-chain argument as above.

## TEST read (report-only, touched once per controller; mocap for every row)

| read | what | command / cache |
|---|---|---|
| 1. Tracking all-in = THE read | 35 × 100 per T ∈ {15, 5.5, 3.5}; cell `all` | `track.py score l2bnmp_mocap_trl_sN --T 15,5.5,3.5 --cell all` (the run's argv carries the flag, so the scorer re-fits the new ladder) |
| 2. Nominal tracking | context, does not decide | the same with `--cell nom` |
| 3. Hold = the 10 s hold all-in under mocap | S2 | `ctrl83/allin.py score <k> --horizon 10 --pos-sensor mocap` + `allin_pos.py` |
| 4. Mechanism: crash time | `fail_probe.py dump/report` at T ∈ {15, 5.5, 3.5} vs the pair partner (WHEN + SPLIT + H1 + PAIRED); the partner's dump is made first (cached) | |
| 5. Mechanism: saturation | `logs/controller/ctrl107/sat_probe.py <k> --T 3.5 --cell all` for the arm AND its partner | |
| 6. Hold-fail trace | on ANY hold fail, `ctrl103/hold_trace.py` on the (up to 3) units carrying them | |

The reference, crash line, metrics, window, aggregation and units are CTRL-101's, unchanged. TR's and TRP's values are
their existing caches (C101Q / C106Q / N5Q lines).

## Decision rule (to be frozen)

> Two pairs, each read on its own: **TRL sN vs TR sN** and **TRPL sN vs TRP sN**, seeds s1–s5, TEST read only. The
> standard is "consistently better in the expected direction and not worse elsewhere", read over the whole vector, with
> no magnitude bar. Flat counts as "not better". Succ / stable is floored from fails. Majority counts at n = 5:
> "on ≥ 3 of 5" and "higher on at most 2 of 5". Σ is over s1–s5 on both sides.
>
> **P — PRIMARY: T = 3.5 tracking all-in.**
> - (P1) the arm's Σ fails is LOWER than its partner's Σ, AND the arm has fewer fails than its partner on ≥ 3 of 5 seeds.
> - (P2) RMSE3 (success-conditioned) is NOT higher than the partner's on a majority (higher on at most 2 of 5).
>   Survivor rule for a seed: if the arm has survivors and the partner none, the seed is not "higher". If the arm has
>   none and the partner has some, it counts "higher". If neither has survivors, it is a tie.
>
> **S — SECONDARY: not worse elsewhere.**
> - (S1, T = 15 and T = 5.5 tracking all-in, each T):
>   - fails: the arm's Σ fails do not exceed the partner's Σ by more than 5 % proportional, AND the arm has more fails
>     than the partner on at most 2 of 5 seeds;
>   - accuracy: RMSE3, RMSExy, MEDxy and max are each higher on at most 2 of 5 seeds.
> - (S2, the 10 s hold all-in under mocap; fails as CTRL-106 P3):
>   - fails: the arm's Σ fails do not exceed the partner's Σ by more than 5 % proportional (a partner Σ of 0 means zero),
>     AND the arm has more fails than the partner on at most 2 of 5 seeds;
>   - err, steady and pos (non-failed) are each higher on at most 2 of 5 seeds.
>
> **M — MECHANISM (report-only, decides nothing), arm vs partner per seed.**
> - (M1, saturation) the fraction of ar_x / ar_y samples past the outer cut at T = 3.5 (reference window), and of
>   ev_x / ev_y (unit 99990101 × 32 episodes, true velocity). Expected: ar ~87 % → ~61 %; ev well down.
> - (M2, crash time) at T = 3.5, the split launch (t < 2 s) / drift (t ≥ 2 s) and the WHEN bins (ramp / lap 1–4), from
>   the fail-probe dumps. Expected: the lap-1 crashes after the 2 s horizon fall (cause 3 is untouched, so some remain).
> - (M3) tracking attitude err / steady at T = 3.5 (TR s1: err 18.4°). Expected: down.
>
> **Disclosure (decides nothing).** RMSE / MED / max are success-conditioned. The read also reports RMSE3 / RMSExy over
> the episodes BOTH arms survive (paired by unit + episode, from the fail-probe dumps) at T = 3.5, 5.5 and 15, with the
> paired-survivor n. At T = 3.5 the partners have few survivors, so the n is part of the line.
>
> Tracking attitude err / steady at T = 15 and 5.5 are reported and weighed by Luiz, not a mechanical fail (as in
> CTRL-101 / 103 / 106).
>
> **Outcomes, per pair.**
> 1. **P and S pass:** the lever is adopted for that lineage. TRL replaces TR (resp. TRPL replaces TRP) as the tracking
>    controller. The next run is lever 1+2 on the adopted lineage(s).
> 2. **P passes, S fails:** a trade. Luiz reads the whole vector. If S misses at T = 15 / hold, the ev inner cut is the
>    first suspect (see "Hypothesis", risks).
> 3. **P1 passes, P2 fails:** fewer crashes but worse survivors. Luiz reads it with the paired-survivor disclosure.
> 4. **P1 fails:** the ladder alone is not enough. M1 says whether the saturation fell as designed. M2 says where the
>    crashes moved. Lever 1+2 is still the next step, because coverage (cause 2) is what fills the new cuts. The read
>    states it.
>
> If the two pairs disagree (e.g. TRL passes, TRPL fails), each is reported on its own and Luiz decides which lineage
> carries lever 1+2.
>
> In every case Luiz reads the whole vector and may overrule a hair-thin miss (house practice). Every overrule is written
> into this file next to the numbers. Nominal tracking, the in-run HEADLINE / gen lines and every VAL number never decide
> anything.

**Interim at n = 3** (after trpl:3): the same tables at s1–s3 are REPORTED to Luiz (at n = 3: "≥ 2 of 3" / "at most 1 of
3"). They decide nothing, and there is no stop on results. The n = 5 read decides.

## Stop / extend

- One run at a time, nice 5, idle-gated (`pgrep … phased_g[a]`). The driver refuses to arm while the C101Q / C103Q /
  C106Q drivers are alive, and waits while N5Q is.
- The controller yields to the IDS worker: it waits for ≥ 10 GB available (TR peak RSS 6.75 / 8.17 / 7.23 GB, TRP
  6.17 / 7.04 / 7.70 GB; the flag adds no cells).
- No automatic stop on results.
- Stop files in `logs/controller/ctrl107/`: `stop` (stop before the next run), `stop_after_s<N>`.
- Attempt-3 rule: a run that fails 3 times for the same reason is DEFERRED; a new, fixable failure is fixed first.

## Leakage notes

- TEST units are disjoint from TRAIN and VAL (`val_units.checked_val_unit_seeds`).
- The spec's C is TR s1's TRAIN-seed calibration. The spec's B is a property of the training task (ar) or Luiz's stated
  range (ev). No TEST number chose a spec value.
- The saturation fractions above were measured on the T = 3.5 TEST figure. For ar this is the reference itself, which
  is controller-independent. For ev it is one TEST unit's trace of TR s1, which CTRL-106 has already read. They
  describe the problem; they did not pick C or B.
- The rows of the "trade" table are Luiz's to choose from at the freeze, BEFORE any TRL / TRPL run exists. No
  post-hoc spec change is allowed: a different spec after the read is a new arm.

## Compute and ETA (estimate; the END lines measure it)

| item | estimate |
|---|---|
| Wait | N5Q: TR s4 started 08:48 EST; 6 runs at ~1.0–1.35 h plus its last scoring → `N5Q DONE` ~15:30–17:15 EST 03/12 |
| Gate | 3 legs × ~1.4 min (`gate_abi82`: 84 s each) + compare ≈ 5 min |
| Training | 10 × ~1.0–1.35 h (TR walls 77.3 / 71.8 / 63.8 min, TRP 80.5 / 62.8 / 63.1 min; the driver budgets 1.25 h each) ≈ **11–13.5 h** |
| Post-END scoring per run, background, nice 15, `/tmp/c101q_score.lock` | tracking all + nom ~10–16 min + hold ~1.5 min + 3 fail-probe dumps for the arm and ≤ 3 for the partner (cached after the first) ~6–12 min + 2 saturation probes ~1 min ≈ **25–40 min**, overlapping the next run |

**ETA (if frozen before `N5Q DONE`):** first run ~16:30 EST 03/12. n = 3 interim ~00:00–01:30 EST 04/12. n = 5 read
~05:00–07:00 EST 04/12. RAM: one controller run (peak ≤ ~8 GB) beside the IDS worker.

## DRY (03/12/2026 ~09:50 EST, ABI 82 installed, main checkout at 2e128970)

**C107Q** (`C107Q_DRY=1 logs/controller/ctrl107/queue_trl.sh`, log `logs/controller/ctrl107/dry.log`): rc 0.
- `DRY OK (C107Q): 10 runs queued, ~12.50 h of training`.
- 7 argv validated against their flown parents (TRL / TRPL s1–s3; TRL s4 against TR s4's `[argv]` while it flies).
  For each: token diff −2 / +4; HTL (the resolver hash without `track_input_range` and the save paths) equal to the
  parent's; CAL = the parent's token + `,track:ar=0.1:7+ev=0.01:2`; `TIR ar=0.1:7,ev=0.01:2` vs `off`; same TRACK
  token, tilt 40, HOLD-REF zero, ALT off / pi, PSK ok, `MOCAP=1`.

| seed | HTL TRL = TR | HTL TRPL = TRP |
|---|---|---|
| s1 | `c50fc80ea83352dc` | `b7a4365e1cc8572a` |
| s2 | `0153b165c3f977ed` | `f738ed6560ae0add` |
| s3 | `57a9cd69c63f4ee6` | `8e6347c1964f15dc` |
| s4 | `df6180d64f10a43d` | (TRP s4 not started) |

- Pending on N5Q: trpl:4, trl:5, trpl:5. These are built and validated LIVE from their parents' .out, with the same
  checks.
- `DRY N5Q: driver pid 66790 alive -> a live arm would WAIT for 'N5Q DONE'`. ABI installed `82 82`.
- One warning, which would abort a live run: not FROZEN.

**N5Q after this change** (`N5Q_DRY=1 logs/controller/ctrl106/queue_n5.sh`, log
`logs/controller/ctrl107/dry_n5q_after_lever1.log`): rc 0, no warnings.
- `DRY PROOF s1/s2/s3` PASS (build_tr / build_ai reproduce the flown a78 / a80 / a82 argv).
- `DRY OK (N5Q): 6 runs validated`.
- The absolute HTR / HAI values differ from `ctrl106/dry_n5.log` (s4: `72e5975f…` → `0d757a5c…`). The hash covers every
  parsed argument, and the parser now carries `track_input_range=None`. N5Q compares run vs parent, both computed by
  the same code at build time, so its checks are unaffected. The other 278 arguments are unchanged (unit test).

**Flag-off evidence so far.** `tests/controller_ctrl107_track_input_range.py`: ALL passed. On the TR s1 argv, the
224 thresholds, the calibration token, the ctbr dict and the 278 pre-existing arguments are identical between the
7c1c17ab tree and this tree. Flag-on moves exactly ev_x / ev_y / ar_x / ar_y. The determinism gate runs at arm, after
`N5Q DONE` (the box must be idle).

## Frozen before TEST (at freeze)

- The CTRL-101 reference, crash line, metrics, window, aggregation, units and episodes; mocap for every row.
- The spec `--track-input-range ar=0.1:7,ev=0.01:2` (or the row Luiz picks from the trade table), the TRL / TRPL argv
  rule (flown parent sN −2 / +4) and the resolver hashes the DRY prints.
- The decision rule above (P, S, M, disclosure, outcomes, interim).
- The blob hashes of the driver and scorers, taken at the freezing commit:
  - `logs/controller/ctrl107/queue_trl.sh`, `logs/controller/ctrl107/sat_probe.py`
  - `logs/controller/ctrl101/track.py`, `fail_probe.py`, `trace_probe.py`
  - `logs/controller/ctrl103/hold_trace.py`
  - `logs/controller/ctrl83/cells.py`, `allin.py`, `allin_pos.py`
  - `src/wnn/control/track_input_range.py`
  - `scripts/ctrl_seed_table.py`

## Open at READY (for Luiz)

**Decided by Luiz 03/12/2026 ~13:10 EST:** item 2 = `ar=0.1:7,ev=0.01:2` (as proposed; widen with lever 2 once training
fills the top bin); item 3 = n = 5 read with an n = 3 interim that is reported but does not decide; item 4 = both
lineages (TRL + TRPL). Item 1: FROZEN by Luiz 03/12/2026 ~15:10 EST.

1. **Freeze** (the status line). The driver refuses a live start until it reads `**Status: FROZEN`.
2. **The threshold spacing.** The proposal is `ar=0.1:7,ev=0.01:2`: log-uniform, overload at the physical bound,
   today's inner resolution kept. It leaves 61 % of the T = 3.5 ar samples in the top bin [2.42, ∞).
   - The alternatives in the trade table push the cuts outward (`ar=0.3:7`: 38.5 %; `ar=0.1:17`: 23.9 %). Each costs
     either the 0.1 hold-scale cut or a top bin that today's training barely visits.
   - Pick one row. Changing it means editing the spec in this file and in the driver's `RANGE` / `RANGE_TOK`.
3. **The n = 5 read with an n = 3 interim** that is reported but does not decide (proposed above), and the order
   (seed-major, TRL before TRPL per seed).
4. **Both lineages or one?** TRPL doubles the cost (~6 h). Flying TRL only (`C107Q_QUEUE='trl:1 … trl:5'`) halves it
   and keeps TRP for lever 1+2. The proposal flies both, as approved.

## Next: lever 1+2 (scope only; NOT built; flies only after the lever-1 read)

*Superseded in timing by **Amendment TRL2** (below): Luiz 03/12 ~14:20 EST flies lever 1+2 tonight as a third arm.*

**What.** Fast-period training coverage on top of lever 1. Training T is log-uniform on [3.5, 20], so only 5.6 % of
figure episodes have T ≤ 4, and 2.06 % of steps have |a_ref| > 5 m/s² (investigation cause 2). Either:
- T drawn **uniform in frequency** (f = 1/T uniform on [1/20, 1/3.5]: ~27 % of figure episodes at T ≤ 4.5, ~15 % at T ≤ 4); or
- a **mixture** with ≥ 30 % of figure episodes at T ∈ [3.5, 4.5], the rest today's log-uniform.

**Where the sampler lives (Rust).** `src/wnn/ram/strategies/accelerator/controller/track_spec.rs`:
- `TrackSpec::draw`, lines 99–113. The period is line 102:
  `let period = (self.t_lo.ln() + u[1] * (self.t_hi.ln() - self.t_lo.ln())).exp();`.
- The spec arrives as a 7-float kwarg (`TrackSpec::from_kwarg`, line 50; `TRACK_SPEC_LEN`), built by
  `TrackConfig.kwarg()` (`src/wnn/control/track_config.py:55`).
- `draw` is shared by the DAgger trainer (`dagger_train.rs:638` → `episode_regime::arm_track_episode`) and the GA
  search folds (`track_fold_tables`). One change covers both.

**The change.**
- A new opt-in flag, e.g. `--track-T-dist {loguniform,freq,fastmix:P:LO:HI}`, default `loguniform` = today.
- `TrackSpec` gains a period-distribution enum. The kwarg grows only when the flag is set: the 7-float kwarg keeps
  meaning today's draw, so flag-off is identical.
- **The draw must keep consuming exactly six uniforms** (the `draw_count_is_fixed…` test). The mixture therefore
  splits u[1] (u[1] < P → the fast component with u[1]/P, else the slow one with (u[1] − P)/(1 − P)) instead of drawing
  a seventh uniform. The rest of the episode stream (phase, direction, rotation, ramp) is unchanged per seed.
- This is a **controller ABI bump (83)**:
  - `cargo test -p ram_controller --lib --no-default-features`, plus a Rust test of the mixture fractions;
  - the flag-off determinism gate vs 82 on the TR s1 base;
  - installed swap-free (`maturin develop --release -m controller/Cargo.toml`), but only between queues, behind a
    waiter with rollback (the `ctrl101/install_abi78_after_c102.sh` pattern), never under a queue that pins 82.

**Interaction with lever 1.** With lever 1 the ev / ar ladders are fixed, so lever 2 does not move them. Without lever 1
it would move the quantile ladder outward by itself (a confound that 1+2 avoids). Watch T = 15 and the hold for
regressions: the slow figures lose share.

**The stopgap** (no code, no ABI): a second run at `--track-T-range 3.5 8`. It is not the proposal, because it drops
the slow figures from training entirely.

Lever 1+2 gets its own prereg after this read. Its arm is the adopted lever-1 lineage (TRL and/or TRPL) + lever 2,
paired by seed with that lineage.


## Amendment TRL2 (Luiz 03/12 ~14:20 EST)

**Status: DRAFT (Luiz freezes; the freeze of this file covers it).** Luiz 03/12 ~14:20 EST: "add a third arm, TRL +
lever 2 — please, do this". TRL2 flies TONIGHT in this queue, not after the lever-1 read. Everything above stands
unless changed here; Luiz's recorded decisions (spacing `ar=0.1:7,ev=0.01:2`, n = 5 read + n = 3 interim, both
lineages) are unchanged.

### The arm

- **TRL2 sN** = the TRL sN argv + `--track-T-dist fastmix:0.3:3.5:4.5`. The driver builds it from the FLOWN TR sN argv:
  2 save paths renamed to `…_a83_…_mocap_trl2_full_sN`, + `--track-input-range ar=0.1:7,ev=0.01:2 --track-T-dist
  fastmix:0.3:3.5:4.5` (−2 / +6). Scorer id `l2bnmp_mocap_trl2_sN`.
- **Queue, seed-major (15 runs):** trl:N trpl:N trl2:N for N = 1..5.
- **Per-run checks** (`build`): HTL (the resolver hash without `track_input_range`, `track_T_dist` and the save paths;
  the EpisodeConfig `track` field compared with `t_dist` normalised) equal to TR sN's. Also: CAL = TR's + `,track:…`;
  `TIR ar=0.1:7,ev=0.01:2`; `TDIST fastmix:0.3:3.5:4.5` (TRL / TRPL: `loguniform`); TRACK token = TR's with
  `,Tdist=fastmix:0.3:3.5:4.5` after the period range; everything else as TRL.
- **Pair partner for the mechanism probes** (fail-probe, SAT): TRL sN.

### Lever 2 (`--track-T-dist`, controller ABI 83)

- **What it does.** `fastmix:P:LO:HI` draws T log-uniform on [LO, HI] with probability P, otherwise today's
  log-uniform on [3.5, 20]. It splits the one period uniform u1, so the draw still consumes exactly six uniforms. Kind,
  phase fraction, direction, rotation and start are identical episode for episode.
- **Where it acts.** One change covers the DAgger trainer, the calibration sampler, the MEMORY recorder and the GA
  search folds.
- **Code.**
  - Rust: `controller/track_spec.rs` `PeriodDist`. The kwarg is 7 floats (log-uniform, the ABI-82 expression
    verbatim) or 11 = + [dist, p, lo, hi].
  - Python: `TrackConfig.t_dist`; the CLI refuses the flag without `--track fig8`.
  - KNOWN_PARAMS `controller_track_T_dist`; the dashboard adapter refuses it.
- **Branch** `ctrl107-lever2` @ a922310d. Only the controller crate changes: the worker wheel is untouched.
- **Period fractions** of figure episodes (× 0.75 = share of all episodes), measured over 200 000 draws, closed form in
  brackets:

| `--track-T-dist` | T ≤ 4 | T ≤ 4.5 | T ≥ 10 | T ≥ 15 |
|---|---|---|---|---|
| `loguniform` (TR / TRL / TRPL) | 7.68 % (7.66) | 14.40 % (14.42) | 39.84 % (39.77) | 16.50 % (16.51) |
| `freq` (not flown) | 15.17 % (15.15) | 27.02 % (26.94) | 21.23 % (21.21) | 7.06 % (7.07) |
| **`fastmix:0.3:3.5:4.5` (TRL2)** | 21.29 % (21.30) | 40.18 % (40.09) | 27.91 % (27.84) | 11.56 % (11.55) |

`fastmix` over `freq`: it is the design's mixture (≥ 30 % at T ∈ [3.5, 4.5]), gives 2.8× today's T ≤ 4 share, and keeps
70 % of the slow mass (T ≥ 15: 11.6 % vs `freq` 7.1 %). The design names T = 15 and the hold as the regression watch.

- **Test evidence (03/12):**
  - `cargo test -p ram_controller --lib --no-default-features`: 624 passed, 0 failed (34 ignored, pre-existing). This
    includes `tdist_kwarg_round_trips_and_refuses`, `tdist_keeps_six_uniforms_and_the_rest_of_the_episode`,
    `tdist_fractions_match_the_closed_forms` and the unchanged `draw_count_is_fixed_and_mix_matches_the_fractions`.
  - `tests/controller_ctrl107_track_T_dist.py`: ALL passed. Flag OFF is identical across trees AND wheels (see
    "Lineage call", ABI 83).
  - `controller_ctrl101_tracking.py` and `controller_feature_layout.py` pass on 83.

### Lineage (ABI 83)

TRL2 is a83. TRL / TRPL are a83 too: flag-off on lever 2, identical to 82 by the three tests in "Lineage call". TR /
TRP keep a78 / a82. The flown ABI is written to `ctrl107/abi_flown`, and `ctrl83/cells.py` reads it for the trl / trpl /
trl2 tags (absent = 83).

### Install (between the queues) and the fallback

`logs/controller/ctrl107/install_abi83_after_c107.sh` (C107I) is ARMED (Luiz-approved; it acts only after `N5Q
DONE`). It writes `C107I:` lines in `ctrl48/runs.log` and its pid to `/tmp/c107i.pid`.

The waiter, in order:
1. Waits for the N5Q driver to be gone, with `N5Q DONE` as its last state, and an idle box (no phased_ga, no scorer
   lock, no other queue driver). It touches nothing before that: TRP s5 checks `src/wnn/control` per run.
2. Merges the main branch into `ctrl107-lever2`. It refuses if the Rust sources moved since the wheel was built.
3. Flies the gate leg OLD on ABI 82.
4. Installs the sha-pinned ABI-83 wheel into both venvs.
5. Flies NEW1 and NEW2 on 83 and compares them with OLD (flag-off, TR s1 base).
6. Runs the Python suites.
7. Merges into the main branch (`--no-ff`) and pushes.

Any failure reinstalls 82 in both venvs, and reverts the main merge if one was made, then logs `C107I: !! REFUSED`. The
main tree is merged LAST, so a refusal leaves facade 82 + wheel 82.

**C107Q's ABI decision** (after `N5Q DONE`): it waits while the waiter is alive, then reads its last outcome:
- `C107I: DONE` → ABI 83, 15 runs.
- **`C107I: !! REFUSED` → fallback (a), chosen.** TRL / TRPL fly on ABI 82 exactly as the lever-1 prereg (a82 tags,
  10 runs). The trl2 entries are dropped and logged `C107Q TRL2 SKIPPED`. Lever 1 must not wait on a lever-2 install
  problem: it is Python-only and was ready on 82. Option (b) (abort and wait for a human) would idle the box overnight.
- Neither → ABORT (a human decides).

### Decision rule (added; to be frozen)

> **TRL2 vs TRL = the lever-2 marginal.** The same whole-vector rule as TRL vs TR above (CTRL-106 style), seeds s1–s5,
> TEST read only:
> - **PRIMARY:** T = 3.5 tracking all-in fails (P1), with RMSE3 not higher on a majority (P2).
> - **SECONDARY, not worse:** T = 5.5 and T = 15 tracking (S1) and the 10 s hold all-in under mocap (S2), with the same
>   5 % / "at most 2 of 5" margins.
> - M1–M3 and the paired-survivor disclosure are reported as above, with TRL as the partner.
>
> **TRL2 vs TR = the combined effect (lever 1 + 2): REPORTED,** in the same tables. It decides nothing on its own.
> Adoption of lever 1 is still read on TRL vs TR.
>
> **Disclosure (decides nothing).** Lever 2 also moves the calibration: on the TR s1 argv, `fastmix:0.3:3.5:4.5` moves
> 144 / 224 fitted thresholds (the calibration sampler flies the new period mix), not only the tracking rows. TRL2 −
> TRL therefore measures the training mix PLUS its recalibration of the quantile-fitted rows. The fixed-ladder rows
> (ev, ar under lever 1; the dense yaw / tilt / gyro ladders) do not move.
>
> **Outcomes (TRL2 vs TRL).**
> - P and S pass: lever 2 adopted on the TRL lineage.
> - P passes, S fails: a trade, and Luiz reads the whole vector (T = 15 / hold first: the slow share fell from 16.5 % to
>   11.6 %).
> - P1 fails: fast coverage did not help beyond lever 1.
>
> Luiz may overrule a hair-thin miss; every overrule is written here.
>
> **n = 5 read with an n = 3 interim** (after trl2:3), as for lever 1: the interim is reported and decides nothing.

### Compute and ETA (estimate)

| item | estimate |
|---|---|
| Install gap | after `N5Q DONE` (~16:30–17:15 EST): 90 s settle + gate 3 × ~1.4 min + install + Python suites ≈ 15–20 min |
| Lever-1 gate (C107Q) | ≈ 5 min |
| Training | 15 × ~1.0–1.35 h (budget 1.25 h) ≈ **~19 h** (fallback (a): 10 runs ≈ 12.5 h) |
| Post-END scoring | 25–40 min per run, overlapping the next run |

**ETA (if frozen before `N5Q DONE`):** first run ~17:00–17:45 EST 03/12. n = 3 interim (after trl2:3, 9 runs) ~04:30–
05:30 EST 04/12. n = 5 read (15 runs + the last scoring) ~12:15–13:00 EST 04/12.

### DRY (03/12)

**C107Q on the ABI-83 tree.** Command: `C107Q_DRY=1 C107Q_PP=<unpacked 83 wheel>:<ctrl107-lever2 src>`; log
`logs/controller/ctrl107/dry_trl2_abi83.log`. Result: rc 0, `DRY OK (C107Q): 15 runs queued, ~18.75 h of training`.
- All 15 argv are validated against their flown parents (TRP s5 on its `[argv]`; it is flying in N5Q). HTL equals the
  parent's on 15 / 15.
- TRL2: −2 / +6 tokens, `TDIST fastmix:0.3:3.5:4.5`, and the TRACK token carries `,Tdist=fastmix:0.3:3.5:4.5`. CAL =
  TR's + `,track:ar=0.1:7+ev=0.01:2`.
- The HTL values differ from the 82 table above because the 83 parser carries `track_T_dist`. Run and parent are
  hashed by the same code.

| seed | HTL TRL = TRL2 = TR (83 tree) |
|---|---|
| s1 | `b8987a1928fbdadf` |

**C107Q fallback (a) on the main tree (ABI 82).** Command: `C107Q_DRY=1 C107Q_QUEUE='trl:1 trpl:1 … trl:5 trpl:5'`; log
`logs/controller/ctrl107/dry_trl2_fallback_abi82.log`. Result: rc 0, 10 runs.
- The HTL values are identical to the lever-1 DRY table above (s1–s4 `c50fc80e…`, `b7a4365e…`, `0153b165…`,
  `f738ed65…`, `57a9cd69…`, `8e6347c1…`, `df6180d6…`), plus TRPL s4 / TRL s5 / TRPL s5. The amendment does not move
  the lever-1 arms on 82.
- With `ctrl107/abi_flown` = 82, `cells.py` maps `l2bnmp_mocap_trl_s1` → `…_a82_…_trl_full_s1`.

**Warnings in both DRYs** (each would abort a live run): uncommitted edits (before this commit) and not FROZEN.

**C107I** (`C107I_DRY=1`; log `logs/controller/ctrl107/dry_install_abi83.log`):
- Static checks OK: the 82 / 83 wheels, the sha, both venvs, the built commit.
- `ctrl107-lever2` merges clean with the main branch, and the merged Rust sources equal the built commit.
- The N5Q driver is alive, so the waiter would WAIT, then require `N5Q DONE`.
- The box is busy now (TRP s5 flying, score lock held).
