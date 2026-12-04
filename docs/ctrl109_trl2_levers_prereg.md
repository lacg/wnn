# CTRL-109 — two flag-only levers on the tracking base TRL2 (TRL2R, TRPL2): prereg

**Status: FROZEN (Luiz 04/12/2026 approved the arms TRL2R = TRL2 + `--track-input-range ar=0.1:17,ev=0.01:2` and
TRPL2 = TRL2 + `--alt-integral pi`, n = 3, paired by seed vs TRL2; the decision rule mirrors the frozen CTRL-107 rule
at n = 3).**

Driver: `logs/controller/ctrl109/queue_trl2_levers.sh` ('C109Q' lines in `logs/controller/ctrl48/runs.log`). A dry run
needs EXACTLY `C109Q_DRY=1`. A live start refuses unless this file reads `**Status: FROZEN`, names both flags below,
the prereg + driver + scorers are committed and clean, `ram_controller` and the facade report ABI 83, and
`src/wnn/control` is the tree TRL2 flew (git tree `03df0c1c`, the one the C107Q flag-off gate passed on).

Base: CTRL-107 (`docs/ctrl107_t35_track_input_range_prereg.md`, FROZEN, incl. Amendment TRL2). Everything not stated here
is theirs, unchanged. Source of the two levers: `docs/ctrl108_literature_mlp_and_trl2_improvement_plan.md` §4.2 (its
lever 2 = the ar range, its lever 4 = TRPL2; its suggested order item 1).

Vocabulary (CLAUDE.md): TRAIN = DAgger + GA folds; VAL = stage-select on 20 VAL units (tuning, never reported); TEST =
the 35 CF2.1 units 99990101–99990135 × 100 eps, read once. In-run HEADLINE / gen lines decide nothing.

## Base and arms

TRL2 (adopted tracking base) = TR + `--track-input-range ar=0.1:7,ev=0.01:2 --track-T-dist fastmix:0.3:3.5:4.5`,
flown a83 s1–s5 (`C-S2-d_wposx2_a83_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_trl2_full_sN`).

| arm | hypothesis | recipe (from the FLOWN TRL2 sN argv, `ctrl48/rebuild_argv.py argv`) | tag / scorer id |
|---|---|---|---|
| **TRL2R** (TRL2+ar17) | the T = 3.5 sideways crashes come from ar_y saturating (75.4 % of ar_y samples past the top cut ±2.42 m/s², C107Q SAT); widening the ar ladder lets the student scale tilt with the demand | save paths renamed `…_a83_…_mocap_trl2r_full_sN`; the ar range token replaced: **`--track-input-range ar=0.1:17,ev=0.01:2`** (−3 / +3 tokens) | `…_a83_…_gt_l2bnmp_mocap_trl2r_full_sN` / `l2bnmp_mocap_trl2r_sN` |
| **TRPL2** (TRL2+pi) | the altitude-dominated crashes at T = 15 / 5.5 (every classified crash z-dominated, all climbs) are cut by the slow altitude integrator | save paths renamed `…_a83_…_mocap_trpl2_full_sN`, **`--alt-integral pi`** appended (−2 / +4 tokens) | `…_a83_…_gt_l2bnmp_mocap_trpl2_full_sN` / `l2bnmp_mocap_trpl2_sN` |
| TRL2 (NOT re-flown) | the pairing partner of both arms (paired by seed) | flown a83 s1–s3 | `l2bnmp_mocap_trl2_sN` |

The ladder `ar=0.1:17` (CTRL-107 trade table): cuts per side 0.10 / 0.36 / 1.30 / 4.71 m/s² (r 3.6); reference ar_x+ar_y
pooled past the outer cut at T = 3.5: 23.9 % (vs 60.7 % at `ar=0.1:7`), at T = 5.5: 0.0 %. The CTRL-107 objection (top
bin nearly untrained under log-uniform T) is what fastmix (TRL2's lever 2) addresses: 40 % of figure episodes now fly
T ≤ 4.5. ev stays `0.01:2`.

- Seeds s1–s3 (31337001–003). **Order, seed-major:** trl2r:1 trpl2:1 trl2r:2 trpl2:2 trl2r:3 trpl2:3. One run at a time.
- **Per-run checks** (`build`): HX — the resolver hash (ctbr dict, every parsed argument, every EpisodeConfig field)
  with the save paths, `track_input_range` and `alt_integral` excluded — equals TRL2 sN's; TRACK token = TRL2's
  (`Tdist=fastmix:0.3:3.5:4.5`), TDIST fastmix, tilt 40, HOLD-REF zero, PSK ok, `MOCAP=1`, 35 units, 5 folds, val 20 p99.
  TRL2R: TIR `ar=0.1:17,ev=0.01:2`, ALT off, CAL = TRL2's with `ar=0.1:7` → `ar=0.1:17`. TRPL2: TIR as TRL2, ALT pi,
  CAL = TRL2's.
- **Lineage.** Same wheel (ram_controller ABI 83), same `src/wnn/control` tree as TRL2 (the driver checks tree
  `03df0c1c` before every run), same seed, same argv but the flag. No code change, so no new flag-off gate. Both flags
  already flew: `--track-input-range` (CTRL-107) and `--alt-integral pi` (CTRL-106 TRP, TRPL).

## TEST read (report-only, mocap for every row; as C107Q)

| read | what | command |
|---|---|---|
| 1. Tracking all-in = THE read | 35 × 100 per T ∈ {15, 5.5, 3.5}, cell `all` | `ctrl101/track.py score <k> --T 15,5.5,3.5 --cell all` |
| 2. Nominal tracking | context, decides nothing | the same with `--cell nom` |
| 3. Hold all-in 10 s under mocap | S | `ctrl83/allin.py score <k> --horizon 10 --pos-sensor mocap` + `allin_pos.py` |
| 4. Fail probes | `fail_probe.py dump/report` at T ∈ {15, 5.5, 3.5} vs TRL2 sN (WHEN + SPLIT + H1 + PAIRED) | |
| 5. Saturation | `ctrl107/sat_probe.py <k> --T 3.5 --cell all` for the arm AND TRL2 sN | |
| 6. Hold-fail trace | on any hold fail, `ctrl103/hold_trace.py` on the (up to 3) units carrying them | |

TRL2's values are its existing C107Q caches. Scoring needs the two scorer ids in `ctrl83/cells.py` `EXTRA_WNN`: that file
is in use by the running CTRL-108 MLP jobs, so the driver applies the committed two-line entry
(`logs/controller/ctrl109/cells_entries.txt`) only after both CTRL-108 jobs have exited, commits it, then scores. This is
the only cells.py change; training does not wait for it.

## Decision rule (FROZEN; CTRL-107's rule at n = 3)

> Two pairs, each read on its own: **TRL2R sN vs TRL2 sN** and **TRPL2 sN vs TRL2 sN**, seeds s1–s3, TEST read only.
> "Consistently better in the expected direction and not worse elsewhere", read over the whole vector, no magnitude bar.
> Flat counts as "not better". Majority counts at n = 3: **"on ≥ 2 of 3"** and **"higher on at most 1 of 3"**. Σ is over
> s1–s3 on both sides.
>
> **P — PRIMARY (per arm, named by its hypothesis).**
> - **TRL2R: T = 3.5 tracking all-in.** (P1) Σ fails LOWER than TRL2's, AND fewer fails than TRL2 on ≥ 2 of 3 seeds.
>   (P2) RMSE3 (success-conditioned) higher on at most 1 of 3 (survivor rule as CTRL-107).
> - **TRPL2: T = 15 AND T = 5.5 tracking all-in fails (the altitude crashes).** (P1) at EACH of T = 15 and T = 5.5:
>   Σ fails LOWER than TRL2's, AND fewer fails on ≥ 2 of 3 seeds. (P2) RMSE3 at each of those T higher on at most 1 of 3.
>
> **S — SECONDARY: not worse elsewhere.**
> - (S1) the tracking T's that are not the arm's P (TRL2R: T = 15 and 5.5; TRPL2: T = 3.5): fails Σ not above TRL2's Σ by
>   more than 5 % proportional AND more fails on at most 1 of 3; RMSE3, RMSExy, MEDxy, max each higher on at most 1 of 3.
> - (S2) the 10 s hold all-in under mocap: fails Σ not above TRL2's by more than 5 % proportional (partner Σ 0 = zero)
>   AND more fails on at most 1 of 3; err, steady, pos (non-failed) each higher on at most 1 of 3.
>
> **M — MECHANISM (report-only).** TRL2R: ar_x / ar_y past the outer cut at T = 3.5 (expected ~75 % → well down), the
> WHEN / SPLIT bins of the T = 3.5 crashes. TRPL2: the z-dominated share of crashes at T = 15 / 5.5 and the survivors'
> z RMS (expected down; TRPL vs TRL z RMS 0.055 vs 0.139 at s4), the launch / drift split (TRPL moved crashes to launch).
> Paired-survivor RMSE disclosure as CTRL-107.
>
> **Outcomes at n = 3, per arm:**
> 1. P and S pass on all three seeds' vector → **EXTEND to n = 5** (s4–s5) for the adoption read (CTRL-107 decides at
>    n = 5); Luiz may adopt at n = 3 by overrule.
> 2. P passes, S fails, or P1 passes with P2 failing, or a hair-thin miss → **Luiz decides** (extend / trade / stop).
> 3. P1 fails → **NOT ADOPT** (the lever does not move its primary).
>
> Luiz reads the whole vector and may overrule; every overrule is written into this file next to the numbers. Nominal
> tracking, in-run HEADLINE / gen lines and every VAL number decide nothing.

## Stop / resources

- One run at a time, nice 5, idle-gated (no other phased_ga). Refuses to arm while another controller queue driver is
  alive. Yields to the IDS worker: waits for ≥ 10 GB available (TRL2 peak RSS 6.77 / 6.78 / 7.08 GB; TRP ≤ 7.70 GB).
- Scoring: background, nice 15, serialized by `/tmp/c101q_score.lock`; the cells wait happens BEFORE the lock is
  taken (the CTRL-108 campaign waits on that lock, so holding it while waiting for CTRL-108 would deadlock).
- No automatic stop on results. Stop files in `logs/controller/ctrl109/`: `stop`, `stop_after_s<N>`.
- Attempt-3 rule: a run failing 3 times for the same reason is DEFERRED.

## Leakage notes

TEST units disjoint from TRAIN / VAL. `ar=0.1:17` is a CTRL-107 trade-table row chosen before any TRL2R run (its B is
the 3.6 ratio continued; C kept at 0.1). The 75 % saturation figure is C107Q's TEST SAT of TRL2 — it motivates the arm,
it chose no value. A different spec after the read is a new arm.

## Compute and ETA (estimate; END lines measure it)

| item | estimate |
|---|---|
| Training | 6 × ~0.9–1.35 h (TRL2 walls 61.8 / 60.8 / 54.6 min; TRP 62.8–80.5 min; budget 1.25 h) ≈ **6–7.5 h** |
| Scoring per run | 25–40 min, background; starts only after the CTRL-108 jobs exit (cells entry) |

## Frozen before TEST

The CTRL-101 reference, crash line, metrics, window, units; mocap for every row; the two flags; the argv rule (flown
TRL2 sN, −3/+3 resp. −2/+4); the decision rule above; the blob hashes at the freezing commit of the driver,
`ctrl107/sat_probe.py`, `ctrl101/track.py`, `fail_probe.py`, `ctrl103/hold_trace.py`, `ctrl83/allin.py`, `allin_pos.py`,
`scripts/ctrl_seed_table.py`, and `ctrl83/cells.py` (+ only the committed C109 entry).

## DRY (04/12/2026 ~10:55 EST, ABI 83 installed, .so sha 08cdd0462eac0d15)

`C109Q_DRY=1 logs/controller/ctrl109/queue_trl2_levers.sh` (log `logs/controller/ctrl109/dry.log`): rc 0,
`DRY OK (C109Q): 6 runs queued, ~7.50 h of training`. All 6 argv validated against the flown TRL2 sN: token diff
TRL2R −3 / +3, TRPL2 −2 / +4; HX equal to TRL2's; TRL2R CAL = TRL2's with `track:ar=0.1:17+ev=0.01:2`, TRPL2 CAL = TRL2's;
TDIST fastmix, TRACK = TRL2's, tilt 40, HOLD-REF zero, ALT off / pi, PSK ok, `MOCAP=1`. `src/wnn/control` = `03df0c1c`.
Warnings (pre-commit only): the four C109 files not yet committed. cells.py C109 entry PENDING (CTRL-108 jobs alive).

| seed | HX TRL2R = TRPL2 = TRL2 |
|---|---|
| s1 | `03aaa3ed93d03d7e` |
| s2 | `9d9c96f3e921aa13` |
| s3 | `9d2f6ca9dc33b8f1` |
