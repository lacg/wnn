# CTRL-151 A3: the hold attitude limit cycle — HOLD term in stage-select (`--select-hold wobble`) — preregistration (13/12/2026)

**Status: FROZEN 13/12/2026 07:36 EST — Luiz: "CTRL-151 A3: freeze, and live A/B".** Luiz 13/12/2026 ~02:15 EST: "A3 go, with the 1-10 Hz wobble".
The driver refuses a live start until this line reads FROZEN.
Plane CTRL-151 (7150eb88-c085-46f6-a3a1-9cb47ff67733). Branch `ctrl151-hold-select` (off `ctrl149-inner-cuts`).
Specs `experiments/controller/ctrl151.toml` (parent TWTM) and `experiments/controller/ctrl151_twtmc.toml` (parent TWTMC),
'C151Q' lines. Diagnosis `docs/ctrl_hold_attitude_gap_twtm.md` (commit 1684f32d4). Design note: the A3 section of
`docs/ctrl149_a2_a3_drafts.md`. CTRL-127 lever 4, never flown.

## What changes (one lever, selection only)

Stage-select today ranks the union of every stage's top-3 on the VAL units' figure-8 TRACKING read: the run's fitness
calculator (fit) plus `--select-tail p99`. It never sees hover. TWTM's hold steady gap to MPCOF is ~86 % a 1.5-3 Hz roll
limit cycle: the 1-10 Hz steady tilt term is 1.14 deg vs 0.10 (diagnosis §1).

`--select-hold wobble` (`src/wnn/control/hold_select.py`):

1. **The hold read.** Every VAL unit (the same `--val-units 20` draw, `checked_val_unit_seeds`: seeds.val + i, disjoint
   from the 35 TEST units and the train / search seeds) also flies the HOLD read for every candidate:
   - the run's own episode config (training plant, L4C weather, the recipe's mocap-class position sensor), with no eval
     figure, i.e. the zero reference table (`TrackConfig.report`), at the 10 s all-in horizon (10 000 steps at dt 1 ms);
   - the same unit seed = the same initial conditions, weather and wear as that unit's tracking read;
   - 100 episodes per unit (`--test-episodes`), so 2 000 hold episodes per candidate;
   - the address thresholds are fit on the RUN's episode config (`threshold_ec`), so the memory is read where it was
     written; a candidate is scored score-only (its train-seed cells were stamped by the tracking read; refused otherwise).
2. **The metric, in Rust** (controller ABI 98, `controller/tilt_wobble.rs`, opt-in `tilt_wobble_out` on
   `score_controllers_cpu` AND `score_controllers_metal`). Per episode, over the steady window t ≥ ceil(0.8·steps):
   d = (roll, pitch)_TRUE − (roll, pitch)_REF, REF = the G5 hold law `PositionLoop::tilt_ref(−x, vx, −y, vy)` on the TRUE
   state; band = MA_0.1s(d) − MA_1s(d) (centred, edge-padded boxcars); wobble = rms of |band|. This is exactly the
   diagnosis' `dtilt_mid_win` (`/tmp/ctrl_gap_hold/decomp.py`; copy in `wnn7/data/ctrl149/gap_hold_scripts/`). A
   diverged episode has no wobble (NaN). The kernel writes the window deviations (FC_TILT_WOBBLE(16)); the host replays
   them through the CPU's band, so the band is ONE implementation.
3. **The hold term per candidate**, pooled over all its VAL hold episodes: hold = (n_diverged, mean wobble deg over the
   non-diverged episodes), compared lexicographically: a crash in hover is worse than any wobble.
4. **The ranking.** R = rank(fit) + rank(p99 tail) + rank(hold) (average ranks, lower = better); headline = argmin R,
   ties to the lower fit, then candidate order.

Nothing else moves: training, the GA fitness, the ladder, the population, every in-run TEST block (per-stage HELD-OUT
REPORTs, the headline triple, the rival rows) and the scoring stages are the parent's. With the flag off the
stage-select is byte-identical (no hold call, no sink, no new line; `select=` provenance unchanged).

## Weighting: how it was fixed (before any CTRL-151 number exists)

- **Equal-weight rank sum (Borda), the `--select-tail` rule** (`wnn.control.select_tail`, pre-registered for p99 in
  `docs/ctrl_select_tail_prereg.md`). Only ranks add across scales: fit's scale depends on the aggregation (z-score here),
  the wobble is in degrees, the crash count is a count.
- **Weight 1, not tuned.** One added rank term at the same weight as the tail term: hold gets one third of the vote, the
  tracking read (fit + tail) two thirds. No value was tried; no TEST, VAL or train number was looked at to choose it.
- **Not lexicographic.** "Tracking p99 within ε, then the lowest hold" needs an ε, a second free knob. The rank sum lets a
  clearly better tracker survive a worse hover rank, while among near-tied trackers (stages land within ~0.05 deg) the
  calmer hover wins.
- **Invariant.** If every candidate has the same hold value, rank(hold) is a constant and the pick is exactly the
  `--select-tail p99` pick (pinned: `tests/controller_ctrl151_hold_select.py` H2).
- **Mean, not p99, of the wobble.** The wobble is a steady oscillation present on most episodes (diagnosis: 80-89 % of
  steady power in 1-5 Hz on every TWTM run), not a rare tail; the mean is its natural summary. The tail of hold is
  carried by the crash count.

## Leak / VAL considerations

- **VAL only.** The hold read uses the VAL units (seeds.val + 0..19), checked disjoint from the 35 TEST units and the
  train seed by `checked_val_unit_seeds`; it is never the all-in TEST cache. Pinned: H6 asserts every stage-select read
  is on a VAL unit.
- **A VAL number tunes.** The VAL hold wobble is never reported, and never shown next to a TEST number without a label.
  It appears only in the stage table's candidate lines (`hold=…°`).
- **The weight is a tuning knob, fixed here.** It is not adjusted after seeing TEST. A different weight is a new
  preregistration, not an amendment.
- **Selection can only pick among genomes the GA produced.** It cannot create damping the ladder does not encode, so it
  ranks behind A1 / A2 as a cure; it is the cheapest test of whether a calmer genome already exists in the top-3s.

## Known risk (stated before the run)

**CTRL-121 pattern: selection levers have moved the vector the wrong way.** The T=3.5-aware re-pick (CTRL-121) was NOT
ADOPTED: tail and hover worse. Here the hold term takes a third of the vote from the tracking read, so the pick can trade
T=3.5 tracking for hover calm. A T=3.5 loss (success or RMSExy) decides against adopting, as for CTRL-121/128/137.
Second risk: on a seed where the top-3s have similar wobble, A3 picks the parent's genome and the run is a null (not a
refutation of the mechanism; it says the GA population has no calmer genome).

## Conditional parent (CTRL-133/134 pattern)

- **TWTM** (`l2bnmp_mocap_trpl2h5otb10twtm`, CTRL-145 2b, ADOPTED 12/12, ABI 89): `ctrl151.toml`, arm
  `trpl2h5otb10twtmh` (TWTMH). This is the case at freeze time.
- **TWTMC** if CTRL-149 A1 is ADOPTED by Luiz before CTRL-151 launches: `ctrl151_twtmc.toml`, arm
  `trpl2h5otb10twtmch` (TWTMCH) = TWTMC + `--select-hold wobble`, paired vs TWTMC sN, lineage vs ABI 94 / the CTRL-149
  src snapshot (`wnn7/src_twtmc`, to be taken at CTRL-149's launch). Its dry-run refuses until TWTMC is in the run
  registry, by design.
- Exactly one of the two flies, decided by the adoption state at launch. Everything else in this prereg (metric,
  weighting, predictions, adopt / refute rules) is the same for both.

## Setup

n=3, seeds s1..s3, seed-major, paired vs the parent sN. `--num-eval-folds 5`, no memory stage (as the base). Model-free
(standing rule): a selection change; no observer, no MPCOF part. Est. ~2.2 h per run (C148Q TWTM-lineage walls
1.8-2.0 h, + one 10 s hold read per candidate and VAL unit ≈ one GA generation).

**Lineage gate.** The wheel (ABI 98) and the `src/wnn/control` tree move, so the determinism gate must PASS on THIS
tree before the first run: `python -m wnn.control_bench.experiment experiments/controller/ctrl151.toml --gate` (flag
off: ABI 89 + the TWTM tree vs ABI 98 + this tree, TWTM s1).

**Equivalent cheaper path (for Luiz to choose; not the default).** Because training is deterministic and untouched,
the arm's stage populations are the parent's bit for bit (that is what the gate checks). The arm's pick is therefore
reproducible from the parent's saved stage checkpoints:
`--recalc-headline <TWTM sN ckpt dir> --select-hold wobble --save-winner …` on s1..s3 (`ckpt_…twtm_full_sN` exist),
valid only if the flag-off recalc reproduces TWTM sN's published headline first. The re-picked winners then go through
the same scoring stages. This is a re-pick of the CTRL-121 kind, so it is offered, not assumed.

## Predictions (n=3, paired vs the parent sN)

1. **Mechanism (report-only).** On a seed where A3 picks a different genome than the parent: the steady-window 1-10 Hz
   tilt term on TEST units 99990101 + 99990118, eps 0-15 (the diagnosis decomposition, `trace_hold.py` + `decomp.py`,
   or the Rust `tilt_wobble_out` on the same call) is lower than the parent's 1.14 deg mean. On a seed where the pick is
   unchanged the run is the parent's (a null for that seed).
2. **Hold, all-in mocap, 35 TEST units x 100 eps.** steady and err not worse on any seed, down where the pick changed
   (TWTM 0.738 / 1.211 / 1.209 steady, 1.053 / 1.468 / 1.509 err). Stable not worse.
3. **Track (figure-8, all + nom, T=15 / 5.5 / 3.5).** T=15 / 5.5 held. T=3.5 success and RMSExy not worse beyond seed
   noise; a loss decides against adopting.

**Adopt** = consistently better in the expected direction across the seeds, no magnitude bar, judged by Luiz on the
whole vector (hold all-in + mocap table and the track table, all + nom, T=15 / 5.5 / 3.5). n=3 first; n=5 only if
ambiguous.

**Would refute the lever:** the pick changes on ≥ 2/3 seeds but the TEST hold 1-10 Hz term / steady does not drop (the
VAL hold wobble does not transfer to TEST), or it drops only at a T=3.5 cost on ≥ 2/3 seeds (hover and fast tracking
trade off within the GA's top-3s). **Null:** the pick is unchanged on ≥ 2/3 seeds (no calmer genome in the top-3s;
selection cannot cure the limit cycle, A1 / A2 are the levers).

## Scoring (same stages as CTRL-148 / CTRL-149)

`track:all, track:nom, allin, allin_pos, probe, sat, sat_pair, satobs, hold_trace`, mocap, periods 15 / 5.5 / 3.5. TEST is
the report partition only; nothing in this arm was tuned on TEST.

## Tests (all pass on the branch)

- Rust (`cargo test -p ram_controller --lib --no-default-features`, 773 pass, 0 fail; new `tilt_wobble::tests` +
  `ctrl151_wobble_tests`):
  - the boxcar equals the numpy recipe (≤ 1e-12); a constant has no wobble; a 2 Hz sine passes, 0.2 Hz / 40 Hz do not;
  - CPU measurement-only: the row is bit-identical with and without the sink; each episode's wobble equals an
    independent recomputation from the same rollout's hold trace (≤ 1e-12), on the hold AND the zero table;
  - Metal measurement-only: aggregate and episode rows bit-identical with FC_TILT_WOBBLE; per-episode order and
    diverged ⇔ NaN; two genomes per dispatch; CPU vs Metal mean wobble within 1 % (measured 8e-6);
  - a figure / shape / mission dispatch is refused on both scorers.
- Python (`tests/controller_ctrl151_hold_select.py`, 9 tests; plus the select-tail and resume-union suites, 30 pass):
  hold value, rank rule + invariant, the 10 s hold config, flag / validation, flag-off = no hold read and the fit
  winner, flag-on = one hold read per (candidate, VAL unit) on VAL only with run-ec thresholds and the re-ranked pick,
  and the Rust band = the diagnosis' numpy `dtilt_mid_win` on the recorded TWTM traces (rel 1e-9).
- End to end (production all-in hold call, TWTM s1, unit 99990101, cell all, 10 s, mocap): the evaluator's sink equals
  the diagnosis' per-episode `dtilt_mid_win` to 5e-9 relative on the 11 traced episodes the unfloored pool flies in place
  (the other 5 are T/W-floor resamples the smoke bypassed).

## Raised (Rule 6b, not needed by CTRL-151)

- `tilt_wobble_out` + `sf_out` in one Metal call is refused (no use case: the SimpleFlight return scores the PPO rival,
  the wobble the stage-select hold read). Combining needs only the region offset (the kernel already accounts for SF);
  a test would be the work.
- The wobble on a real figure / shape is refused: a TRACKING wobble needs its own reference definition (the tracking G5
  exact map with the feed-forward vs the hold law). Not defined here.

## Launch notes (for whoever launches; NOT launched by the author)

- Order: freeze → deploy the ABI-98 controller wheel → `--dry-run` → `--gate` → live. The wheel is ONLY in the private
  site `/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site98_ctrl151` (built with `maturin build`, unpacked). It is NOT in
  the shared venv; DEPLOY-1212 is armed — never deploy while a chain is armed. ABI 95-97 are held by the CTRL-147 /
  CTRL-150 / CTRL-152 branches: whichever merges first, the ABI history in `controller/lib.rs` and `_accel.py` must be
  re-sequenced at merge (this branch jumps 94 → 98).
- One controller run at a time; never stop or pause IDS 7752 or the CTRL-148 / CTRL-149 queue; nice.
