---
name: ctrl-seed-table
description: THE standard controller table — the "all-in" experiment at 10 s (every perturbation at once, 35 CF2.1 TEST units x 100 eps) with the MPCOF eq-info reference row, the WNN arms per seed, the rivals (est-fed, PID, LQI) and the MLP slot; plus the legacy runs.log per-seed tables (B | F pair, M | Y | D box). Use for every controller A/B readout, every tick run-END, and whenever Luiz asks "show the table", "the standard table", "all-in", "pair table", "B vs F", "how is F doing per seed".
---

# Controller per-seed table

ONE script renders every per-seed controller table: `scripts/ctrl_seed_table.py`. Run it and paste its output
VERBATIM in a fenced block — never retype numbers, never compute a cell by hand.

**What Luiz gets is the coloured table in the reply (30/12/2026, settled):** run `scripts/show_tables.sh ctrl` and put the code block it prints in the reply exactly as printed; the terminal draws the table there. Never the plain text, never emoji marks, a picture only when asked. "Paste verbatim" below holds only for the older tables that have no colours.

**No new table and no layout change without Luiz's yes (hard rule, 30/12/2026).** The approved layout is in `.claude/agents/result-tables.md`: tilt stable % beside stable %, and xyz before xy. One record = one line.

## THE TICK / SCORED-SEED READ (use this first; Luiz 20/12: "stop creating new tables every time I clear the context")
```bash
scripts/show_tables.sh ctrl                  # THE command: the block to put in the reply
scripts/tick_tables.sh                       # hourly: the same block, only for the tables that changed
scripts/ctrl_usual_tables.sh                 # the same controller tables on demand: the ordinary day (the paper's conditions), hold + figure-8
                                             # (plain text, for checking numbers)
scripts/ctrl_tick_table.sh --pos-sensor mocap  # the same tables on the conditions before it
```
= all-in SUMMARY (OURS | LITERATURE | size; arm rows = MEAN over the scored seeds, n column) + the figure-8 track
read (LITERATURE + OURS blocks). Paste VERBATIM, top to bottom. This IS "the old table". **NO PER SEED block in the
tick** (Luiz 04/12; restated 20/12 15:10: "we did not have per seed before, let's just have the mean ... do not
reinvent the wheel"). The 20/12 morning "restore" of PER SEED was my misreading; do not add it back.
- When a new arm starts flying: add it to CURRENT_ARMS in scripts/ctrl_tick_table.sh (keep `--focus` in step; it only
  feeds the PER SEED block, which the tick strips).
- Closed arms leave the list (and the awk drop line).
- Every scored seed: this table (tick_tables.sh prints it because it changed) + the per-seed track file
  (`ctrl_seed_table.py --experiment track --pos-sensor mocap --track-seeds`, sent with SendUserFile, never pasted).

## DEFAULT = the all-in standard table at 10 s (Luiz 28/11 evening: ONE experiment, ONE table; 10 s since ~22:00 EST)
```bash
python3 scripts/ctrl_seed_table.py --experiment all-in              # = --horizon 10, THE standard
```
- **Horizon 10 s** (Luiz 28/11 ~22:00 EST): Molchanov 2019 (Crazyflie, 10 s hover); the literature spans 5–50 s
  (Zhang 2022 5 s, L1Quad 2023 5 s, RAPTOR 2025 50 s). Same cell, same 35 units × 100 eps; only the horizon changed.
- `--horizon 50` = the **ENDURANCE check (RAPTOR), FINAL WINNERS ONLY** — never for a normal arm; not scheduled.
- `--horizon 120` = history (the 28/11 120 s caches) — do NOT show it by default.
- **all-in** = every perturbation drawn at once per episode: loss-only wear U(0.64, 1.00), mass ±38 %, lag
  U(0.16, 0.24) s, noise ×1.2, inertia ±20 %, latency 8–12 ms, T/W ≥ 1.44 floor (resampled); 10 s episodes;
  35 TEST units × 100 eps = 3500 per controller. Internal cell id = `all` (wnn.control_bench.scoring.stress_cells, kept
  for the drivers); every human-facing label says **all-in**, a variant "all-in + <what differs>" (e.g. `--horizon 2`
  would print "all-in + 2 s"). Never write "golden cell", "in range", "nom", "allz90" or "joint-OOD (Zhang)" in a table.
- pos both ways (Luiz 29/11): `pos m (all eps)` and `pos m (non-failed eps)` (failed episodes drift metres away and
  inflate the all-eps mean); non-failed = wnn.control_bench.scoring.allin_pos (exact prefix differencing; a 0-fail
  controller has pos_ok == pos). `?` = not computed yet. `v` = voided run.
- Rows: MPCOF eq-info (ref, row B) on top · WNN arms l2bnm (base), l2bnmi, l2bnmr per seed (`--legacy-l2b` adds l2b;
  `--arm` overrides) · rivals as single rows: est-fed (MPCOF est-fed), PID, LQI · the MLP rows: (a) 2×64,
  (b) 2×574 (= WNN 4 B/key size), (c) 2×366 (= WNN compact pef64 size, equal memory). No in-range rows.
- WNN values come from the all-in caches (logs/controller/ctrl83/data/<k>__all__10s.json, written by
  wnn.control_bench.scoring.allin), NOT the runs.log END lines; cells M / min (tie-breakers) still from runs.log.
  `p` = END logged, all-in score not cached yet.
- **After every controller END:** `python -m wnn.control_bench.scoring.allin after-end <tag or id>` scores the new winner
  at 10 s (~1 min, 1 core, nice 15) and prints this table — paste it VERBATIM. (The CTRL-94 queue's 'Q94 ALLIN <tag>
  (all-in 120 s)' log label is a stale literal in the flying queue_v73.sh; the score behind it is 10 s.)
- New arm: the experiment driver registers it in the run registry (logs/controller/registry/runs.jsonl, DATA:
  `RunRegistry.ensure_arm`, never a source edit); for the default rows add it to DEFAULT_ARMS in the script.

## Legacy runs.log tables: `--style arms` (Luiz 28/11, said twice) — in-range TEST END lines
Arms on ROWS, seeds inside each cell (`s1|s2|s3  μmean`, fails `Σtotal`), MPCOF eq-info ref row on top, every arm
of the lineage in ONE table. Use this for every readout and every tick run-END. `--style pair` / `box` (seeds on rows)
only when Luiz asks for them by name. Example (CTRL-87):
```bash
python3 scripts/ctrl_seed_table.py --style arms --seeds 1-3 \
  --arm 'l2b=_a63_.*_L1_yld_gt_l2b_full_s{s}$' --arm 'l2bnm=_a66_.*_L1_yld_gt_l2bnm_full_s{s}$' \
  --arm 'l2bnmw=_a68_.*_L1_yld_gt_l2bnmw_full_s{s}$' --ref 'MPCOF eq-info=100.00,0.691,0.165,0.357,0'
```

## Rules the script enforces (Luiz)
- Rows = every seed of the block (s1 → last), finished or not: `flying` for a started run, `–` for not yet.
- Cells are `A | B (| C)` raw values; the reference row (MPCOF eq-info = THE comparator) sits on top.
- **stable % is FLOORED from fails** (19/11): 1 fail in 3500 prints 99.9, never 100.0; means floor to 0.01.
- Mean row is PAIRED: only seeds where every arm with results finished; fails are pooled with the denominator shown.
- While arms have different seed counts, an `all (n=…)` row follows: each arm over ALL its own finished seeds,
  fails as a count per arm (denominator = n × 3500, n per arm in the row label) (Luiz 19/11: the paired mean hid fails on seeds other arms had not reached).
- Width (Luiz 20/11): column headers carry only the metric; the arm order is printed ONCE in the `arms:` line above the table.
- Columns: stable / err / steady / pos / fails. Never add alt, pos_hold or dz_hold (Luiz 18/11).
- all-in compact tables (CTRL-193, Luiz 27/12): stable % / err / tilt / heading are measured from level flight, heading 0, over the last 2 s
  (perfect = 0; `scoring/level_attitude.py`, `?` = not flown); the old err / steady stay only in the runs.log tables and --wide.
- Pair style adds Δ (last arm − first arm) for err / steady / pos; `--delta X:Y` adds any pair instead.
- Name arms by recipe (D, D+F, Y, Y+F) — never a generic "B".

## Standard invocations

**FF comparison D | D+F | Y | Y+F (the tick's FF table since 19/11)** — arms named by recipe, never a bare "B"
(Luiz 19/11: "B" meant D in one table and Y in the other). Δ columns: each F against ITS OWN base:
```bash
python3 scripts/ctrl_seed_table.py --style pair --seeds 1-10 \
  --arm 'D=_dmD_full_s{s}$|_n10D_full_s{s}$' --arm 'D+F=_a59_.*_ffD_F_full_s{s}$' \
  --arm 'Y=_dmyY_full_s{s}$|_n10Y_full_s{s}$' --arm 'Y+F=_a59_.*_ffF_full_s{s}$' \
  --delta 'D+F:D' --delta 'Y+F:Y' --ref 'MPCOF eq-info=100.00,0.691,0.165,0.357,0'
```
The mean row pairs over the seeds where every arm WITH RESULTS has finished, so while Y+F is flying its n drops to
Y+F's finished seeds (a fair paired mean); an arm with no results yet shows "–".

Single FF block (pair style, Δ = last − first):
```bash
python3 scripts/ctrl_seed_table.py --style pair --seeds 1-10 \
  --arm 'D=_dmD_full_s{s}$|_n10D_full_s{s}$' --arm 'D+F=_a59_.*_ffD_F_full_s{s}$' \
  --ref 'MPCOF eq-info=100.00,0.691,0.165,0.357,0'
```
FF block on base Y alone (Y = base rows, Y+F = Y + `--yaw-trim-ff`):
```bash
python3 scripts/ctrl_seed_table.py --style pair --seeds 1-10 \
  --arm 'Y=_dmyY_full_s{s}$|_n10Y_full_s{s}$' --arm 'Y+F=_a59_.*_ffF_full_s{s}$' \
  --ref 'MPCOF eq-info=100.00,0.691,0.165,0.357,0'
```
M / Y / D delta-gain block, box style:
```bash
python3 scripts/ctrl_seed_table.py --style box --seeds 1-10 \
  --arm 'M=_dmM_full_s{s}$|_n10M_full_s{s}$' --arm 'Y=_dmyY_full_s{s}$|_n10Y_full_s{s}$' \
  --arm 'D=_dmD_full_s{s}$|_n10D_full_s{s}$' --ref 'MPCOF eq-info=100.00,0.691,0.165,0.357,0'
```

## New blocks
An arm is `LABEL=regex on the run tag`, `{s}` = seed number; alternatives with `|` let one arm span blocks
(e.g. s1-s5 from one ABI, s6-s10 from another). Only pair across ABIs that passed the determinism gate.
Print a one-line legend above the table naming each arm's recipe (e.g. `B = D · F = D + --yaw-trim-ff`).

## After the table
At most two sentences: how many seeds win, and the prereg read (direction until the pre-registered n). Times in
Eastern. Name the arm's hypothesis, not its tag.

## CTRL-172 cross-simulator read (Crazyflow): `crossflow.table`
```bash
PYTHONPATH=src wnn/bin/python -m wnn.control_bench.crossflow.table experiments/controller/ctrl172_crossflow.yaml \
  [--cells H1,X1] [--seed-set pilot|confirmatory] [--yaml out.yaml]
```
Same Report / TableBlock / render_text as this script (plain style, OURS | LITERATURE groups, floored succ %, MPCOF
eq-info TUNED ref row on top, arms on rows, per seed + mean, absolute values only). One arms table per cell (H1 / X1
PRIMARY, the rest REPORT-ONLY), then P1 (§5.1, DiD vs B88 per seed, unit bootstrap, LB_t, δ 1 pp), the T/W ≥ 1.44
subset (§5.2) with its fixed reading, P2, P3 crash classes, T/W strata, alt_steady. Pilot = every table EXPLORATORY,
every verdict PROVISIONAL. It never reads `<out>/sealed/`. Paste VERBATIM like every other table.

## R3 (teacher-free) VAL reads (Luiz 26/12/2026)
`scripts/ctrl_seed_table.py --experiment all-in|track --pos-sensor mocap --split val`: the same two standard tables on R3's VAL units, classical rows flown
on the same units. Tuning numbers: never reported, never beside TEST rows. A new R3 arm = one line in `tables/constants.py` `TEACHER_FREE_VAL_ARMS`. Never invent another layout for R3 results.
