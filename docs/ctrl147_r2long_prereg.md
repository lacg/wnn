# CTRL-147 arm R2L — R2 with a staged long budget: pre-registration

**Status: FROZEN 12/12/2026 13:50 EST (Luiz: "freeze"). Controller ABI 94 on branch ctrl147-r2long (renumbered to 95 at merge; it collides with MEDxyz 94 in deploy-1212-med3).** Nothing below has been run. Written 12/12/2026 after Luiz agreed
(~13:10 EST) to a longer-budget R2 ("and if it goes on, maybe a million or two"). Code: branch `ctrl147-r2long` from
`origin/deploy-1212`, controller ABI 93 → 94.

## 0. Why, and what the R2 gates showed

Both R2 seed-1 VAL gates at 20 000 iterations (prereg `docs/ctrl147_r2_prereg.md`) **FAILED, but learned**:

| arm | VAL sf_return (EMPTY) | VAL track-fail | (a) | (b) | (c) |
|---|---|---|---|---|---|
| R2-Q s1 | 1621 (810) | 98.4 % | pass | fail | fail |
| R2-B s1 | 1560 (810) | 98.5 % | pass | fail | fail |

The R2-Q training curve was still climbing at the budget (greedy SF return on fixed TRAIN draws: 575 at 1k, 608 at
5k, 700 at 10k, 1942 at 15k, 2207 at 20k; greedy lost-track 100 % → 62 %), and the split-half diagnostic turned
"signal present" at 20k (held-out z 74.5, agreement 0.551). The rule works; the budget ran out. R2L asks whether more
of the SAME rule reaches the D4 bar.

## 1. Arms

**R2L-Q** (QUAD_WEIGHTED + antagonist) and **R2L-B** (BINARY): **R2 unchanged except the budget.** Everything in the
R2 prereg §1–§2 holds: twins, SF reward, credit, centred evidence, persistent ledger (no decay, reset only on a change),
commit at |S|/√Q ≥ 3 after ≥ 100 visited iterations, D8 cap 1 % ranked by |z|, split-half diagnostic every 100
iterations, greedy curve every 100 iterations (32 fixed TRAIN draws). ε: R2's schedule — R2L-Q 0.05 constant; R2L-B
0.25 → 0.05 linear over the first 20 000 iterations (R2-B's), 0.05 after. Consequently **the first 20 000 iterations
of an R2L run of seed s ARE the R2 run of seed s** (same seeds, same rule, same schedule).

## 2. Staged budget

ONE continuous, resumable run per arm, milestones **100 000 → 1 000 000 → 2 000 000** iterations. At each milestone
the memory is frozen into a gate artifact and scored by the D4 VAL gate — the unchanged `val_gate.py` criteria, ALL
must hold: (a) VAL SF return > EMPTY + 3 SD, (b) VAL track-fail ≤ 50 %, (c) VAL stable ≥ 20 % (teacher-referenced
sanity floor). VAL only; **TEST is never touched** before an n = 3 read.

## 3. Resume (engineering, pinned)

The R2 rule has no RNG state beyond the iteration index (counter RNG keyed on (seed, iteration, pair, twin)), so the
complete state at an iteration boundary is: next iteration, the output cells, the ledger (every cell's S, Q, n, the
pair-half sums, and the cap-withheld candidates — an exact byte codec, `RewardEvidenceLedger.to_bytes / from_bytes`),
the history and the greedy curve. `r2long.py` writes it atomically every 10 000 iterations and at each milestone and
resumes from it after any stop (a reboot, or a kill to give IDS the machine). **Pin** (`ctrl147_r2l_resume_pins.rs`):
2·N iterations straight == N + checkpoint + a FRESH student restored + N — cells, ledger bytes and every statistic
bit-identical, QUAD and BINARY, 1 and 4 threads (and 1 == 4 threads across the resume).

## 4. Decision at each milestone (declared now, not re-tuned)

- **PASS** → STOP this arm; n = 3 (s1–s3) at THIS milestone's budget is the next step; TEST only after the n = 3 read.
- **FAIL** → CONTINUE to the next milestone **only if the learning-still-improving rule holds**, else STOP as NOT
  ADOPTED. A FAIL at 2 000 000 = NOT ADOPTED.

**Learning-still-improving rule** (training greedy curve, fixed CRN TRAIN draws, one point per 100 iterations): at
milestone M let w = 0.10·M, L = the curve points in (M − w, M], P = the points in (M − 2w, M − w] (100 k: 100 points
each; 1 M: 1 000 each). Improving ⇔ mean(L) − mean(P) > **2 · √(s²_L/|L| + s²_P/|P|)** (sample variances) on the
greedy SimpleFlight return. Windows scale with M, because the coordinator's example "last 10 points vs the preceding
10" would be 1 000 iterations at 100 / point, far too short a span to read a trend at 100 k–1 M. Known bias, stated:
successive curve points share the memory and the CRN draws, so they are autocorrelated and the pooled SE is
understated; the rule therefore leans toward CONTINUE (it stops only a clearly flat or falling curve).

The split-half diagnostic is logged every 100 iterations throughout and reported at each milestone; it is descriptive
here (R2 already showed the signal), not a stopping criterion.

## 5. Wall clock (honest) and priority

Measured: R2 ran 20 000 iterations in 28 min at 2 threads, ≈ 0.08 s/it on average, rising to ≈ 0.2 s/it at 20k as
episodes lengthened. At **≈ 0.15 s/it: 100 k ≈ 4 h, 1 M ≈ 42 h, 2 M ≈ 83 h per arm** (plus ≈ 5 min per gate and the
checkpoint writes). If the controller learns to fly whole 5 s episodes (≈ 500 decisions vs ≈ 72 at the start), an
iteration costs up to several times more, so treat these as LOWER bounds. Both arms run in parallel at 2 threads each,
`nice -n 15`. **IDS keeps priority**: if IDS needs the machine, kill an arm; it resumes from its last checkpoint
(≤ 10 000 iterations lost, ≈ 25 min). Memory: the R2-Q ledger held 1.76 M cells at 20k (+~20 / it at the end); expect
several M cells by 2 M, ≈ 100 B each → ~1–2 GB RAM per arm and a ~1 GB checkpoint file (uncompressed, rewritten every
10 000 iterations).

## 6. Launch (after the go and the deploy)

From the live tree once `deploy-1212` + this branch's ABI-94 controller wheel are installed (or, before that, with the
wheel in a `/tmp` site: `PYTHONPATH=/tmp/r2lsite:<this branch>/src`):

    nice -n 15 python -m wnn.control_bench.teacher_free.r2long --arm r2lq --seed 1 --threads 2 \
      >> logs/controller/ctrl147/r2l_r2lq_s1.out 2>&1 &
    nice -n 15 python -m wnn.control_bench.teacher_free.r2long --arm r2lb --seed 1 --threads 2 \
      >> logs/controller/ctrl147/r2l_r2lb_s1.out 2>&1 &

The same commands resume after any stop. Outputs in `logs/controller/ctrl147/data/`: `ctrl147r2l{q,b}_s1__ckpt.npz`
(rolling state), `…_m<M>.npz` (gate artifacts), `…_m<M>__val_gate.yaml` (verdicts), `…__r2long.yaml` (decisions).

## Amendment 1 (Luiz 12/12/2026 ~17:15 EST, decided BEFORE either 100k VAL gate result)

**100k is the LAST milestone — no 1M / 2M.** The TRAINING greedy curve shows clear diminishing returns (r2lq gain
per 10k on the SimpleFlight return: +1080, +830, +624, +488, +165, +146, +88; on-track flat at 72 % on both arms
over the last 10–20k), while 1M costs ≥ 42 h per arm (realistically 2–3 days at ~0.2 s/it) for an expected
≈ 3–5 points of return. §4 at 100k becomes: PASS → n = 3 at 100k (unchanged); FAIL → NOT ADOPTED at 100k regardless
of the learning-still-improving rule (still computed and logged, descriptive only). Mechanism:
`logs/controller/ctrl147/r2l/stop_at_100k.sh` (one detached watcher per arm) stops an arm right after its 100k
decision line if it says CONTINUE ('R2L-A1' lines in ctrl48/runs.log); the arms are never resumed afterwards.
Recorded on Plane CTRL-147.
