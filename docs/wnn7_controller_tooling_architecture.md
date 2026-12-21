# WNN-7: controller experiment tooling, re-architected by domain

Plane WNN-7 (efd9e471). Approved by Luiz on 04/12/2026 (plan and implementation). This doc holds the plan, the
inventory, the driver spec format, the migration order, the risks, the gate results and the restart runbook.

## 1. Problem

`logs/controller/` is a gitignored OUTPUT tree, yet it held the programme's controller tooling:

- library code lived in the story folder that first needed it: the arm registry in `ctrl83/cells.py`, the all-in
  scorer in `ctrl83/{allin,allin_pos,score_cell}.py`, long scoring in `ctrl93/long_score.py`, the track evaluator and
  probes in `ctrl101/`, the hold tracer in `ctrl103/`, argv rebuild in `ctrl48/`, the MLP ids/trainer in `ctrl84/`,
  the PPO trainer in `ctrl110/`, the saturation probe in `ctrl107/` (untracked), the G4 END reader in `ctrl80/`
  (untracked);
- 34 files were force-tracked because `scripts/` and `tests/` import them through `sys.path` hacks;
- every story cloned the previous queue driver (`ctrl109/queue_trl2_levers.sh` "cloned from ctrl107/queue_trl.sh"),
  so guards, scoring, probes and logging exist in many diverging copies;
- **the root design flaw:** the arm/run registry (`cells.EXTRA_WNN`) was a Python SOURCE file that every scorer
  imports. Adding an arm meant editing it, which could not be done while another job imported it, so C109Q's
  scoring had to wait for the unrelated CTRL-108 jobs to exit (`cells_ensure`, `apply_cells.py`), and the driver
  even committed + `git branch -f main` + pushed from inside a background job.

## 2. Target layout

One tracked package, `src/wnn/control_bench/`, OUTSIDE `src/wnn/control/`.

Why outside `wnn.control`: `wnn.control` is the TRAINING code, and its git tree hash
(`HEAD:src/wnn/control`) is the lineage key every queue driver pins ("the tree TRL2 flew"). Putting the tooling
inside it would make every scorer or driver fix look like a training-code change and break that pin for no reason.
The bench reads `wnn.control`; `wnn.control` never imports the bench.

```
src/wnn/control_bench/
  paths.py              BenchPaths: the ONE place that knows the shared logs root, runs dir, cache dirs, python
  registry/
    run_registry.py     RunRegistry: append-only JSONL (flock), arm defaults + per-seed overrides
    controller_ids.py   is_wnn / wnn_tag / all_controllers / rivals over the registry (the old cells.py API)
    mlp_ids.py          <- ctrl84/mlp_ids.py (MLP rival ids, arms, pairs, payload paths)
    run_log.py          run_args (a run's [argv] -> args + EpisodeConfig), logged_end (G4), rival unit_rows
  scoring/
    stress_cells.py     <- ctrl83/cells.py minus the registry: cells, T/W floor, pos-sensor scoring config
    capture.py          the scorer-call capture family (Capture, LitCapture, OneCall, FailCall, SinkCall)
    published.py        the published controller (winner, NOMINAL thresholds) + the per-unit evaluator  [dedupe]
    lit.py              CTRL-114 literature block (lit_unit, lit_summary, LIT_COLS)
    cell_score.py       <- ctrl83/score_cell.py (2 s cells, gates G1-G5)
    long_score.py       <- ctrl93/long_score.py (horizon scorer; rival_call unified with cell_score) [dedupe]
    allin.py            <- ctrl83/allin.py (+ `after-end`, which replaces the untracked allin_after_end.sh)
    allin_pos.py        <- ctrl83/allin_pos.py
    track.py            <- ctrl101/track.py
    rowb.py             <- ctrl83/rowb.py + ctrl93/rowb_long.py (one fixture writer)                   [dedupe]
    indi_fixture.py     <- the fixture builders of scripts/ctrl_indi_val_fixture.py (script keeps its CLI)
    rescore_gate.py     <- ctrl114/rescore_gate.py (cache identity: every old column reproduced exactly)
  probes/
    fail_probe.py       <- ctrl101/fail_probe.py
    trace_probe.py      <- ctrl101/trace_probe.py
    hold_trace.py       <- ctrl103/hold_trace.py
    sat_probe.py        <- ctrl107/sat_probe.py (was untracked)
  rivals/
    mlp_trainer.py      <- ctrl84/mlp_baseline.py
    ppo_trainer.py      <- ctrl110/ppo_sf.py
  experiment/           THE generic driver (replaces every per-story queue_*.sh and ctrl108/campaign.py)
    spec.py             ExperimentSpec + ArmSpec + ScoreSpec + LineageSpec (typed, from TOML)
    argv_rebuild.py     <- ctrl48/rebuild_argv.py (dedupe, strip saves, refuse dups)
    arm_argv.py         parent flown argv + flag delta -> arm argv (structural check, no token counting)
    resolve_check.py    the arm resolves like its parent except the arm's own dests (generic HX check)
    lineage_gate.py     ABI + .so pin + determinism gate (ABI move) or tree pin (same ABI)
    scoring_plan.py     scoring stages -> commands (the ONLY place scoring commands are built)
    host_guard.py       memory / busy / stop-file / scoring-slot (flock) guards
    driver.py           plan, dry-run, run loop, post-END scoring in the run's own flow
    __main__.py         python -m wnn.control_bench.experiment <spec.toml> [--dry-run|--gate|--score-only]
```

Story-specific material stays story-specific, tracked under `experiments/controller/<story>/` (specs, one-shot
analyses whose results are already in docs). `logs/controller/` holds output only: run logs, caches, the registry
JSONL and gate dirs.

## 3. Inventory (old path -> new home or delete)

Tracked files (34):

| old path (logs/controller/) | new home | reason |
|---|---|---|
| ctrl83/cells.py | scoring/stress_cells.py + registry/ + experiments/controller/registry_seed.jsonl | cells = code; arm tags = DATA (the root flaw) |
| ctrl83/score_cell.py | scoring/cell_score.py + capture.py + lit.py + published.py | 2 s cell scorer; shared pieces split out |
| ctrl83/allin.py | scoring/allin.py | THE all-in scorer |
| ctrl83/allin_pos.py | scoring/allin_pos.py | pos over non-failed episodes |
| ctrl83/rowb.py | scoring/rowb.py | row B (cargo probe) |
| ctrl83/report.py, run_grid.py, stress_table.py | experiments/controller/ctrl83/ | CTRL-83 panel one-shots (story) |
| ctrl93/long_score.py | scoring/long_score.py | horizon scorer (all-in backbone) |
| ctrl93/rowb_long.py | merged into scoring/rowb.py | its write_fixture was a near-copy of rowb's |
| ctrl93/report.py, run_probe.py | experiments/controller/ctrl93/ | CTRL-93 probe (story) |
| ctrl101/track.py | scoring/track.py | THE tracking read |
| ctrl101/fail_probe.py, trace_probe.py | probes/ | programme-wide probes |
| ctrl103/hold_trace.py | probes/hold_trace.py | programme-wide probe |
| ctrl48/rebuild_argv.py | experiment/argv_rebuild.py | every driver needs it |
| ctrl48/stress_result.py, select_tail_result.py | experiments/controller/ctrl48/ | one-shot results (story) |
| ctrl84/mlp_ids.py | registry/mlp_ids.py | MLP rival ids |
| ctrl84/mlp_baseline.py | rivals/mlp_trainer.py | MLP rival trainer |
| ctrl110/ppo_sf.py | rivals/ppo_trainer.py | PPO rival trainer |
| ctrl108/campaign.py | DELETED -> driver (spec experiments/controller/ctrl108.toml) | a per-story driver |
| ctrl109/queue_trl2_levers.sh | DELETED -> driver (spec experiments/controller/ctrl109.toml) | a cloned per-story driver |
| ctrl109/apply_cells.py, cells_entries.txt | DELETED | the registry is data now: no source edit, no wait |
| ctrl109/dry.log | experiments/controller/ctrl109/old_driver_dry.log | story output (kept as the equivalence reference) |
| ctrl114/rescore_gate.py | scoring/rescore_gate.py | programme-wide cache-identity gate |
| ctrl114/val_rerank.py, rescore_waiter.sh | experiments/controller/ctrl114/ | CTRL-114 one-shots (story) |
| ctrl88/fix88.py, grid88.py, test88.py | experiments/controller/ctrl88/ | CTRL-88 one-shots (story) |
| ctrl96/common.py | experiments/controller/ctrl96/ | CTRL-96 audit helper (story) |

Untracked programme-wide code pulled in: `ctrl107/sat_probe.py` -> probes/sat_probe.py; `ctrl80/rescore_end.py`
(only `logged_end` + `TOL`, used by G4) -> registry/run_log.py; `ctrl83/allin_after_end.sh` -> `allin after-end`;
`scripts/ctrl_gap_student_trace.run_args` and `scripts/ctrl61_rival_rows.unit_rows` -> registry/run_log.py (the
scripts import them back: one implementation).

The ~200 other untracked `.py`/`.sh` files in the live `logs/controller/ctrl*/` folders are historical drivers and
one-off probes of closed stories (queue_*.sh, install_abi*.sh, ab_*.sh, ctrl70/73/80/82 analyses). They are not
imported by anything tracked. Runbook step 8 archives them into one tarball so `logs/` holds output only.

Real divergences found while merging (flagged, not silently merged):

1. `score_cell.rival_call` vs `long_score.rival_call`: long_score adds the steps check and the `axes` flag, and
   arms the CTRL-110 fail sink via `FailCall`; score_cell's `LitCapture` arms the same sinks. They are merged into one
   `rival_call(a, ec, unit, rv, cell=None, axes=False)` carrying BOTH checks: `axes=False` is the old call, and the
   steps check holds for both by construction (the draw takes `ec.steps_per_episode`). Covered by Gate 1.
2. `rowb.write_fixture` vs `rowb_long.write_fixture`: identical except `steps_per_episode` and the unit subset; now
   one function with `seconds=None, units=None`.
3. The "published controller" prefix (load run, seeds, winner, NOMINAL-thresholds fit, evaluator construction) was
   copied into score_cell, long_score, track, allin_pos, hold_trace, sat_probe and ctrl96: now `published.py`. The
   copies were identical (same calls, same args).
4. NOT merged, flagged: the C109Q driver pinned `HEAD:src/wnn/control == 03df0c1c` while main has moved (CTRL-110,
   CTRL-114). That pin can no longer hold for the remaining seeds, which is why the lineage gate is a determinism
   gate on the ABI move (section 5).
5. NOT merged, flagged: `track.py` reads its cache dir from `TRACK_DATA`, while `ctrl108/nominal.sh` exported
   `ALLIN_DATA` to it (ignored there). Behaviour kept (the default dir); only `BenchPaths` names the dirs now.

## 4. The run registry (the root fix)

- File: `logs/controller/registry/runs.jsonl` (shared logs root, so every checkout reads the same one).
- Records: `{"kind": "arm", "arm", "tag", "seeds"}` declares an arm and its default tag pattern;
  `{"kind": "seed", "arm", "seed", "tag"}` overrides one seed (an ABI move, a re-fly). Every record also carries
  `source` and `utc`.
- Resolution: a seed record beats the arm default; among records of the same kind the LAST wins. Deterministic,
  independent of who appended when.
- Writes: `RunRegistry.append()` takes an exclusive `flock`, writes one line, `fsync`s. Readers take a shared lock.
  Appending never edits a source file, never needs a commit, and never waits for an unrelated job.
- Seed: `experiments/controller/registry_seed.jsonl` (tracked) is the frozen translation of the old `cells.py`
  `WNN_TAG` / `EXTRA_WNN` / `EXTRA_WNN_SEED` (with `ctrl107/abi_flown` = 83 resolved). `python -m
  wnn.control_bench.registry.run_registry init` copies it once (refuses an existing file). A test pins that every id
  the old module knew resolves to the same tag.
- The driver appends the arm's tag (and a seed override when the run flies on a different ABI than the arm default)
  BEFORE the run starts, so the run is scorable the moment it ends.

## 5. The generic driver

`python -m wnn.control_bench.experiment experiments/controller/<story>.toml [--dry-run | --gate | --score-only]`

Spec (TOML, typed into `ExperimentSpec`):

```toml
[experiment]
story = "CTRL-109"            # log prefix and Plane story
log_tag = "C109Q"             # the runs.log line prefix
prereg = "docs/ctrl109_trl2_levers_prereg.md"   # must be committed, clean and FROZEN for a live start
abi = 84                      # the controller ABI the runs fly on (tag token a<abi>)
queue = ["trl2r:3", "trpl2:3"]  # explicit order; or `seeds` + `order = "seed-major" | "arm-major"`
need_gb = 10                  # wait for this much available memory before a run
nice = 5
slots = 1                     # CTRL-167: heavy runners the queue fills (phased_ga + teacher-free + IDS flows); 1..2, default 1
seed_base = 167000000         # CTRL-167 (optional): a FRESH seed set, run sN flies --base-seed seed_base + N (default 31337000 + N);
seed_token = "ps167"          #   needs [parent] seed and a token heading every registry_arm ("ps167_..."), so no tag / id / cache
                              #   of the fresh sN can meet an old sN

[parent]
arm = "l2bnmp_mocap_trl2"     # registry arm: the parent of seed s is the FLOWN run registry.tag(arm, s)
seed = 0                      # optional: build EVERY seed from the parent's flown s<seed> (only --base-seed and the tag move)

[lineage]                     # how a run proves it is comparable to its parent
parent_abi = 83
mode = "determinism"          # "tree" (same ABI: HEAD:src/wnn/control pinned) | "determinism" (ABI move)
ref_site = "/Volumes/.../wnn7/site83"   # the parent ABI's ram_controller (unpacked, never installed)
ref_src = "/Volumes/.../wnn7/src_trl2"  # the parent's src tree (git archive of the commit TRL2 flew)
gate_seed = 1                 # the gate base = the parent sN .out

[[arm]]
id = "trl2r"
registry_arm = "l2bnmp_mocap_trl2r"
what = "TRL2R = TRL2 with --track-input-range ar=0.1:17,ev=0.01:2"
replace = [["--track-input-range", "ar=0.1:17,ev=0.01:2"]]   # flag present exactly once; values replaced
add = []                                                    # flags absent from the parent; appended
remove = []                                                 # flags dropped
pair = "l2bnmp_mocap_trl2"                                  # probe / SAT partner arm

[invariants]                  # tokens every arm argv must (not) carry (the old common_checks)
require = ["--output-mode ctbr", "--num-eval-folds 5", ...]
forbid = ["--obs-cascade-dhat", "--yaw-trim-ff", "--refine-fitness"]

[scoring]                     # stages run right after END rc=0, in the run's own flow
pos_sensor = "mocap"
threads = 2
stages = ["track:all", "track:nom", "allin", "allin_pos", "probe", "sat", "sat_pair", "hold_trace"]
periods = [15, 5.5, 3.5]

[[rival]]                     # CTRL-167: a rival TRAINED per seed beside the arms (light lane, one at a time, nice 19)
id = "psc5"
cid = "mlppsc5_s{seed}"       # its scorable id (registry/mlp_ids.py)
after = "twtmmg_bin"          # rival sN starts once this arm's sN is .done; rc=0 -> 'MLP <cid> TRAIN done (N min)' + scoring
command = ["wnn.control_bench.rivals.mlp_trainer", "--pair", "ps", "--arm", "c5", "--seed", "{seed}"]
stages = ["allin", "allin_pos", "track:all", "track:nom"]   # default: [scoring] stages; seeds default: the experiment's

[[controller]]                # score-only entries (rivals, MLP heads): no training
id = "mlptrc5_s5"
stages = ["track:all@5.5,3.5"]
threads = 2
```

Per run: stop files -> no other `phased_ga` alive -> memory -> ABI and `.so` sha unchanged -> lineage verdict ->
registry append -> `START` -> `phased_ga` -> `END` -> on rc=0 `.done` + scoring in its own background flow (scoring
slot = an `flock` on `logs/controller/registry/scoring.lock`, released by the kernel if the scorer dies; it limits
concurrent heavy scorers, it never waits for an unrelated job to EXIT). Lines go to `ctrl48/runs.log` with the spec's
`log_tag`, the same shape as before (`<tag> armed`, `START`, `END`, `<tag> TRACK|ALLIN|PROBE|SAT|HOLDTRACE`, `DONE`).

The driver never commits, never moves `main`, never pushes.

### Lineage gate (the ABI 83 -> 84 move)

TRL2 flew on ABI 83 with `src/wnn/control` tree 03df0c1c. The remaining C109Q seeds fly on ABI 84 (CTRL-110 +
CTRL-114, both measurement-only / default-off). They are comparable to TRL2 sN only if a flag-off determinism check
shows ABI 84 + main reproduces an ABI-83 TRL2 run. `--gate` runs `scripts/ctrl_determinism_gate.sh` (reused, not
copied) three times on the TRL2 s1 argv shrunk to the gate budget:

- `old`  = ABI-83 wheel (`ref_site`) + the TRL2 tree (`ref_src`);
- `new1`, `new2` = ABI-84 wheel (the installed one, or `new_site`) + this checkout's `src`;
- `compare new1 new2 old` must PASS (gen lines, stage-select lines, held-out lines, gen digests, checkpoint
  fingerprints identical).

It writes `logs/controller/<story>/lineage_gate.json` = {pass, abi, so_sha, tree, ref_abi, base}. Every run checks
the verdict exists, passed, and still matches the installed `.so` sha and `HEAD:src/wnn/control` (any drift ->
`ABORT`). Cost: 3 legs x ~1.5 min wall (ctrl107 gate legs: 84 s each), ~1-2 GB RSS, and the box must have no other
`phased_ga` (the gate script refuses). ~5 min total.

## 6. Migration order

1. Plan (this doc) committed.
2. Package: paths, registry (+ seed + migration init), scoring modules moved with import rewrites, dedupes.
3. Gate 1 (score identity) on the unpacked ABI-84 wheel into a scratch data dir.
4. Driver + specs (ctrl109.toml, ctrl108.toml) + Gate 2 (dry-run equivalence vs the old drivers).
5. `scripts/`, `tests/`, skill and CLAUDE.md references; old tracked files removed from `logs/`.
6. Tests (Gate 3), rebase onto origin/main, fast-forward push, Plane comment.
7. The main session executes the runbook (section 9).

## 7. Risks

- **Score drift from the refactor.** Mitigated by Gate 1 (bit identity on 7 cached rows) and by moving code with
  mechanical import rewrites, not rewrites of logic.
- **Live jobs import the old paths.** Fast-forwarding the live tree DELETES the tracked old files. A running bash
  driver keeps its open file, but a later `python track.py` launched by it would fail. Hence the runbook stops C109Q
  and CTRL-108 BEFORE the fast-forward.
- **Registry not initialised.** Every scorer would refuse unknown ids loudly (`not a registry controller`), never
  mis-score. Runbook step 4 initialises it from the seed; the test pins the seed against the old cells.py.
- **ABI 84 is not flag-off identical to 83 on the TRL2 recipe.** Then the gate fails and the remaining seeds must
  stay on ABI 83 (reinstall the 83 copy from `site83`) or Luiz rules; the driver refuses to fly either way.
- **Concurrent registry appends.** flock + single-line writes + fsync; a test hammers it from processes.

## 8. What moved (as implemented)

The 34 tracked files under `logs/controller/`: 15 moved into the package (git history follows them), 1 merged
(`ctrl93/rowb_long.py` into `scoring/rowb.py`), 14 story one-shots moved to `experiments/controller/<story>/` with
their imports rewired to the package (their outputs stay in `logs/controller/<story>/`), and 4 deleted (the C109Q
driver, `apply_cells.py`, `cells_entries.txt`, the CTRL-108 `campaign.py`: replaced by the driver + specs). Pulled in
from untracked / `scripts/`: `sat_probe.py`, `logged_end` (`ctrl80/rescore_end.py`), `allin_after_end.sh` (now
`allin after-end`), `run_args` / `val_units` / `unit_rows` (the scripts import them back). Deduped: one `rival_call`
(was 2), one published-controller loader + evaluator (was 7 copies), one row-B fixture writer (was 3: rowb, rowb_long,
track.score_rowb). `logs/controller/` tracks nothing any more. Not touched on purpose: `src/wnn/control/tracking.py`
still names `ctrl101/track.py` in one help string, because any edit there moves the lineage tree a queue pins.

## 9. Restart runbook (for the main session; WNN-7 itself stops and starts nothing)

All from `/Users/lacg/wnn`, venv `V=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv`, scratch
`S=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7`. Times to Luiz in Eastern. The IDS worker, its wheel, its flows and
`logs/ids` are not touched by any step.

1. **Stop C109Q** (old driver PID 63325 + its background scorer subshells + the flying phased_ga). Luiz: stop now,
   do not wait. The run in flight (at the time of writing `..._a83_..._trl2r_full_s3`, START 04/12 15:48 EST) is lost
   and re-flies on ABI 84.
   ```bash
   pgrep -fl 'ctrl109/queue_trl2_levers.sh'             # the driver + its post_end_scores subshells
   pkill -TERM -f 'logs/controller/ctrl109/queue_trl2_levers.sh'
   pgrep -fl 'ctrl101/track.py|ctrl83/allin|ctrl101/fail_probe|ctrl107/sat_probe|ctrl103/hold_trace' # their scorers
   pkill -TERM -f 'ctrl101/track.py score l2bnmp_mocap_tr|ctrl83/allin|ctrl101/fail_probe|ctrl107/sat_probe|ctrl103/hold_trace'
   P=$(pgrep -f 'MacOS/Python -u -m wnn.control.phased_g[a]'); ps -o args= -p $P | grep -o 'trl2r_full_s3' && kill -TERM $P
   sleep 30; pgrep -f 'MacOS/Python -u -m wnn.control.phased_g[a]' && kill -KILL $P   # SIGTERM does not preempt phased_ga
   T=C-S2-d_wposx2_a83_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_trl2r_full_s3
   mkdir -p logs/controller/ctrl48/void && mv logs/controller/ctrl48/$T.out logs/controller/ctrl48/void/
   rm -rf /tmp/c101q_score.lock /tmp/c109q_cells.lock /tmp/queue_trl2_levers.pid
   echo "$(date -u +%FT%TZ) C109Q STOPPED for WNN-7: $T in flight, voided (.out -> ctrl48/void); re-flies on ABI 84" >> logs/controller/ctrl48/runs.log
   ```
   (If the run in flight is a different one by then, void that one instead; anything that already ENDED rc=0 stays.)
2. **Stop CTRL-108** (`nominal.sh` PIDs 65317 / 49936 and its `track.py ... --cell nom` child). `campaign.py` already
   logged `C108 MLP DONE seeds [1..5]` at 15:35 EST.
   ```bash
   pkill -TERM -f 'logs/controller/ctrl108/nominal.sh'; pkill -TERM -f 'ctrl101/track.py score mlptrc5'
   echo "$(date -u +%FT%TZ) C108 MLP NOM STOPPED for WNN-7 (restarts through the driver: experiments/controller/ctrl108.toml)" >> logs/controller/ctrl48/runs.log
   ```
   Check nothing old is left: `pgrep -fl 'logs/controller/ctrl10[89]/|ctrl101/track.py|ctrl83/allin'` prints nothing.
3. **Fast-forward the live tree** (main is a strict descendant):
   `git -C /Users/lacg/wnn status --short | grep -v '^??'` must be empty, then
   `git -C /Users/lacg/wnn fetch origin && git -C /Users/lacg/wnn merge --ff-only origin/main`.
   This deletes the tracked old scorer / driver files under `logs/controller/` (nothing runs them any more).
4. **Install the ABI-84 controller wheel** (controller only, swap-free; the IDS worker wheel is untouched). The ABI-83
   copy the lineage gate needs is already saved in `$S/site83` (copied before this step).
   ```bash
   W=/Volumes/20260401-WDBlack-SN850X-2TB/src/ctrl/114/wheels/ram_controller-2026.212.37-cp311-abi3-macosx_11_0_arm64.whl
   shasum -a 256 $W        # c4c7122c5a69f053bd37d1b6892891bcbec397d501118a44e6cacb48cbdede36
   $V/bin/pip install --no-deps --force-reinstall $W
   (cd /tmp && PYTHONPATH=/Users/lacg/wnn/src $V/bin/python -c "import ram_controller as c, wnn.control._accel as f; print(c.ABI_VERSION, f.EXPECTED_ABI)")   # 84 84
   ```
5. **Initialise the run registry** (once; refuses to overwrite):
   `cd /tmp && PYTHONPATH=/Users/lacg/wnn/src $V/bin/python -m wnn.control_bench.registry.run_registry init`
   -> `logs/controller/registry/runs.jsonl` (53 records = the old cells.py, trl2r / trpl2 included).
6. **Lineage determinism gate** (the box must have no phased_ga; the IDS worker may run). Cost: 3 phased_ga legs on
   the TRL2 s1 argv shrunk to the gate budget (pop 8, grid + 3 NEURONS gens, 1000-step episodes, 2 VAL units),
   ~1.5 min wall each (the ctrl107 ABI-83 legs: 84 s), ~5 min total, ~1-2 GB:
   ```bash
   cd /Users/lacg/wnn && PYTHONPATH=src $V/bin/python -m wnn.control_bench.experiment experiments/controller/ctrl109.toml --gate
   ```
   PASS -> `logs/controller/ctrl109/lineage_gate.json` {passed: true, so_sha, tree}. FAIL -> do NOT fly the remaining
   seeds on 84; raise it to Luiz (options: stay on ABI 83 by reinstalling `$S/site83/ram_controller`, or accept a new
   lineage). The driver refuses to fly without a matching PASS either way.
7. **Restart**, each detached (`( nohup ... & )` -> PPID 1; macOS has no setsid), from `/Users/lacg/wnn`:
   ```bash
   cd /Users/lacg/wnn && export PYTHONPATH=src
   $V/bin/python -m wnn.control_bench.experiment experiments/controller/ctrl109.toml --dry-run   # 2 runs, 'vs parent: only the arm flags', ABI '84 84', lineage PASS
   ( nohup $V/bin/python -m wnn.control_bench.experiment experiments/controller/ctrl109.toml > logs/controller/ctrl109/driver.out 2>&1 & )
   # the a83 runs whose scoring the stop cut short (each scorer skips what is already cached), serially:
   ( nohup bash -c "for r in trl2r:1 trpl2:1 trl2r:2 trpl2:2; do $V/bin/python -m wnn.control_bench.experiment experiments/controller/ctrl109.toml --score-run \$r; done" > logs/controller/ctrl109/rescore_a83.out 2>&1 & )
   ( nohup $V/bin/python -m wnn.control_bench.experiment experiments/controller/ctrl108.toml --score-only > logs/controller/ctrl108/score_only.out 2>&1 & )
   ```
   Queue: trl2r s3, trpl2 s3 on ABI 84 (`_a84_` tags; each scored in its own flow right after END rc=0). CTRL-108:
   the nominal fig-8 (track nom, T = 15 / 5.5 / 3.5, RAYON 6, OMP 2) for mlptrc5_s3..s5. All scorers share the
   `logs/controller/registry/scoring.lock` slot (flock: a dead holder never blocks it).
8. **Archive the legacy untracked code** once step 9 looks right (nothing imports it; `logs/` then holds output only):
   ```bash
   cd /Users/lacg/wnn/logs/controller && find . -mindepth 2 -maxdepth 2 \( -name '*.py' -o -name '*.sh' \) > /tmp/legacy_code.txt
   tar czf _legacy_code_20261204.tgz -T /tmp/legacy_code.txt && xargs rm -f < /tmp/legacy_code.txt
   ```
9. **First tick check** (~5 min after step 7):
   - `grep -a 'C109Q\|C108 MLP' logs/controller/ctrl48/runs.log | tail` shows `C109Q armed (... ctrl109.toml)`,
     `START C-S2-d_wposx2_a84_..._trl2r_full_s3`, and `C109Q TRACK|ALLIN|PROBE ...` lines for the a83 re-scores;
   - `pgrep -fl 'wnn.control.phased_g[a]'` = exactly one, the a84 trl2r s3; `pgrep -fl control_bench` = the driver,
     the re-score loop and the CTRL-108 scorer;
   - `scripts/ctrl_tick_table.sh` prints TRL2R s3 as `f` (flying), the finished a83 seeds unchanged;
   - `cat logs/controller/registry/runs.jsonl | tail -2` shows the driver's `seed` record for trl2r s3 (a84).

## 10. Gate results (04/12/2026, Eastern)

Scratch: `/Volumes/20260401-WDBlack-SN850X-2TB/wnn7` (the unpacked ABI-84 wheel `site84` = sha c4c7122c..., never
installed; the ABI-83 copy `site83`; the TRL2 tree `src_trl2`; scratch caches `data/`; the harnesses `tools/`). One
scoring process at a time, nice 15; the standard caches were only read.

**Gate 1, score identity — PASS.** The new scorer (`python -m wnn.control_bench.scoring.allin score <k> --horizon 10
--pos-sensor mocap`, registry = the seed, caches into `data/allin`) vs the standard caches, `scoring/rescore_gate.py`
(json stable / err / steady / pos / fails / episodes / units exact; every npz column the old cache has,
`np.array_equal`):

| row | result | wall |
|---|---|---|
| pid | exact; npz cols 0..8 identical (rival err_yaw rad -> deg, the e9e5e1d0 unit fix), 16 now | 19.7 s |
| mpcofA | exact; npz cols 0..8 identical (same unit note), 16 now | 15.1 s |
| l2bnmp_mocap_trl2_s1 (TRL2 s1) | exact; npz cols 0..8 identical, 16 now | 61.7 s |
| l2bnmp_mocap_trl2_s4 (TRL2 s4) | exact; npz cols 0..8 identical, 16 now | 53.1 s |
| l2bnmp_mocap_s1 | exact; npz cols 0..8 identical, 16 now | 56.3 s |
| mlptrc5_s1 (MLP 2x555) | exact; npz cols 0..8 identical, 16 now | 927.6 s |
| track l2bnmp_mocap_trl2_s1, all, T=15 | all 20 cached fields identical (abi 83 -> 84; + track_fail columns) | 267.2 s |

The standard caches predate CTRL-110/114, so they hold 9 columns. **Gate 1b** closes that hole: the OLD scorer
(`logs/controller/ctrl83` as on 58d441d9) and the NEW one, same ABI-84 wheel and same `wnn.control`, on pid / mpcofA /
TRL2 s1: all 16 npz columns identical, every json field and the npz meta identical (wall_s excluded) — PASS. So the
refactor changes no number, and ABI 84 reproduces the ABI-75/83 caches on every column they have.

**Gate 2, driver equivalence — PASS.**
- 2a argv: the old C109Q driver (patched only to print every queued ARGV, `C109Q_DRY=1`, queue `trl2r:3 trpl2:3`)
  vs the generic driver's `--dry-run` on the same spec at ABI 83: trl2r s1, trl2r s3 (240 tokens), trpl2 s1, trpl2 s3
  (242 tokens) token-for-token IDENTICAL (shell-parsed). The live spec (ABI 84) differs from them in exactly 2 tokens
  per run, the save paths `_a83_ -> _a84_` (2c).
- 2b scoring: the old `post_end_scores` (sourced with a recording python shim) vs the scoring plan for trl2r s3 +
  trpl2 s3: 32 vs 32 commands, identical module (old script -> package module), args, ALLIN_POS_SENSOR,
  RAYON_NUM_THREADS, nice, ORDER. CTRL-108: campaign.py's allin + per-T track steps and nominal.sh's per-T nom steps
  for mlptrc5_s1 vs the spec entries: 7 vs 7 identical (incl. OMP_NUM_THREADS 2, RAYON 2 / 6).
- The only intended differences: `python -m wnn.control_bench...` instead of `cd <story dir> && python <script>.py`,
  PYTHONPATH = the checkout's src for every step, and the ALLIN line split in two (score, then pos_ok).
- Lineage gate: implemented (`--gate`, section 5) and unit-tested (verdict missing / failed / moved / pass); it cannot
  fly while a phased_ga runs, so it is runbook step 6 (~5 min).

**Gate 3, tests — PASS.** 210 passed (`pytest tests/control_bench_*_test.py tests/controller_ctrl83_cells.py
tests/controller_ctrl114_lit.py tests/ctrl100_allin_pos_sensor_test.py tests/ctrl103_alt_integral_sensor_test.py
tests/test_controller_*.py tests/test_ctrl*.py tests/test_worker_signal_controller.py`, site84 on PYTHONPATH), incl.
the 11 new control_bench tests (registry == old cells.py on 289 ids / 285 tags, resolution rules, 4-process
concurrent appends, arm argv, specs, scoring plan, END-line helpers, lineage verdict).
