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

[parent]
arm = "l2bnmp_mocap_trl2"     # registry arm: the parent of seed s is the FLOWN run registry.tag(arm, s)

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
