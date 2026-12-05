# Plan: controller experiments in the dashboard (plan, queue, verify, read there)

Status: PROPOSED 05/12/2026 (Eastern), planning only. Nothing built, nothing launched. Supersedes the
06/06/2026 "Option A" plan (`.claude/plans/controller_dashboard_integration.md`) for the controller side;
that plan's worker scheduler (budget, flow_runner subprocesses) stays as built for IDS.

Luiz (05/12): "port all our controller to the dashboard ui, I want to be able to see the experiments over there
and I want now that we plan the experiments and post them there so we queue and verify there, instead of we
doing ad-hoc ones."

## 0. What exists (surveyed, not assumed)

Dashboard (IDS today)
- Rust/axum backend `dashboard/src/{api,db,models}`, SQLite `/Volumes/.../wnn/db/wnn.db`. Tables: flows,
  experiments, iterations, genomes, genome_evaluations, health_checks, test_summaries, combined_test_summaries,
  checkpoints, best_genomes, gating_runs, seed_runs. Migrations are additive `ALTER TABLE ... ADD COLUMN`
  (`db/migrations.rs`).
- `flows.config_json.params` is a flat map; `architecture_type` lives there (enum already has `Controller`).
  `experiments` already has `params_json`, `extra_metrics_json`, `status_message`, `architecture_type`;
  `iterations` already has `mean_attitude_error_deg`.
- Flow API: POST /api/flows, PATCH, stop (SIGTERM to flows.pid -> cancelled), pause (pause_requested flag; queued
  -> paused at once), resume (paused -> queued), restart, pid, heartbeat; POST /api/flows/:id/experiments (add an
  experiment to an existing flow); in-memory `/api/experiments/:id/live-progress`. The dashboard re-queues
  running flows with a stale heartbeat (180 s task).
- Worker (`src/wnn/ram/experiments/worker.py`, PID 43396 live) is the budget scheduler since 06/06: polls
  `status='queued'`, `scheduler.admit` (budget 13 cores, type-balanced, FIFO), spawns one
  `flow_runner <id>` subprocess per flow; on SIGTERM it forwards to its children.
- DB facts (read-only query 05/12): 5 989 flows, ALL `architecture_type='ids'`; **zero controller flows ever**.

Controller (WNN-7, 04/12)
- `src/wnn/control_bench/experiment/`: typed `ExperimentSpec` from TOML, `ExperimentDriver` (argv = flown parent +
  arm flag delta, invariants, resolve check, host guards: one phased_ga, `need_gb` WAIT-MEM, ABI + .so sha,
  lineage verdict, registry append, START/END, post-END scoring in its own background process under the
  `scoring.lock` flock), CLI `--dry-run | --gate | --score-run | --score-only | live`.
- Run registry `logs/controller/registry/runs.jsonl` (56 records), `logs/controller/ctrl48/runs.log` (2 357 lines,
  518 END lines, ~25 log tags Q94..C121Q), caches under `logs/controller/ctrl83/data`, `ctrl101/data`, CTRL-114
  overlay.
- Tables: `scripts/ctrl_seed_table.py` (986 lines, text only), `scripts/ctrl_tick_table.sh` with a hand-edited
  `CURRENT_ARMS` block per experiment.
- A run: ~10 GB max RSS, 2.7-3.8 h wall, ~4 400 .out lines; gen lines `[ControllerGA-<Stage>] Gen NN/MM: ...`,
  `STAGE n: <NAME> (G gens, patience P)`, stage table + `[stage-select] HEADLINE`.

Dead / duplicate controller paths already in the dashboard stack (never used in production)
- `flow_runner._run_controller_flow` + `_build_phased_ga_args` (Option A: params -> setattr on phased_ga defaults,
  in-process `_run_one`).
- `worker._create_controller_evaluator` -> `wnn/control/flow_adapter.py` (a third launch path).
- `ControllerConfigSection.svelte` + `controller-*` templates in `flowTemplates.ts` (June recipe: 13 fields; today's
  recipe is ~240 argv tokens), the `controller_*` keys in `params.py KNOWN_PARAMS`,
  `scripts/queue_controller_flow.py`.
These are a SECOND (and third) way to launch a controller run beside the WNN-7 driver, and they cannot express
"flown parent argv + flag delta", which is the lineage foundation. Rule "no duplicates, promote to base": the
driver is the base; these retire (decision D4).

## 1. Data model

Mapping (decision D3): one dashboard FLOW = one controller experiment (one spec / one story read); its
EXPERIMENT rows = the runs in queue order (arm x seed), plus an optional leading lineage-gate row and trailing
score-only rows. This is exactly the existing flow semantics (a flow is an ordered sequence of experiments), so no
parallel schema.

| Controller concept | Dashboard home | New? |
|---|---|---|
| story (CTRL-xxx), prereg path, log_tag | `flows.config_json.params.controller_spec.experiment` | no (inside one param) |
| parent arm, arms (replace/add/remove, hypothesis `what`), seeds/order, lineage, invariants, scoring stages, score-only entries | `params.controller_spec` = the ExperimentSpec as JSON (same keys as the TOML) | 1 KNOWN_PARAMS key |
| approval (by Luiz) | `params.controller_approval = {at, spec_sha256}` written by the approve endpoint | new endpoint |
| run (arm, seed) | experiments row: `name "trpl2h5v s1"`, `experiment_type = controller_run`, `params_json = {arm, seed, tag, parent_tag, abi, registry_arm}`, `extra_metrics_json` = END-line fields (stable, err, steady, alt, pos, pos_hold, dz_hold, stable_fail, maxrss, wall, genome) | 1 enum variant |
| lineage gate | experiments row `experiment_type = lineage_gate`, verdict json in `extra_metrics_json` | 1 enum variant |
| gen progress | `iterations` (best_ce = best fitness, best_accuracy = stable, mean_attitude_error_deg = err, patience) + `iterations.stage TEXT` | 1 column |
| WAIT-MEM / scoring step k/n / stage | existing `status_message` + `/live-progress` | no |
| standard tables, dry-run, gate log, per-run stage lines, catalog | `flow_reports(id, flow_id NULL, experiment_id NULL, kind, json, created_at)` | 1 table |

Why one `controller_spec` param, not flat keys: the spec is already one typed object (`ExperimentSpec`); splitting it
into flat params would create a second schema to keep in sync and a dozen KNOWN_PARAMS entries. `spec.load()`
becomes `tomllib -> from_dict()`, and the executor uses the same `from_dict()` on the JSON: ONE parser.

Why `flow_reports` (stored JSON) and not a Rust table renderer: the tables are computed by ONE Python
implementation (ctrl_seed_table, promoted into the package). A Rust or Svelte re-implementation of the
paired-by-seed / OURS|LIT / track logic would be a duplicate that drifts. Svelte only renders a generic
`{title, caption, groups, header, rows, notes}` table document.

Why the experiment rows are materialized by the executor's dry-run (not computed in the form): the queue
(`spec._queue`: seed-major / arm-major, explicit queue) has one implementation, in Python. The draft flow is
created with the spec and zero runs; the dry-run adds the run rows via the existing
`POST /api/flows/:id/experiments`; approve refuses a flow with no rows or with a dry-run older than the current
spec sha. This deviates from the letter of CLAUDE.md Rule 2 for the draft only (its purpose, "a queued flow with no
experiments does nothing", is enforced by approve) — decision D3b.

## 2. Execution

Decision D1 (recommended): a SEPARATE controller executor process, `python -m wnn.control_bench.executor`,
detached (PPID 1), not the IDS worker.

- Why not the worker: the worker forwards SIGTERM to its children on restart, and worker restarts are gated to
  IDS idle; a 3 h controller run inside it would be voided by every worker deploy, and every controller policy
  change would need an IDS-idle worker restart. The controller tooling changes often (that is why WNN-7 put it
  outside `wnn.control`). IDS priority is already implemented by the controller yielding (one phased_ga,
  `need_gb` WAIT-MEM, nice 5); keeping the executor separate keeps the paper-critical worker untouched except for
  one filter line.
- The executor is thin (~120 lines): poll the API; (a) serve requests on pending controller flows (dry-run now;
  gate when the flight lane is free); (b) flight lane: if no driver holds a flow and no phased_ga is alive, take the
  OLDEST queued controller flow (FIFO), materialize its spec to `logs/controller/<story>/spec_flow<id>.toml`, check
  the sha against `controller_approval.spec_sha256`, and spawn the EXISTING driver:
  `python -m wnn.control_bench.experiment <materialized.toml> --flow-id <id>` with `start_new_session`.
- The driver owns the flow lifecycle (so an executor restart never touches a flying run): `flow_started`, pid
  (its own), a heartbeat thread, run rows running -> completed/failed, END metrics, `.out` tail -> iterations,
  every `log()` line also to the flow (one hook in `ExperimentDriver.log`), `flow_completed` after its scorers
  are done. The executor re-adopts a flying flow on restart via the existing `driver.lock` flock.
- Training env is unchanged: the driver still launches `phased_ga` with today's `train_env()` (no RAYON pin), so
  the flown argv and wnn.control tree are identical -> no lineage move. No phase of this plan edits
  `src/wnn/control/` (the lineage key).
- One controller at a time: the executor admits only when no driver is alive and `phased_ga_alive()` is false (the
  driver keeps its own guard). Memory: the driver's WAIT-MEM stays, shown as the flow's status_message.
  Max 2 heavy runners: unchanged (IDS + one controller run; scorers are 2-thread and slot-locked).
- Pause = stop before the next run: the driver polls `pause_requested` between runs (today's `stop` file
  semantics); the run in flight finishes and is scored; flow -> paused. Resume -> queued -> the driver skips
  `.done` runs.
- Stop/cancel: the dashboard SIGTERMs flows.pid = the driver. New driver SIGTERM handler: SIGTERM phased_ga, KILL
  after 30 s (SIGTERM does not preempt phased_ga), move the partial `.out` to `ctrl48/void/`, log
  `<tag> ABORT cancelled`, run row cancelled, flow cancelled. Scorers already running keep the slot until done
  (they score finished runs only).
- Stale heartbeat (driver killed hard): the dashboard re-queues; the executor re-flies the run in flight from scratch
  (voids the partial `.out`); finished runs are skipped. phased_ga's emergency-dump resume is NOT used (re-fly
  keeps the paired read clean).
- Post-END scoring: unchanged (`spawn_scoring` -> `--score-run` in its own process, `scoring.lock`); the scorer
  posts each stage line to the run row and, after the run's last stage, regenerates the flow's tables into
  `flow_reports`.
- Worker side (required before ANY controller flow is queued): `scheduler.admit` skips
  `architecture_type == 'controller'`, and Option A is deleted. Otherwise the live worker would grab a queued
  (or stale-requeued) controller flow and run the dead Option-A path. Deploy at IDS idle only.

## 3. Planning and verification in the UI

New page `flows/new/controller` (the June ControllerConfigSection is deleted):
1. Parent: pick a registry arm from the catalog (arms, seeds done, tag per seed, ABI, wall from END lines, the
   spec that flew it). The catalog is published by the executor as `flow_reports(kind='catalog', flow_id NULL)` from
   `RunRegistry` + `runs.log` (one implementation of registry resolution: Python).
2. Arms: per arm `id`, `registry_arm` (proposed `<parent>_<id>`), the hypothesis `what` (required: name the arm's
   hypothesis), flag rows `replace / add / remove`, optional `pair`.
3. Seeds (default 1-3: n=3 first, s1 start), order, `need_gb`, `est_hours` (default = the parent's mean wall),
   prereg path, story, log_tag; invariants and scoring stages default to the parent's spec (editable).
4. Lineage: proposed by the dry-run (installed ABI == parent ABI -> `tree`; else `determinism` with the parent
   site/src), editable.
5. Save draft (pending). Buttons: Dry run (any time, seconds; shows per run tag, argv diff vs parent, resolve check,
   scoring commands, ABI/.so/tree, prereg FROZEN check, the materialized run rows) and Lineage gate (queued into
   the flight lane, ~5 min, needs no phased_ga alive; verdict shown).
6. Approve and queue (Luiz only): refuses unless the dry-run is current (same spec sha) and clean, the prereg is
   committed and FROZEN and names every arm flag, the gate passed when mode = determinism. Records
   `controller_approval`, pending -> queued, spec locked (PATCH of `controller_spec` refused after approval;
   a change = a new draft).

Flow page (controller): queue grid (arm x seed: waiting / WAIT-MEM / flying stage+gen / scoring k/n / done / void),
ETA per run = START + the paired parent seed's wall, queue ETA = sum of remaining (shown Eastern, DD/MM/YYYY
HH:MM), gen chart per run from iterations (err, stable, by stage), runs.log line feed for the flow's tag, and the
reports:
- hold all-in at 10 s, OURS | LITERATURE blocks, with the MPCOF eq-info reference row, rivals (est-fed, PID, LQI,
  MLP slot) and the arms of this flow plus the parent (the arms come from the spec: no CURRENT_ARMS edits);
- track figure-8 at T = 15 / 5.5 / 3.5, all + nom;
- per seed, paired by seed (arm sN vs parent sN), absolute values side by side;
- stage table + HEADLINE per run; probe / SAT / hold-trace lines.
All are TEST reads; the in-run END numbers are labelled as the spec's `end_note` says (VAL vs TEST vocabulary kept).
Base font 1rem everywhere.

## 4. Migration

- History import (D6): `python -m wnn.control_bench.dashboard.importer` builds one flow per log tag from
  `runs.log` (armed / START / END / stage lines) + the registry + the spec when one exists (CTRL-108+), status
  completed / cancelled, with `params.imported = true`, through a new `POST /api/flows/import` (terminal status and
  timestamps allowed; never direct SQL). Iterations from the `.out` files for Q99 onward (gen lines; .out files
  are on the WD volume). Tables regenerated per imported flow. Idempotent (keyed on log_tag + tag).
- Compatibility during transition: runs.log, the registry, `.done` files and the caches stay the source of truth;
  the dashboard is a mirror plus the planning front-end. The CLI keeps `--dry-run`, `--gate`, `--score-run`,
  `--score-only`; live mode takes `--flow-id` (TOML-only live start retires at cutover, D9).
- The CTRL-121 chain flying now is not touched; its runs appear through the importer (re-run idempotently).
- Retires: the Option-A path, flow_adapter, the June controller UI + templates, `controller_*` KNOWN_PARAMS,
  `queue_controller_flow.py`, the per-experiment `CURRENT_ARMS` block in `ctrl_tick_table.sh` (the tick asks the
  API for the flying controller flow's arms), new `experiments/controller/*.toml` (export-only, D2).
  `scripts/ctrl_seed_table.py` stays as a thin CLI over the promoted package module.

## 5. Phases

### P1 — See the experiments (read-only mirror). No worker change, no control change.
Deliverables
- Rust: migration (`flow_reports` table, `iterations.stage`), `ExperimentType::{ControllerRun, LineageGate}`,
  `GET/POST /api/flows/:id/reports`, `GET/POST /api/reports` (flow_id NULL: catalog), `POST /api/flows/import`.
- Python: promote `scripts/ctrl_seed_table.py` -> `src/wnn/control_bench/tables/` (compute -> rows; renderers text +
  json; script = CLI shim); `control_bench/dashboard/` (`sink.py` DashboardSink over the existing
  `dashboard_client`, `out_tail.py` gen-line parser reusing `probes/stage_table.py` regexes, `importer.py`,
  `catalog.py`); `ExperimentDriver.log()` forwards to the sink when `--flow-id` is given.
- Svelte: flows list filter by architecture; controller flow page (queue grid, gen chart, line feed, generic report
  table component).
Acceptance
- Text identity gate: the promoted tables print byte-identical text to the current script for the all-in
  (mocap), track and tick reads over today's caches.
- JSON vs text: the same numbers (test).
- Importer: CTRL-116 and CTRL-121 appear with every END metric equal to runs.log; re-import changes nothing.
- `svelte-check` 0/0, `cargo check`, pytest control_bench.
Deploy: dashboard rebuild + frontend dist + dashboard restart (Luiz picks the moment; seconds of API outage, the
IDS flow_runner heartbeats ride it out). Effort: ~8-10 h agent wall-clock.

### P2 — Plan, verify and queue from the UI (the executor).
Deliverables
- `ExperimentSpec.from_dict` (load = tomllib + from_dict); `KNOWN_PARAMS += controller_spec, controller_approval`;
  delete the `controller_*` keys.
- `control_bench/executor/` (poll loop, request lane, flight lane, re-adoption); driver `--flow-id`: heartbeat
  thread, run-row lifecycle, pause poll between runs, SIGTERM handler (kill + void + cancelled), preflight checks
  the approved spec sha (prereg check unchanged).
- Rust: `POST /api/flows/:id/approve`, `POST /api/flows/:id/dry-run`, `POST /api/flows/:id/gate` (request flags
  the executor serves), PATCH lock after approval.
- Svelte: `flows/new/controller` form, dry-run / gate panels, Approve.
- Worker: `scheduler.admit` skips controller flows; delete Option A, flow_adapter, June UI, templates,
  `queue_controller_flow.py`.
Acceptance
- Equivalence gate (as WNN-7 Gate 2): CTRL-121 spec posted through the API -> materialized TOML -> `--dry-run`
  argv and scoring commands token-identical to the committed `ctrl121.toml` dry-run.
- Plumbing smoke on a scratch bench root (`BenchPaths.from_env` pointed at a scratch logs dir, never the real
  registry): draft -> dry-run -> approve -> fly a tiny recipe -> END -> scoring -> tables; pause between runs;
  stop mid-run (run voided, flow cancelled); executor restart mid-run (driver keeps flying, re-adopted). Smoke =
  plumbing only, no numbers read.
- Scheduler unit test: a queued controller flow is never admitted by the worker.
Deploy: the worker change only at IDS idle (never stop a running IDS flow); the controller wheel is not touched.
Effort: ~12 h agent wall-clock + waiting for an IDS idle window.

### P3 — Cutover and retire.
- The next controller story after CTRL-121 is planned, approved and flown from the dashboard.
- `ctrl_tick_table.sh` reads the flying flow from the API; the CURRENT_ARMS block is deleted; the ctrl-seed-table
  skill and CLAUDE.md "Controller experiments" section updated (dashboard = the front door; CLI = tools).
- Driver live mode requires `--flow-id`. Effort: ~3 h.

Each phase gets a Plane story (WNN-x) before work starts; rulings go on the story.

## 6. Risks

- Worker grabs a controller flow before the P2 worker deploy -> runs dead Option A. Mitigation: no controller flow
  is ever QUEUED before the worker filter is live; P1 imports only terminal-status flows; the approve endpoint
  refuses until the executor reports the worker filter version (executor checks the worker's served version via the
  flow API or Luiz confirms).
- Dashboard stale-requeue races the driver's heartbeat during a 3 h `subprocess.run`: heartbeat is a thread in
  the driver, not tied to the blocking call; test it.
- Table drift between text and dashboard: one compute path, two renderers, identity gate in P1.
- Log-line parsing for gen progress is format-coupled to phased_ga prints: the parser reuses the regexes the
  bench already depends on (stage_table, row); a parse miss degrades to "no chart", never a wrong metric (END
  metrics come from the END line the tables already trust).
- Agents approving their own experiments: approve is a UI action for Luiz; agents may create drafts and run
  dry-run / gate, never approve (D5).
- Scope creep into a second scheduler: the executor admits one controller flow at a time and nothing else; it does
  not schedule IDS.

## 7. Decisions for Luiz (each with a recommendation)

- D1 Executor: separate `control_bench.executor` process (REC) vs the IDS worker running controller flows (worker
  restarts would void 3 h runs; worker deploys are IDS-idle gated).
- D2 Spec source of truth after cutover: the dashboard flow (JSON spec, approved sha) with an "export TOML"
  button for the git record (REC) vs keep TOML-in-git as truth and the dashboard reads it. The prereg stays in git,
  committed and FROZEN, checked at approve either way.
- D3 Mapping: flow = one experiment (spec/story read), runs = experiment rows (REC) vs one flow per run (needs a
  grouping concept the schema does not have). D3b: draft flows start with zero run rows; the dry-run materializes
  them; approve requires them (REC).
- D4 Delete the never-used Option-A path, flow_adapter, the June controller UI/templates, `controller_*` params,
  `queue_controller_flow.py` (REC: yes — zero controller flows in the DB; they cannot express parent + delta).
- D5 Approval: only Luiz, via the UI button; agents draft, dry-run and gate (REC).
- D6 History depth: every log tag in runs.log (Q94..C121Q, 518 ENDs) as imported flows with END metrics and stage
  lines; gen-line iterations from Q99 on (REC) vs only spec-era stories (CTRL-108+).
- D7 Tick table: the tick reads the flying flow's arms from the API; CURRENT_ARMS edits retire (REC).
- D8 Tables: stored JSON snapshots from the one Python implementation (REC) vs a Rust re-implementation
  (rejected: duplicate).
- D9 Driver live mode requires `--flow-id` after P3 (REC: one way to launch), CLI keeps dry-run/gate/score tools.
- D10 Plane: the flow carries `story`, the page links to the Plane story; no Plane writes from the dashboard (REC).

## 8. Rejected alternatives

- Parallel `controller_experiments` / `controller_runs` schema: duplicates flows/experiments and their lifecycle API.
- Option A (params -> phased_ga namespace, in-process `_run_one`): cannot express flown-parent + delta, bypasses
  invariants / resolve check / lineage gate, and a second launch path.
- phased_ga writing to the dashboard via its tracker hooks: needs a new CLI flag in the flown argv and edits under
  `src/wnn/control` (moves the lineage tree); the `.out` tail gives the same data with zero training-code change.
- Dashboard backend parsing runs.jsonl / .out / npz caches in Rust: a second registry resolver and table builder.
- Computing the run queue in TypeScript: a second implementation of `spec._queue`.
- RAYON-pinning the controller run under the worker budget: changes wall and needs a determinism proof for nothing
  the yield-on-memory policy does not already give.
