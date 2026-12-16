# The armed status-tick cron prompt (verbatim)

The half-hourly tick runs from a **session-only** cron: it lives in memory, is
never written to disk by the runtime, and dies when the CLI exits. `/clear`
survives it; a restart does not. This file is the durable copy of the prompt
that is *currently armed*, so it can be re-armed verbatim.

`controller_status_tick.md` is the durable copy of the six-line FORMAT and its
rules — the parts that do not change. This file holds the VOLATILE half: which
chain is live, which arms have landed, the current results, what counts as an
escalation today. Refresh the STATE block here whenever the programme moves, and
re-arm the cron from it.

**Currently armed (15/12/2026 14:3x EST, Luiz: slim ticks via watcher-status):** a chain of one-shot crons at minute 0, each re-arming the next, with this text verbatim:

> Hourly controller + IDS status tick (slim, 15/12/2026). FIRST, re-arm the next tick so the chain never breaks: call CronCreate with recurring=false, cron = minute 0 of the NEXT hour in local time, and this exact same prompt text. One-shot ticks fire up to 90 s EARLY, so round the current time to the nearest hour first: a tick firing at 03:59 is the 04:00 tick and must schedule 05:00 (never 04:00 again). Handle day/month rollover (e.g. 23:59 on 26/11 -> "0 1 27 11 *"). THEN spawn ONE Agent with subagent_type "watcher-status" and this brief: "Status tick, read-only, run from /Users/lacg/wnn. Follow the TICK CARD in docs/controller_status_tick_prompt.md (the section right after its first `---` line) and the NEWEST 'AS OF' entry of its STATE block only (older entries are history; Appendix A only if a case needs it). Use bracketed pgrep patterns only. Return ONLY the six controller lines, RUN EVENTS, the IDS block and any `!!` lines, exactly in the card's format. No tables, no commentary." THEN run `scripts/tick_tables.sh` (it prints a table only when it changed, else one 'tables unchanged since HH:MM' line). Reply to Luiz (address him as Luiz; he does not see tool output) with the agent's text in one fenced block, then the tick_tables output verbatim, then at most two sentences. If RUN EVENTS show a run SCORED since the last tick, also produce its per-seed track file (scripts/ctrl_seed_table.py --experiment track --track-seeds, regexes in the newest STATE) and send it with SendUserFile. Never stop, pause or reorder IDS.

**Previously armed:** HOURLY `13 * * * *` (re-armed 20/10/2026 06:3x EDT after a CLI restart; Luiz: 1h ticks for controller + IDS). Armed text = the short pointer prompt in the 20/10 STATE block. Older: job `7f271521`, `13,43 * * * *`.
Re-armed 15/09/2026 16:05 EDT (Luiz: the box is NOT idle while the recalc/probe run — lines 2/3 now
report those controller-side jobs with progress + ETA; STATE block refreshed for the repair sequence,
the offline-connectivity probe and the post-repair queue). Previous: `82aa3883` (10:20), `5ed39033` (13/09).
NOTE 15/09: the armed prompt is the FORMAT + rules + the CURRENT (15/09) STATE block + a pointer to this
file for the provenance history — no longer the full 75 KB history verbatim. Everything that governs a
tick every time is in the armed text; the older QUEUE blocks are consulted from this file on demand.
Re-armed 13/09/2026 16:06 EDT after a CLI update (genuine restart — the documented killer). Previous: `da2eb7c7` (04/09).
Re-armed 04/09/2026 08:50 EDT after the power outage (CLI restart). Previous: `5ad9d655` (01/09).
Re-armed 01/09/2026 23:4x UTC after `649beddb` was lost. WHAT KILLED IT: the CLI was EXITED
and UPDATED to a new version, i.e. a genuine restart — exactly the case this file already
warned about. A `/model` switch happened to coincide, and an earlier note here blamed that;
it was wrong. Measured directly 20 minutes later: switching model again (Fable 5.1 -> Opus 5)
in a LIVE session left `5ad9d655` running. So the rule is unchanged — /clear and /model
survive, a CLI exit does not. STATE block current as of 01/09 23:0x UTC (the queue, the
leaderboard, the classical bar under --translation).

To re-arm after a CLI restart, pass everything below the line to CronCreate with
`cron: "13,43 * * * *"`, `recurring: true`.

---

TICK CARD (15/12/2026, Luiz: slim ticks, watcher-status does the reading). This card governs EVERY tick.
Worked examples and history = APPENDIX A at the end of this file: open it only when a case needs it.

WHO DOES WHAT. The main session re-arms the cron, then spawns ONE `watcher-status` agent (read-only) that reads
this card + the NEWEST "AS OF" STATE entry, runs the discovery and returns the finished text. The main session then
runs `scripts/tick_tables.sh` (prints a table only when it changed, else 'tables unchanged since HH:MM'; copies in
logs/controller/tick/) and pastes both verbatim to Luiz. When a run was SCORED, the main session also sends its
track file (SendUserFile). Say "run", never "cell" (cell = a RAM memory cell). Times in Eastern, DD/MM/YYYY 24 h.

DISCOVERY (the bracketed last character is load-bearing: an unbracketed pattern in any argv makes every chain's
idle gate see a phantom run and ABORT "box not idle"):
  TZ=America/New_York date "+%d/%m/%Y %H:%M:%S %Z"; cd /Users/lacg/wnn
  pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" | wc -l          # child only; never the broad pattern
  NEW=$(ls -t logs/controller/*/*.out | head -1); grep -aE "Gen [0-9]|GRID WINNER" "$NEW" | tail -1
  grep -ac "weight_alt > 0 but" "$NEW"                                    # MUST be 0, else `!!`
  grep -E "SIGKILL controller|SIGTERM graceful PAUSE" logs/controller/mem_watchdog.log | tail -1   # + count
  vm_stat   # avail GiB = (free+inactive+speculative+purgeable)*16384/2^30
  grep -aE " (START|END|DONE|SAT|ALLIN|TRACK|!!)" logs/controller/ctrl48/runs.log | tail -6
  pgrep -lf "wnn.ram.experiments.worke[r]"
  DB="file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"; every IDS query adds
  `config_json not like '%architecture_type: controller%'` (imported controller flows live in the same table).

SIX CONTROLLER LINES, exactly (the STAGE has its own line):
  [ctl DD/MM/YYYY HH:MM:SS EST]  lever <queue> (<story>) · runs <r>/<total>
    run R/T  <arm tag> sN  (<story> <arm>: the arm's hypothesis, one clause, from its prereg)
    <STAGE> gen G/TOTAL  <X>s/gen  elapsed <T>  patience <P/M>
    elite: fit <f> · stable <S>% · err <E>° · steady <D>° · pos <p>m (pool[0], during-search)
    offspring: stable <S>% · err <E>° · steady <D>° · pos <p>m (this gen's best offspring, during-search)
    box: <k> controller · watchdog <n> kills (<last date>, none new | NEW) · avail <G> GiB · IDS <done>/<run>/<queued>
  · FIXED wording (16/12): `runs <r>/<total>` on line 1 = runs SCORED so far (the one in flight does not count); `run R/T` on
    line 2 = the run in flight. Arm tag = the SHORT name (TWTMM s3), never the registry id. `elapsed` = now minus the run's
    START line. `watchdog <n> kills (<last date>, none new)`.
  · elite = gen-line fields BEFORE `|`, offspring = AFTER. Both during-search, never published.
  · patience = `(patience P/M, ...)` verbatim, USED/MAX (can be fractional); before the first GA gen: `patience —`.
  · before the first GA gen: elite from the GRID WINNER line with `fit —`, `offspring: —`.
  · translation runs report pos, not alt. A value not measured = em dash, never 0.000.
  · no controller and no chain running: say so on lines 2-3 and name what is pending.

RUN EVENTS (runs.log lines in the last 65 min), after the six lines:
  · END rc=0 → `training done HH:MM · scoring` until its hold (ALLIN) read lands; the TRACK read lands first.
  · scored → PAIRED vs the same seed of the base named in the newest STATE: stable / err / steady / pos / fails over
    the 35 CF2.1 TEST units + T=3.5 track succ %, absolute side by side (scripts/ctrl_seed_table.py, regexes in STATE).
    Say succ %, never fail %. n=1 = direction only.
  · END rc≠0, a `!!` line, or weight_alt ≠ 0 → one `!!` line each.

IDS BLOCK (Luiz 20/10), a blank line after the controller part, then exactly:
  [ids] worker <up PID|DOWN> · ABI <n from newest STATE> · completed <c> · running <r> · queued <q>
  running: <id> <name> · <phase> gen G · elapsed <h>h        (one line per running flow; latest iteration of its running experiment)
  cohorts: <PFX> <done>/<total> (<run> run, <q> q) · ...     (per prefix, e.g. `IDS97 2/18 (1 run, 15 q)`, never per arm; total = non-cancelled)
  last done: <id> <name> at DD/MM HH:MM EST · <dur>h
  ETA <PFX>: DD/MM HH:MM EST                                 (latest_done + remaining x avg duration of that prefix)
  `!!` line if: worker DOWN with flows queued · any IDS flow failed since the last tick · a NEW `!!` in
  logs/ids/ids_swap4.log or logs/ids/ids_smoke2_confirm.log (the 01/12 swap-4 line is known, never repeat it).

The agent returns ONLY: the six lines, RUN EVENTS, the IDS block and any `!!` lines. No tables, no commentary.


STATE (01/09/2026 23:0x UTC — refresh this block when the programme changes).

AS OF 16/12/2026 11:10 EST — RE-PARENT RULE (Luiz 16/12 ~11:05: yes): if TWTMM is adopted, `touch logs/controller/ctrl157/TWTMM_ADOPTED`; C156Q / C158Q / C159Q then launch ctrl156_twtmm / ctrl158_twtmm / ctrl159_twtmm.toml (arms TWTMMV, TWTMMP, TWTMMG, TWTMMF, registry ..twtmmv / p / g / f, paired vs TWTMM sN). No marker at launch = the TWTM-parent specs (TWTMV, TWTMP, TWTMG, TWTMF). C158W (W2P on TWTMW2) unaffected. On adoption also add the four TWTMM* rows to scripts/ctrl_tick_table.sh and tables/constants.py. RULINGS (Luiz 16/12 ~07:05): CTRL-155 TWTMA and TWTMU NOT ADOPTED; TWTML goes to n=5 (C155X); CTRL-157 TWTMM goes to n=5 regardless of s3 (C157X), "most likely new base", NOT adopted yet: TWTM stays the BASE, TWTMW2 = contender. C155Q DONE 00:57 16/12. C157Q DONE. C157X FLYING (driver pid 19931, ABI 101, tags _a101_): TWTMM s1..s4 scored, s5 = the last run. Pairs always vs TWTM sN (s4/s5 exist, flown in C149X). TWTM all-in (stable/err/steady/pos/fails | T=3.5 track succ): s1 100/1.053/0.738/0.152/0 | 99.1 · s2 100/1.468/1.211/0.198/0 | 99.6 · s3 100/1.509/1.209/0.169/0 | 99.3. runs.log NOMINAL track lines are not the read. CHAIN (run_spec_after.sh launchers, each waits '<WAIT> DONE queue' in ctrl48/runs.log, all from main ABI 101): C157Q (56247) -> C157X TWTMM s4,s5 (82165) -> C155X TWTML s4,s5 (82172) -> C156Q TWTMV (1059; '!! stop file' lines at 12:09Z and 16:08Z for C156Q / C158Q / C159Q are expected, never report them) -> C158Q TWTMP (1066) -> C158W W2P on TWTMW2 (5670) -> C159Q TWTMG, TWTMF (1073). Expected DONE (EST, estimates): C157Q ~07:45 16/12 · C157X ~12:15 · C155X ~17:30 · C156Q ~23:45 · C158Q ~05:45 17/12 · C158W ~12:00 · C159Q ~08:15 18/12. At C157Q DONE: n=3 summary for Luiz; at C157X DONE: the n=5 adopt read (TWTMM vs TWTM s1..s5), BEFORE C156Q launches. Track regexes: --experiment track --pos-sensor mocap --track-seeds prints all arms. WORKER ABI 36, pid 32063; IDS97 = 18 flows 7765-7782. ids95 table has hours + gens (finished runs) and rows for every IDS-97 arm.
AS OF 16/12/2026 07:15 EST — RULINGS (Luiz 16/12 ~07:05): CTRL-155 TWTMA and TWTMU NOT ADOPTED; TWTML goes to n=5 (C155X); CTRL-157 TWTMM goes to n=5 regardless of s3 (C157X), "most likely new base", NOT adopted yet: TWTM stays the BASE, TWTMW2 = contender. C155Q DONE 00:57 16/12. C157Q FLYING (driver pid 48968, ABI 101, tags _a101_): TWTMM s1, s2 scored, s3 = the last run. Pairs always vs TWTM sN (s4/s5 exist, flown in C149X). TWTM all-in (stable/err/steady/pos/fails | T=3.5 track succ): s1 100/1.053/0.738/0.152/0 | 99.1 · s2 100/1.468/1.211/0.198/0 | 99.6 · s3 100/1.509/1.209/0.169/0 | 99.3. runs.log NOMINAL track lines are not the read. CHAIN (run_spec_after.sh launchers, each waits '<WAIT> DONE queue' in ctrl48/runs.log, all from main ABI 101): C157Q (56247) -> C157X TWTMM s4,s5 (82165) -> C155X TWTML s4,s5 (82172) -> C156Q TWTMV (82179; the old launcher 56254 was stopped on purpose, its 12:09Z '!! stop file' line is expected, never report it) -> C158Q TWTMP on TWTM (56262) -> C158W W2P on TWTMW2 (5670) -> C159Q TWTMG, TWTMF (5677). Expected DONE (EST, estimates): C157Q ~07:45 16/12 · C157X ~12:15 · C155X ~17:30 · C156Q ~23:45 · C158Q ~05:45 17/12 · C158W ~12:00 · C159Q ~08:15 18/12. At C157Q DONE: n=3 summary for Luiz; at C157X DONE: the n=5 adopt read (TWTMM vs TWTM s1..s5), BEFORE C156Q launches. Track regexes: --experiment track --pos-sensor mocap --track-seeds prints all arms. WORKER ABI 36, pid 32063; IDS97 = 18 flows 7765-7782. ids95 table has hours + gens (finished runs) and rows for every IDS-97 arm.

AS OF 15/12/2026 13:45 EST — RULINGS (Luiz 15/12): CTRL-150 TWTMS NOT ADOPTED at n=5 (the 14/12 provisional adopt is reversed); CTRL-152 TWTMW2 = CONTENDER, TWTM stays the BASE (tick labels: 'OTB10TWTM (base)', TWTMW2 '(contender)'; TWTMS row dropped). C150X DONE 05:34. C155Q FLYING (driver pid 88290, ABI 101, tags _a101_): 9 runs seed-major s1..s3 = A1 TWTMA (--ctbr-absolute-banks T,R,P) | A3 TWTMU (--delta-max 0.3) | A2 TWTML (--dagger-label-delta --obs-ctbr-sp-prev), each paired vs TWTM sN. s1 READS (all-in 10 s + pos mocap; TWTM s1 = stable 100 / err 1.053 / steady 0.738 / pos 0.152 / 0 fails; T=3.5 track succ TWTM 5-seed mean 98.6): TWTMA s1 100 / 1.322 / 0.783 / 0.166 / 0, track 86.3 · TWTMU s1 100 / 1.180 / 0.669 / 0.172 / 0, track 90.6 (runs.log 97.2 = NOMINAL track line, not the read) · TWTML s1 100 / 2.167 / 2.082 / 0.191 / 0, track 99.4 (hold much worse, tracking best). n=1 = direction only. CHAIN (run_spec_after.sh launchers, each waits '<WAIT> DONE queue' in ctrl48/runs.log, all from main ABI 101): C155Q (56247) -> C157Q (56254) -> C156Q (56262) -> C158Q TWTMP on TWTM (5670) -> C158W W2P on TWTMW2 (5677, spec ctrl158_w2p.toml) -> C159Q. Expected DONE (EST, + lineage-gate time per new story): C155Q ~23:15 15/12 · C157Q ~05:15 16/12 · C156Q ~11:10 16/12 · C158Q ~17:00 16/12 · C158W ~23:15 16/12 · C159Q ~19:30 17/12. At C155Q DONE: n=3 summary per arm (whole vector + T=3.5 track) for Luiz's ruling.
AS OF 15/12/2026 01:25 EST — C152X DONE 01:16 (scored; TWTMW2 n=5 verdict pending). CTRL-150 TWTMS PROVISIONAL ADOPT (Luiz 14/12 21:05), levers keep TWTM as parent. DEPLOY-1512: main 1344a9e61 = controller ABI 101 (CTRL-155..159 levers + CTRL-159 A2 batched VAL hold read), venv wheel ABI 101, private site wnn7/site101. Window: CTRL-159 batched probe ('QW C159P' lines, logs/controller/ctrl159/) then marker BATCHED_PROBE_DONE releases C150X (re-armed pid 17209 via wait_marker_then.sh; ctrl150-n5, ABI 99, TWTMS s4|s5). Chain (all from main, ABI 101, 'QW C15xQ' lines): C150X -> C155Q (9: A1 TWTMA --ctbr-absolute-banks T,R,P | A3 TWTMU --delta-max 0.3 | A2 TWTML --dagger-label-delta --obs-ctbr-sp-prev, s1..s3) -> C157Q (3) -> C156Q (3) -> C158Q (3; W2 marker picks ctrl158 vs ctrl158_twtm) -> C159Q (6: A1 TWTMG --select-hold gate | A2 TWTMF + --select-hold-pool full, interleaved s1..s3). Line 2 per lever = the arm's hypothesis from its prereg (docs/ctrl15[5-9]_*_prereg.md); every arm paired vs TWTM sN. If logs/controller/ctrl159/BATCHED_PROBE_FAIL exists, C159Q A2 is OFF (report to main).
AS OF 14/12/2026 14:15 EST — CTRL-152 n=3 read done (C152Q DONE 14:04); Luiz "let's go to n=5" -> Amendment 1 (c7745914e): C152X = TWTMW2 s4, s5 ONLY (TWTM s4/s5 flew in C149X), paired vs TWTM s4/s5, launcher pid 65147 waits 'C150Q DONE queue' ('QW C152X' / 'C152X' lines). C150Q (CTRL-150 A2 TWTMS twin share = TWTM + --rf-twin-share R=0.5,P=0.5, parent ALONE, 3 runs s1..s3 seed-major, ABI 99, ~5.7 h) launched 14:07 (it was already in its gate) — paired vs TWTM sN. Line 2 for C150Q: 'gt_l2bnmp_mocap_trpl2h5otb10twtms sN (CTRL-150 A2: is the twin dilution what amplified the 1.5-3 Hz roll limit cycle (hold steady/err down, T=3.5 held))'; for C152X: 'gt_l2bnmp_mocap_trpl2h5otb10twtmw2 s4|s5 (CTRL-152 Amendment 1: n=5 extension of the stiff teacher)'. Tick rows: base, prev base, 2a, TWTMW2, TWTMS. The TWTMW2 verdict waits for s5.
AS OF 13/12/2026 21:10 EST — LIVE TREE = main (WNN-17/18). /Users/lacg/wnn is checked out on `main`; the integration branch controller-grid-orchestrator-unification and the main-merge worktree are RETIRED (commit and push straight to main). IDS worker ABI 36 (the cron text's 'ABI 34' is stale), dashboard WNN-17 build (YAML only). IDS block counts exclude controller flows with BOTH patterns: config_json not like '%"architecture_type":"controller"%' AND not like '%architecture_type: controller%' (configs are YAML since DEPLOY-1212). WNN-18 in progress: C149X / C152Q UNQUEUED while ctrl149-152 merge into main as one controller ABI 99 (private site wnn7/site99); they re-queue from main after the flag-off lineage gate (after C151Q s3). Standing rule: an experiment's code is in main (flag-off, gated) before its first seed flies.
AS OF 13/12/2026 16:10 EST — CTRL-149 A1 TWTMC n=3 AMBIGUOUS -> Amendment 1 n=5 (Luiz ~16:05). Queue: C151Q (CTRL-151 A3 TWTMH, ABI 98, flying) -> C149X (TWTM s4, TWTMC s4, TWTM s5, TWTMC s5, ABI 94, spec ctrl149_n5.toml on ctrl149-inner-cuts 467d72105; launcher pid 42944, 'QW C149X' / 'C149X' lines) -> C152Q (launcher re-armed pid 42951, waits 'C149X DONE queue'; old 90317 stopped). Line 2 for C149X: 'gt_l2bnmp_mocap_trpl2h5otb10twtm[c] s4|s5 (CTRL-149 Amendment 1: n=5 extension of A1 inner cuts; TWTM base s4/s5)'. TWTMC paired vs TWTM sN; read through a reader carrying the '+ref-own' skip (origin/ctrl152-stiff-teacher 37406b826) until it merges into live. CTRL-150 A2 waits for the n=5 verdict.
AS OF 12/12/2026 (deploy-1212; true from the deploy's 'DONE deploy-1212' line in logs/ids/deploy1212/deploy.log, any '!!' there = one '!!' tick line) — WORKER ABI 36 (IDS-97 connectivity prior = 35 + WNN-15 b IDS reward refine = 36, both default-off, flag-off bit-identical to 34): the IDS BLOCK prints `ABI 36`. CONTROLLER ABI 93 (CTRL-146 path tasks 90, CTRL-147 teacher-free 91, WNN-15 a2 arm G 92, CTRL-147 R2 93). DASHBOARD YAML ONLY: every API response is application/yaml, a JSON request body gets HTTP 415, flows.config_json and every document column are YAML text — controller flows are excluded with `config_json not like '%architecture_type: controller%'` (the old JSON-text clause is gone: verify_yaml_migration PASSED at the deploy); never json_extract on a document column (python -m wnn.dashboard_api.yaml_sql / yaml_extract). Research files are YAML (.yaml / .yaml.gz; wnn.io.research_yaml still reads an unconverted .json). TRACKING BASE = OTB10TWTM: the tick labels it 'OTB10TWTM (base)' and TRPL2H5OTB10 '(prev base)'; tables gained RMSExyz beside RMSExy (track) and KB / params / min in the all-in size block (MLP rows: params + KB + training minutes). The deploy posts the 12 IDS-97 flows (IDS97-P / -P48 / -Pshuf ciciot + IDS97-CP100 cicids) behind the queue: IDS BLOCK cohorts add `IDS97 n/12`. After the deploy, CTRL-146 path reads run from logs/controller/ctrl146/path_reads_yaml.sh ('C146' lines, ends 'C146 DONE'), then the SF-PPO scoring (waiter 23316).
AS OF 12/12/2026 06:10 EST — CTRL-145 CLOSED: 2b TRPL2H5OTB10TWTM ADOPTED as the tracking base (Luiz 12/12), 2a TWT NOT ADOPTED. Future arms pair vs TWTM sN; the tick table still labels TRPL2H5OTB10 '(base)' until the relabel at the WNN-12 deploy window — read TWTM as the base. C145Q DONE 11/12 22:36; TSTB backfill (MLP rows) then CTRL-146 path reads (launcher 23308) then SF-PPO scoring (waiter 23316, training s1..s5 now). No phased_ga flying is expected until CTRL-147 G arms (being designed as substrate-agnostic plugs).
AS OF 11/12/2026 18:50 EST — IDS-97 RF PRIOR (Luiz 18:10 'go with the RF prereg, P48 = compression'; prereg docs/ids97_rf_prior_prereg.md FROZEN fc632c36): waiter logs/ids/ids97_prior/swap_then_queue.sh (PID 71774, PPID 1; log swap_then_queue.log, ANY '!!' line = one '!!' tick line) swaps the worker to ABI 35 when 7752 ends (worker PID changes — print the new one; 7765 may show one requeue, expected), commits + merges ids-rf-prior, then posts 12 flows: IDS97-P / IDS97-P48 / IDS97-Pshuf (ciciot hosts 7741/7748/7750, seed-major) + IDS97-CP100 (cicids 7747/7749/7751; Amendment 1) behind 7765-7770; the waiter log line says "POSTED 9" (stale literal, the script posts 12). After 'swap DONE' the IDS BLOCK prints `ABI 35` (the cron text's 'worker ABI 34' is stale from then on).
AS OF 11/12/2026 14:10 EST — W11Q FSN arms (FSM12 / FSDF / FS) NOT ADOPTED (Luiz 11/12 ~14:05), removed from the tick; base stays TRPL2H5OTB10. 10:00 — W11Q DONE 07:20 (7 runs; FS s2/s3 dropped, FS == FSDF at this config). C145Q FLYING = CTRL-145 arms 2a OTB10TWT (--train-tw-tail-mix 0:1.7:0.3:2.5) and 2b OTB10TWTM (2a + --train-mass-jitter 0.38; label 'train mass ±38 %': TEST not OOD on mass), controller ABI 89, s1..s3 seed-major (6 runs ~13 h), paired vs TRPL2H5OTB10 sN; driver pid in 'C145Q armed' line, out logs/controller/ctrl145/driver.out. Line 2: 'gt_l2bnmp_mocap_trpl2h5otb10twt[m] sN (CTRL-145 2a/2b: does T/W-tail training cut the T=3.5 high-T/W climbs)'. Tick rows: base + TWT / TWTM only (all-in AND track blocks; labels in scripts/ctrl_seed_table.py); AZ / AZF / AZFC rows dropped (CTRL-144 closed). IDS-95: graft waiter v4 (69519) holds 7752 paused until the cicids grafts (after 7751) finish — expected. ANY new result = the WHOLE tables verbatim (Luiz 11/12), incl. scripts/ids95_tick_table.py.
AS OF 10/12/2026 16:30 EST — CTRL-144 CLOSED: A+B(a) OTB10AZF and A+B(c) OTB10AZFC NOT ADOPTED at n=3 (Luiz 16:05, no n=5; Plane comment posted). TRPL2H5OTB10 stays the base. Waiter 10543 resumed -> W11Q (WNN-11 FSN arms OTB10FSM12 / OTB10FSDF / OTB10FS, n=3 each, paired vs TRPL2H5OTB10 sN; 'W11Q' lines; ~27 h) behind its --gate (gate flying 16:29). Line 2 for W11Q: 'gt_l2bnmp_mocap_trpl2h5otb10fs* sN (WNN-11 <variant>: does a feature-specialised wiring prior cut T=3.5 track-fails)'. Tick rows OTB10AZ / OTB10AZF / OTB10AZFC stay until W11Q's first END, then drop to base + FSN arms. IDS-95: graft waiter v1 (62703) died 14:04 (queued->pending is not an allowed dashboard transition; nothing held). Luiz 16:40 chose option 2 (grafts right after each dataset): v3 logs/ids/ids95_grafts/graft_waiter_v3.sh (PID 67423, same graft_waiter.log; ANY new '!!' = one tick line; the 14:04 pair is known) HOLDS 7751 + 7752 as 'paused' (16:43, pause_requested 0) -> when 7750 completes: host stage + combine + 6 ciciot grafts -> release 7751 -> its grafts -> release 7752. 7751/7752 'paused' in the IDS BLOCK = EXPECTED, not a stall. Standing (Luiz 10/12): never leave the controller idle while something is queued.
AS OF 10/12/2026 08:10 EST — CTRL-144 arm A OTB10AZ NOT ADOPTED standalone (Luiz 10/12, n=3: hold + T=15 better, T=3.5 worse 2/3, +32 % fails/seed). It stays in the tick as arm B's parent; the A+B package (OTB10AZF / OTB10AZFC) is judged on the whole vector at C144B end. TRPL2H5OTB10 stays the base.
AS OF 09/12/2026 17:40 EST — QUEUED AFTER C144Q (Luiz 09/12 17:10 'queue arm B and the FSN arms after C144Q'; 17:40 'freeze both'): waiter logs/controller/ctrl144b/queue_after_c144q.sh (PID 10543, PPID 1; 'C144BW' lines in ctrl48/runs.log; ANY NEW 'C144BW !!' = one '!!' tick line — the two at 22:34Z were false starts, already explained by the 22:35Z note line). On C144Q DONE: merge origin/ctrl144b-thrust-err (arm B, controller ABI 88, commit ad9096a2) into the live branch, install the ABI-88 controller wheel (wheels_ctrl144b, sha e49065f8), then C144B = CTRL-144 arm B in two versions, OTB10AZF (A + --obs-thrust-err, data-placed cuts) and OTB10AZFC (same + --obs-thrust-err-cuts fixed above IMU noise; Amendment 2, Luiz 18:20), interleaved, 6 runs ~15 h (n=3 each, paired vs OTB10AZ sN AND TRPL2H5OTB10 sN; 'C144B' lines) behind its --gate, then W11Q = WNN-11 FSN arms OTB10FSM12 / OTB10FSDF / OTB10FS (n=3 each, seed-major, paired vs TRPL2H5OTB10 sN; 'W11Q' lines, ~27 h) behind its --gate. After the merge the IDS BLOCK is unchanged (controller-only wheel). Tick rows OTB10AZF / OTB10FSM12 / OTB10FSDF / OTB10FS added. Line 2 for C144B: 'gt_l2bnmp_mocap_trpl2h5otb10azf sN (CTRL-144 arm B: does the thrust-reference error also fix the lobe sinks)'; for W11Q: 'gt_l2bnmp_mocap_trpl2h5otb10fs* sN (WNN-11 <variant>: does a feature-specialised wiring prior cut T=3.5 track-fails)'.
AS OF 09/12/2026 17:05 EST — C144Q FLYING (CTRL-144 arm A OTB10AZ = OTB10 + --obs-accz-twin 6.91:9.56:10.81:14.71 + vz twin reach 1.2; spec experiments/controller/ctrl144.toml, prereg docs/ctrl144_tbank_ranges_prereg.md FROZEN; driver PID 59865, log logs/controller/ctrl144/driver.out, 'C144Q' lines in ctrl48/runs.log; tags _a87_; n=3 seed-major s1..s3 ~2.5 h each, paired vs TRPL2H5OTB10 sN, whole vector; DONE ~00:30 EST 10/12). CONTROLLER ABI 87 INSTALLED (WNN-11 merged into the live branch; wnn11.toml --gate PASS; ctrl144 lineage gate PASS; ABI-86 rollback = wnn7/site86_ctrl131). Line 2: 'gt_l2bnmp_mocap_trpl2h5otb10az sN (CTRL-144 arm A: does ranging the thrust-state rows cut T=3.5 track-fails)'. Tick arms: TRPL2H5OTB10 (base) | OTB10AZ | TRPL2H5OT | TRPL2H5O (prev base). Secondary read after s3: crash-onset decomposition (python -m wnn.control_bench.probes.crash_onset / crash_onset_report, prereg section). IDS worker swap to the 203a2851 worker wheel (ABI 34, BIT-IDENTICAL) armed on flow 7748 (watcher PID 98902, logs/ids/ids_swap5.log, marker logs/ids/worker_swap_wnn11.json; '!!' = one '!!' tick line); after it: worker PID changes, print the new PID.
AS OF 09/12/2026 16:50 EST — CTRL-143 OTB10N384B26 NOT ADOPTED (Luiz 09/12, n=3: hold better on the means, T=3.5 tracking worse on s2/s3); dropped from the tick table. C142Q complete; TRPL2H5OTB10 stays the base. Next: controller ABI 87 install (WNN-11, flag-off gate) then CTRL-144 arm A C144Q (OTB10AZ row in the tick).
AS OF 09/12/2026 15:10 EST — CTRL-142 OTB10N512 NOT ADOPTED (Luiz 09/12, n=3: best hold, T=3.5 tracking better only on s1); dropped from the tick table. TRPL2H5OTB10 stays the base. C142Q last run = CTRL-143 N384B26 s3. Next controller lever = CTRL-144 T-bank input ranges (acc_z centred on g, wider vz, maybe a thrust-reference feature; spec by flight-dynamics). WNN-11 feature-specialised neurons on branch wnn11-feature-specialisation (controller ABI 87, not deployed; arm-1 prior p1b_nmi_v1).
AS OF 09/12/2026 07:05 EST — CTRL-137 OTB10N384 and CTRL-138 OTB10B26 NOT ADOPTED (Luiz 09/12, n=3: T=3.5 tracking lower on every seed vs TRPL2H5OTB10). Both dropped from scripts/ctrl_tick_table.sh (hold + track rows). TRPL2H5OTB10 stays the base. Live lever C142Q (CTRL-142 OTB10N512 | CTRL-143 OTB10N384B26, n=3, paired vs TRPL2H5OTB10 sN). Tick controller arms: TRPL2H5OTB10 (base) | OTB10N512 | OTB10N384B26 | TRPL2H5OT | TRPL2H5O (prev base) + MPCOF/rivals.
AS OF 08/12/2026 20:45 EST — IDS-95 GRAFT WAITERS (Luiz 08/12: build scripts + waiters, option (b); Amendment 1 approved ~19:05): logs/ids/ids95_grafts/host_stage_waiter.sh (host stage per E host as it completes) and graft_waiter.sh (holds 7751+7752 pending when 7750 STARTS; on 7750 done: combine ciciot + post 6 grafts; re-queues 7751 after them; on 7751 done: cicids, then re-queues 7752; NO POCKET or any failure releases every held flow). Logs host_stage.log / graft_waiter.log in that dir: any '!!' = one '!!' tick line. 7751/7752 showing 'pending' while 7750 runs is EXPECTED (not a stall).
AS OF 08/12/2026 17:20 EST — OVERNIGHT CONTROLLER QUEUE (Luiz 08/12 ~17:10 'go with both'): C142Q (spec experiments/controller/ctrl142.toml, ABI 86, tree 59785b2b) = CTRL-142 OTB10N512 (OTB10 + --grid-output-neurons 512) and CTRL-143 OTB10N384B26 (OTB10 + 384 neurons + --grid-bits 26), n=3 seed-major, paired vs TRPL2H5OTB10 sN. Launched by logs/controller/ctrl142/waiter.sh after 'C137Q DONE' (~00:45 EST 09/12; log logs/controller/ctrl142/waiter.log, '!!' = nothing launched = one '!!' tick line). Tick arms add OTB10N512 | OTB10N384B26.
AS OF 08/12/2026 11:55 EST — CTRL-136 TRPL2H5OTB10 ADOPTED as the tracking base (Luiz 08/12 ~11:45, n=3); CTRL-135 OTB28 NOT ADOPTED. Live controller lever: C137Q (spec experiments/controller/ctrl137.toml, ABI 86, tree 59785b2b) = CTRL-137 OTB10N384 (OTB10 + --grid-output-neurons 384) and CTRL-138 OTB10B26 (OTB10 + --grid-bits 26), n=3 seed-major, paired vs TRPL2H5OTB10 sN. Tick controller arms: TRPL2H5OTB10 (base) | OTB10N384 | OTB10B26 | TRPL2H5OT | TRPL2H5O (prev base) + MPCOF/rivals (OTB28, TRPL2H5 dropped).
AS OF 08/12/2026 07:20 EST — TICK TABLES (Luiz 08/12): (1) every table is printed ONLY when it changed (unchanged = one line 'tables unchanged since HH:MM'); a change = paste the FULL table verbatim, never fragments or hand-made delta tables. (2) discarded arms are OUT of the tick: controller keeps TRPL2H5O (base) | TRPL2H5OT | TRPL2H5OTB28 | TRPL2H5OTB10 | TRPL2H5 (prev base) + MPCOF/rivals (OI, OF, B10, TRPL2, H5V, H5A, TRL2* dropped; scripts/ctrl_tick_table.sh); IDS width table keeps E | G | GW (RA, RW, A, AB dropped). (3) NEW table `python3 scripts/ids95_tick_table.py` (IDS-95 E hosts on ciciot / cicids vs 5-seed RF/XGB, val_cal + fixed0 columns) — save to $CLAUDE_JOB_DIR/tmp/tick_ids95.txt, paste only when changed. Live controller lever: CTRL-135/136 C135Q (OT + grid-bits 28 | OT + b10, n=3, ABI 86).
AS OF 01/12/2026 19:30 UTC — (1) CTRL-101 ABI-78 INSTALL WAITER ARMED (Luiz 01/12 'install overnight with the fail-safe script'): logs/controller/ctrl101/install_abi78_after_c102.sh (PID 41674, PPID 1; out logs/controller/ctrl101/install_abi78.out) waits for 'C102Q DONE', then: merge main into ctrl101-tracking -> full cargo test -> determinism gate (flag-off 78 x2 vs 76, base = the a76 h2 s1 .out) -> maturin develop controller only -> python layout + ctrl101 suites -> merge ctrl101-tracking into the main tree + push. 'C101I:' lines in ctrl48/runs.log; 'C101I: !! REFUSED' = one '!!' tick line (the ABI-76 wheel is restored); 'C101I: DONE' = controller ABI 78 live. It launches NOTHING. (2) IDS-86 FLYING: flows 7645-7655 (IDS86-*), width table now shows E | G | RA | RW; after 7654/7655 complete, post their RA/RW controls with scripts/ids86_queue_graft_flows.py --later --post --source 20424=7654 --source 20425=7655.
AS OF 01/12/2026 14:50 UTC — WNN-3 DEPLOYED (Plane WNN-3, all known live-code bugs fixed): WORKER ABI 34 (worker PID 22078; swap at idle, nothing interrupted; E re-score on 7591-7593 identical ABI 33 vs 34; live IDS pin 6/6 digests identical) and CONTROLLER ABI 76 (both venvs; l2bnmi_s1 all-in 10 s bit-identical to the ABI-75 cache). IDS BLOCK prints `ABI 34`. CTRL-88 part 2 (tuned-teacher arm) now targets controller ABI 77.
AS OF 01/12/2026 12:15 UTC — CTRL-80 option 3 (per-bank connection widths) CLOSED: PARKED, NOT PURSUED (Luiz 01/12). WIP 929e8d9d was ABI 64-66 on the old l2b base (base since l2bnm -> l2bnmi -> l2bnmp, ABI 75), never built or reviewed, its tests hang (narrow_maps loop). Code kept on branch ctrl80-perbank-width (pushed to origin); scratch worktree removed; the 28/11 agent was stopped. Restart only if a readout points back at yaw-bank capacity.
AS OF 01/12/2026 11:45 UTC — (1) TICK SHOWS ONE CONTROLLER TABLE (Luiz 01/12): only `scripts/ctrl_tick_table.sh --pos-sensor mocap`. (2) IDS SMOKE CONFIRMATION + SWAP 4 RE-ARMED (Luiz 01/12 'yes'): the 30/11 smoke '!!' = 5/23 grid_search running-best rows differed (cache OFF 7642 vs ON 7643); test_summaries 15/15 + GA rows identical, final grid row identical. Flow 7644 (cacheoff2) repeats 7642 with the cache OFF; waiter ids-swap4/confirm_then_swap.sh (PID 80885) logs the verdict to logs/ids/ids_smoke2_confirm.log (scripts/ids_smoke2_confirm.py --verdict) and on CONFIRMED runs ids-swap4/run.sh with SMOKE_LOG=that log (run.sh v1 kept as run.v1.bak). '!!' in either log = one '!!' tick line. (3) Hung `cargo test ctrl80_bank_width` (PID 72003, 3 days, ~3 cores) KILLED 01/12: test helper narrow_maps loops forever (CTRL-80 task note).
AS OF 01/12/2026 04:10 UTC — NEW BASE = l2bnmp (Luiz 30/11 ~23:05 EST, after CTRL-99 n=10): l2bnm + --teacher-privileged --teacher-drop-infeasible on the l2bnmi integrals recipe as flown (tags _a73_/_a74_ …_gt_l2bnmp_full_sN). n=10 all-in 10 s: err 0.890 (tie vs l2bnmi 0.888), steady 0.827 vs 0.910, pos 0.259 vs 0.498 (better 10/10), fails 1 vs 6; rule A missed by one seed (err lower 5/10), B/C/D pass — Luiz overruled on the whole vector. l2bnmiz NOT adopted (A 4/10). l2bnmi = previous base. Future arms pair vs l2bnmp sN. Tables: ctrl_seed_table.py row 1 = "l2bnmp (base)"; scripts/ctrl_tick_table.sh keeps l2bnmp (base) | l2bnmi | l2bnmiz (DR). The CTRL-100 mocap block (l2bnmp + l2bnmiz s1-s5) is unchanged.
AS OF 01/12/2026 01:45 UTC — IDS SWAP 4 ARMED (Luiz 30/11 ~20:45 EST: one swap 31->33): waiter /Volumes/20260401-WDBlack-SN850X-2TB/ids-swap4/run.sh (PID 41005, log logs/ids/ids_swap4.log; any '!!' = one '!!' tick line) SUPERSEDES swap 3 (PID 72487 stopped, nothing swapped). After the swap-2 smoke PASS + worker idle it installs worker ABI 33 (origin/ids86-graft-phase 398a152e = IDS-83 mixed-width fix + IDS-86 graft phase; .so sha 887dfe8e…) + its patch, then restarts the dashboard on the IDS-86 binary (Graft phase type; health-checked, old binary restored on failure), commits, pushes. Queues NOTHING. After 'swap 4 DONE' print `ABI 33` in the IDS BLOCK. IDS-86 flows (unswr graft on 7591-7593 + E r20424/25, unswt exploratory) go in via POST /api/flows only after a human check. Controller: install waiter v2 PID 30914 (fail-safe, rolls back to ABI 74) then mocap block waiter PID 43903 ('C100Q' lines).
AS OF 01/12/2026 00:15 UTC — CTRL-100 MOCAP BLOCK ARMED (Luiz 30/11 ~19:05 EST; prereg docs/ctrl100_mocap_retrain_prereg.md). Order tonight: CTRL-99 finishes (~23:05 EST) -> the ABI-75 install waiter (install_after_q99.sh, 'C100 ...' lines: merge origin/ctrl100-pos-sensor, maturin, flag-off PASS, push, final 'DONE' line) -> waiter logs/controller/ctrl100/arm_after_c100.sh ('C100Q waiter armed' / 'C100Q DRY PASS' / 'C100Q HOLD: why' = one '!!' tick line, nothing launched) -> driver logs/controller/ctrl100/queue_mocap.sh ('C100Q' lines, ends 'C100Q DONE', abort 'C100Q ABORT: why'). WHAT FLIES OVERNIGHT: (1) rivals re-scored under lab mocap (all-in 10 s + pos sensor mocap, nice 15): MPCOF eq-info row B, est-fed (mpcofA), PID, LQI -> 'C100Q RIVAL <k>' lines; (2) then 10 retrains, seed-major, one at a time, ABI 75, nice 5: l2bnmp s1, l2bnmiz s1, l2bnmp s2, ... l2bnmiz s5 (NO l2bnmi), tags C-S2-d_wposx2_a75_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_<arm>_mocap_full_sN; recipe = the flown a73 <arm>_sN + the six mocap sensor flags (= PRESETS['mocap']); ~1-1.2 h each -> DONE ~10:00-12:00 EST 1/12. After each END rc=0: 'C100Q ALLIN <tag> (all-in 10 s + pos sensor mocap)' (allin.py --pos-sensor mocap + allin_pos.py; cache <k>__all+pos-mocap-<hash>__10s.*, beside the perfect-sensing caches). NO latency curve for l2bnmiz (score97 has no pos-sensor support) — say so if asked. Line 2: 'gt_<arm>_mocap sN (lab-mocap sensing: what do the candidates lose with realistic position sensing)'. Show the C100Q progress (rivals done k/4, retrains done n/10, the flying tag, latest ALLIN). TABLE for the mocap read: `python3 scripts/ctrl_seed_table.py --experiment all-in --pos-sensor mocap` (reference + rivals + '<arm> mocap' rows from the mocap cache, each paired by seed with '<arm> perfect' from the standard cache; seeds 1-5). The standard perfect-sensing table (`--experiment all-in`) stays as is for CTRL-99. Stop: touch logs/controller/ctrl100/stop_after_sN; drop an arm: touch logs/controller/ctrl100/skip_<arm>. No adopt rule: Luiz judges the whole vector.
AS OF 30/11/2026 15:30 UTC — SENSING STANDARD DECIDED (Luiz 30/11): the controller all-in standard will use LAB MOCAP position sensing (delay ~1 control step ~10-11 ms, position noise ~1 mm, velocity noise ~0.01 m/s, sources docs/position_sensor_params_sources.md: Preiss 2017 + Vicon spec); ONBOARD (Flow deck: vel noise 0.075 m/s, alt 2 cm @40 Hz, integrated drifting position) = a STRESS test for final winners only, judged on attitude / fails / velocity, position reported as sensor-limited. Implementation = CTRL-100 (branch ctrl100-pos-sensor, controller ABI 75, in progress); install at the first controller idle AFTER CTRL-99 (~01:00 EST 1/12), then every row (WNN arms retrained with the sensor model, rivals incl. MPCOF row B re-scored) moves to the mocap standard. Until then the table stays perfect-sensing — say so when quoting position.
AS OF 30/11/2026 12:30 UTC — Luiz 30/11 ~07:10 EST: (1) CONTROLLER ABI 74 INSTALLED (merge 04cb19ad + comment fix 0b69d044; both venvs report 74). (2) CTRL-99 FLYING: l2bnmi (pairing base) + l2bnmp + l2bnmiz, seeds 6-10, seed-major (s6: i, p, iz; s7; ...), ABI 74, tags _a74_; driver logs/controller/ctrl99/queue_n10.sh ('Q99' lines, ends 'Q99 DONE queue ['), prereg docs/ctrl99_n10_extension_prereg.md. READ POINT at n=7 (after s7, ~14:00 EST) and n=10 (~01:00 EST 1/12): rules A-D (majority 4/7, 6/10) per candidate vs l2bnmi + the whole vector; Luiz picks the base. touch logs/controller/ctrl99/stop_after_s7 stops after s7. Line 2: 'gt_<arm> sN (n=10 extension: base candidates l2bnmp / l2bnmiz vs l2bnmi)'. l2bnmiz ENDs also log a latency curve. Table default seeds 1-10. (3) IDS-79 E500 NOT ADOPTED (Luiz agreed): s2 lost to E; 7641 (s3) completes for the record. The controller stacked arm l2bnmpiz STOPPED at n=3 by rule. CTRL-97 done.
AS OF 29/11/2026 22:45 UTC — (1) CONTROLLER: stacked arm l2bnmpiz (l2bnmi + DR flags + privileged teacher; CTRL-97 Amendment 3) s1-s3 after l2bnmiz s4-s5 (waiter logs/controller/ctrl97/wait_then_pz.sh PID 31021, 'Q97c' lines); then 'Q97c RULE PASS|STOP ...' from ctrl97/stack_rule.py: PASS = no worse than the worse parent (l2bnmiz, l2bnmpi) on every column mean + fails <= worse parent +1 -> s4-s5 fly automatically; STOP = stays n=3. Line 2: 'gt_l2bnmpiz sN (DR + privileged teacher stacked: do the two routes to the position gain add up)'. Table row 'l2bnmpiz (DR+priv)'. (2) IDS: swap waiter RE-ARMED as PID 35098 (supersedes 77924; nothing had swapped) with a SMOKE step: after the swap it queues SMOKE2-unswr-...-cacheoff / -cacheon (scripts/queue_ids_smoke_swap2.py; caps [100,50], tiny budget, same seed), they run after 7641 and BEFORE the four restarts; '--compare' must say BIT-IDENTICAL for iterations and test_summaries, else '!!' and the four are not restarted. Smoke flows are never results; IDS BLOCK cohorts line adds `SMOKE2 n/2` while they exist.
AS OF 29/11/2026 22:15 UTC — Luiz 29/11 ~17:05 EST: YES to both — l2bnmpi KEEPS its s4/s5 (no skip file), and l2bnmiz goes to n=5 (CTRL-97 Amendment 2). Waiter logs/controller/ctrl97/wait_then_iz45.sh (PID 13813, PPID 1) starts Q97_QUEUE='l2bnmiz:4 l2bnmiz:5' after the CTRL-98 block's own DONE line and no controller running ('Q97b' waiter lines, then the usual 'Q97' driver lines; 'Q97b HOLD' / 'Q97 ABORT' = one '!!' line); references = CTRL-98's l2bnmi s4/s5. Order now: CTRL-98 six runs (l2bnmi s4 flying since 21:08 UTC) -> l2bnmiz s4, s5 -> THEN install controller ABI 74 at idle. Line 2 for them: 'gt_l2bnmiz s4|s5 (n=5 extension of the WNN DR arm)'.
AS OF 29/11/2026 18:15 UTC — IDS SWAP 2 ARMED (Luiz 29/11: build the vote cache + per-class cap, replace the worker before the next flow). Waiter /Volumes/20260401-WDBlack-SN850X-2TB/ids-swap2/run.sh (PID 77924, PPID 1, log logs/ids/ids_swap2.log; '!!' = one '!!' tick line) SUPERSEDES the IDS-81 waiter (83100 killed, nothing swapped). At the 7640->7641 boundary worker_swap.py installs ONE wheel (worker ABI 31, .so sha256 40fc2ae3…, branch ids-swap2-deploy c9111c83 = HEAD + IDS-81 batch + ids_neuron_cache [default OFF] + max_neurons_per_cluster [default unset]) + its Python patch, verifies, commits the patch; after 7641 completes + idle it restarts 6433 6438 7535 7549 from zero (IDS-81 plan). Evidence: focused diff review GO (flag-off identical); worker suite 243/0/2; live-config pin digests identical; controller same-ABI pin (live vs patched Python, ABI 73) IDENTICAL. After the swap print `ABI 31` in the IDS BLOCK and report: new worker PID, whether 7641 was caught by the stop (then check it restarted from its beginning). 7641 runs with both params unset (paired with s1/s2). STILL TO DO after the swap: dashboard rebuild + restart (IDS-81 a), smoke flow for caps + cache, then PLAN the experiments with Luiz (per-class cap arms [500,250] / [250,500], duplicate-neuron check; mixed-width cache support = follow-up needing a slot-drop counter).
AS OF 29/11/2026 16:10 UTC (b) — CTRL-98 ARMED (Luiz 29/11 ~11:10 EST): l2bnmi / l2bnmp / l2bnmpi to n=5 (s4, s5; seed-major l2bnmi s4, l2bnmp s4, l2bnmpi s4, then s5). Order: CTRL-95 s3 -> CTRL-97 l2bnmiz s1-s3 -> CTRL-98 (6 runs, ~1 h each). Waiter logs/controller/ctrl98/wait_then_q98.sh (PID 79205, PPID 1; re-armed 12:00 EST after the first fired early on its own log line — nothing flew) starts logs/controller/ctrl98/queue_n5.sh after 'Q97 DONE' ('Q98' lines in ctrl48/runs.log, ends 'Q98 DONE'; 'Q98 HOLD'/'Q98 ABORT' = one '!!' line). Prereg docs/ctrl98_n5_extension_prereg.md: reference = the flown l2b sN (a63) + the arm flags; checked against the flown s3 twin byte for byte. Drop an arm: touch logs/controller/ctrl98/skip_<arm> (intended for l2bnmpi if its s3 disappoints — Luiz wants to see s3 first). l2bnmiz n=5 = Luiz's call after its s3. Table default seeds now 1-5 (s4/s5 columns show '–' until flown). Line 2 while Q98 flies: 'gt_<arm> s4|s5 (n=5 extension: does the s1-s3 read hold at n=5)'. ABI 74 review = GO (552/0/29); install at the first controller idle AFTER Q98 DONE (all queued runs pin ABI 73).
AS OF 29/11/2026 16:10 UTC — CTRL-97 MLP fairness running (detached): DR-trained MLPs a/b/c s1-3 (ETA ~12:30-13:00 EST), capped a/c scoring + latency curve 0-12 ms (ctrl97/data/latency_curve.csv, ETA ~16-18 EST), capped b on the UNPACKED ABI-74 wheel (branch ctrl97-mlp-width 537e97d6/958fe010, lanes B1-B6, ETA ~16:30-17:30 EST; NOT installed, needs independent review then install at idle; mlpb_s1 flag-off 73-vs-74 compare PID 70957 still running -> check /Volumes/20260401-WDBlack-SN850X-2TB/ctrl97w/flagoff/). WNN DR arm l2bnmiz s1-3 waiter PID 55467 starts after 'Q95 DONE'. Base = l2bnmi. Tables: python3 scripts/ctrl_seed_table.py --experiment all-in (10 s) and scripts/ids_width_tick_table.py (arms on rows).
AS OF 29/11/2026 13:30 UTC — BASE = l2bnmi (ADOPTED by Luiz 29/11): l2bnm + `--integral-leak 0.9995` (real roll/pitch integrals); tags s1/s2 `C-S2-d_wposx2_a70_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmi_full_s{1,2}` (ABI 70), s3 `…_a73_…_gt_l2bnmi_full_s3`. l2bnmr and l2bnmri NOT adopted (shown for history). NEXT BLOCK = CTRL-95 l2bnmpi = l2bnmi + `--teacher-privileged --teacher-drop-infeasible`, s1-s3, one at a time, paired vs l2bnmi sN (prereg docs/ctrl95_privileged_on_integrals_prereg.md; driver logs/controller/ctrl95/queue_pi.sh, 'Q95' lines in ctrl48/runs.log, ends 'Q95 DONE'; dry run logs/controller/ctrl95/dry_run_2911_abi73.txt 3/3; tags `…_a73_…_gt_l2bnmpi_full_sN`). START CONDITION: detached waiter logs/controller/ctrl95/wait_then_queue.sh (PID 58102, PPID 1) starts the driver once the l2bnmp s1 RE-FLY (Q94b, flying since 12:39 UTC) has its END in runs.log, its all-in 10 s score landed (ctrl83/data/l2bnmp_s1__all__10s.json with pos_ok) and no controller runs; re-fly END rc != 0 -> 'Q95 HOLD' line, nothing starts (= '!!'). (A 13:24 'Q95 HOLD' line is VOID: the first waiter read the old rc=1 END; fixed + re-armed 13:25.) Each END: the driver runs ctrl83/allin_after_end.sh <tag> (all-in 10 s, pos both ways) -> 'Q95 ALLIN <tag> (all-in 10 s) rc=..: <row>'. Read = rules A-D on all-in 10 s vs l2bnmi sN (C proportional, +5 % total fails); MPCOF eq-info = comparator. TABLE COMMAND (verbatim every tick): `python3 scripts/ctrl_seed_table.py --experiment all-in` — rows: MPCOF eq-info ref, l2bnmi (base), l2bnmpi, l2bnmp, l2bnm (previous base), l2bnmr, l2bnmri, then est-fed / PID / LQI and the MLP rows. Tick line 2 while it flies: 'gt_l2bnmpi sN (privileged teacher on the l2bnmi integrals: better labels + true integrator close steady/fails gap)' + progress.
AS OF 29/11/2026 03:15 UTC — THE STANDARD IS ALL-IN AT 10 s (Luiz 28/11 ~22:00 EST; supersedes the 120 s horizon of the two entries below). Same cell `all`, same 35 TEST units x 100 eps; only the horizon is 10 s (Molchanov 2019, Crazyflie 10 s hover; literature 5-50 s: Zhang 2022 5 s, L1Quad 2023 5 s, RAPTOR 2025 50 s). TABLE COMMAND (verbatim every tick): `python3 scripts/ctrl_seed_table.py --experiment all-in` (default 10 s; header 'experiment: all-in, 10 s (THE standard)'). allin_after_end.sh / allin.py / allin_pos.py default to 10 s, so the Q94 driver's after-END readout is 10 s (its log line still says 'all-in 120 s' — a stale literal in the flying queue_v73.sh, not edited while it runs). Every controller re-scored at 10 s, pos both ways: l2bnm s1-3, l2bnmi s1-2, l2bnmr s1, MPCOF eq-info (row B), est-fed, PID, LQI, MLP (a) s1-s2; new arms/seeds as they land. The 120 s caches stay as HISTORY (`--horizon 120`), never shown by default. ENDURANCE = all-in at 50 s (RAPTOR), FINAL WINNERS ONLY, never a normal arm (`--horizon 50`; not scheduled). MLP arm (c) = 2x366 (144,940 params = 579,760 B fp32 = the l2bnm s1-s3 mean compact pef64 size, equal memory; (b) 2x574 = the loose 4 B/key size, ~2.4x); table row 'MLP (c) 2×366 (= WNN compact size)'. (c) s1-s3 fly AFTER the a/b loop: waiter logs/controller/ctrl84/after_ab_then_c.sh (detached) waits for 'CTRL-84 MLP campaign DONE', re-scores (a)/(b) s1-3 at 10 s ('N84 MLP <id> all-in 10s (standard re-score...)'), runs run_mlp.sh c 1..3, logs 'CTRL-84 MLP (c) DONE'. The a/b loop itself keeps its launched 120 s read.
AS OF 29/11/2026 02:20 UTC — CONTROLLER v73 QUEUE FLYING (CTRL-94, Luiz 28/11: all experiments lined up; ABI 73 installed 21:10 EST, merge cbc27839). Driver logs/controller/ctrl94/queue_v73.sh (PID 17989, PPID 1, 'Q94' lines in ctrl48/runs.log, ends 'Q94 DONE'; prereg docs/ctrl94_v73_queue_prereg.md; dry run logs/controller/ctrl94/dry_run_2811_abi73.txt 9/9). Order, one at a time, tags …_a73_…_gt_<arm>_full_sN: l2bnmr s2, l2bnmi s3, l2bnmr s3 (CTRL-91b remainder; the a70 l2bnmi s1/s2 + l2bnmr s1 stay and pair in the same row), then l2bnmri s1 (both levers: --integral-leak 0.9995 --obs-rate-err), l2bnmp s1 (privileged allocation teacher: --teacher-privileged --teacher-drop-infeasible, training-only), ri s2, p s2, ri s3, p s3. ~1-1.5 h each, DONE ~29/11 13:00-15:00 UTC. Each END: the driver itself runs logs/controller/ctrl83/allin_after_end.sh <tag> in the background and logs 'Q94 ALLIN <tag> ...: <row>' (a 'Q94 ALLIN FAIL' / 'Q94 ABORT' / rc!=0 END = one '!!' line). Read = rules A-D on all-in 120 s vs l2bnm sN (C proportional, +5 % total fails), pos both ways, MPCOF eq-info = comparator. TABLE COMMAND (verbatim every tick): `python3 scripts/ctrl_seed_table.py --experiment all-in --horizon 120` (rows: MPCOF eq-info ref, l2bnm, l2bnmi, l2bnmr, l2bnmri, l2bnmp, est-fed / PID / LQI, MLP (a)/(b)). TWO CONCURRENT CONTROLLER BLOCKS: (1) the CTRL-84 MLP campaign (logs/controller/ctrl84/campaign.log, 'MLP' lines; arms a,b x s1-s3, plain python, nice 15) and (2) the Q94 queue (phased_ga, nice 5). The tick's 6 lines MUST show BOTH (line 2 = the Q94 flight 'gt_<arm> sN (<hypothesis>)' + progress; the MLP block's current arm/seed/fold on its own line). Neither block waits on the other.
AS OF 29/11/2026 01:45 UTC — ONE EXPERIMENT, ONE TABLE (Luiz 28/11 evening): every controller readout = the experiment "all-in" (cell id `all`, Amendment 5: loss-only wear U(0.64,1.00) + mass ±38% + lag U(0.16,0.24) s + noise x1.2 + inertia ±20% + latency 8-12 ms, T/W >= 1.44 resampled, all drawn per episode) at 120 s, 35 TEST units x 100 eps. At EVERY controller END the tick runs `logs/controller/ctrl83/allin_after_end.sh <tag>` (scores the new winner, ~7 min, nice 15) and shows its table VERBATIM (= `python3 scripts/ctrl_seed_table.py --experiment all-in --horizon 120`: MPCOF eq-info ref on top, l2bnm / l2bnmi / l2bnmr per seed, est-fed / PID / LQI, MLP slot). Labels say "all-in" (variant "all-in + <diff>"); never "golden cell", "in range", "nom", "allz90", "joint-OOD (Zhang)" in tables. No in-range rows. The CTRL-91b driver's own ctrl83 nom/all 2 s readout keeps running unchanged.
AS OF 28/11/2026 22:20 UTC — BASE REVERTED to l2bnm (Luiz): l2bnmw NOT adopted (fixed golden cell, Amdt 5: mixed vs l2bnm). CTRL-90 l2bnmwz HOLD. Golden cell = Amdt 5 (loss-only wear U(0.64,1.00), T/W >= 1.44 floor, + mass ±38%, lag U(.16,.24), noise x1.2, inertia ±20%, latency 8-12 ms); table logs/controller/ctrl83/stress_table_all_a5_floor_2811.txt. CTRL-91 arms are on l2bnmw: read vs l2bnmw sN AND vs l2bnm sN. Privileged teacher built (ctrl92, ABI 72, not installed); MLP r70 (ABI 71) to re-pair with l2bnm.
AS OF 28/11/2026 21:40 UTC — CTRL-90 l2bnmwz STOPPED by Luiz (golden-cell wear mis-specified; s1 voided). CTRL-91 FLYING NOW: arms l2bnmwi (roll/pitch integral leak 0.9995) + l2bnmwr (--obs-rate-err), s1-s3 seed-major, driver logs/controller/ctrl91/ab_lev91.sh ('L91' lines; tags …_a70_…_gt_l2bnmwi|l2bnmwr_full_sN). Line 2: 'gt_<arm> sN (<hypothesis>)'. Readout on the golden cell vs l2bnmw sN, C proportional. Golden cell being FIXED (loss-only wear U(0.64,1.00), T/W floor 1.44, crash rate column) — read CTRL-91 on the FIXED cell once it lands; old cell = all_a70 diagnostic. Privileged allocation teacher being built (branch ctrl92-privileged-teacher, ABI 72). MLP r70 (ABI 71) awaits review/install.
AS OF 28/11/2026 21:15 UTC — CTRL-90 FLYING: arm l2bnmwz (l2bnmw trained on the FULL golden cell), s1-s3, driver logs/controller/ctrl90/ab_z90.sh ('Z90' lines; tags …_a70_…_gt_l2bnmwz_full_sN), ABI 70. Rule A-D ON THE GOLDEN CELL vs l2bnmw sN, C proportional (+5% total fails). Line 2: 'gt_l2bnmwz sN (trained on the full golden cell: covered-range robustness?)'. Each END: stress_table.py verbatim (golden rows) + the arms table. NEXT (CTRL-91, waiter after 'Z90 DONE'): l2bnmwi (roll/pitch integral leak 0.9995) and l2bnmwr (--obs-rate-err). Golden-cell sanity audit (feasibility / PID 9% in-range fails / literature) running.
AS OF 28/11/2026 18:30 UTC — Controller wheel ABI 70 INSTALLED (merge 5dd25cbf; latency + inertia + training-only --train-mass-jitter/--train-noise-scale/--train-motor-asym-range/--train-inertia-jitter/--train-latency-range). GOLDEN cell `all` = Zhang x0.8/x1.2 on l2b ranges + inertia ±20% + latency 8-12 ms (docs/ctrl83_golden_all_abi70.txt): l2bnmw 1931 fails/3 seeds vs MPCOF eq-info 591, MPCOF est-fed 792. Older cells all_a69 / all_v1 diagnostic only. CTRL-90 l2bnmwz (driver logs/controller/ctrl90/ab_z90.sh, ABI 70, tags _a70_) prepared, NOT launched (Luiz). After any install: otool nindirectsyms even + temp-dir import check (macOS linker bug).
AS OF 28/11/2026 17:30 UTC — GOLDEN METRIC (Luiz 28/11): controller arms are judged on the combined joint-OOD cell `all` (logs/controller/ctrl83/stress_table.py; wear ±30%, mass ±25%, lag U(0.15,0.30), noise ×2 at once; every controller as a row), NOT in-range TEST (reference row only). Controller wheel ABI 69 installed (merge 531cf463). Golden results docs/ctrl83_golden_all_abi69.txt. Every run END: score the winner on `all` (run_grid.py --cells nom,all --controllers <id>) and show stress_table.py verbatim. l2bnmw on the golden cell beats l2bnm 3/3 on fails/err/steady (adoption = Luiz). Cell ranges may switch to Zhang ×0.8/×1.2 (Luiz pending).
AS OF 28/11/2026 14:00 UTC — l2bnm n=3 DONE = NEW BASE (nominal mass; cost err +0.03°, steady +0.045°, fails 0). Controller wheel ABI 68 INSTALLED (merge bf76ea77, by the deploy waiter). l2bnmw s1-s3 FLYING (driver PID 92004, 'N87' lines; tags …_a68_…_gt_l2bnmw_full_sN). Each END: paired vs l2bnm sN (…_a66_…_gt_l2bnm_full_sN) + the 'N87 STRESS' line; rule A' = fewer wear30 fails than l2bnm on a majority of seeds, B-D non-inferiority in range. Line 2: 'gt_l2bnmw sN (wider training spread: robust to worn and slow motors?)'. Per-bank widths must now rebase onto ABI 68 (claim 69).
AS OF 28/11/2026 11:20 UTC — CTRL-87 DEPLOY WAITER armed (review GO on origin/ctrl87-train-spread): /Volumes/20260401-WDBlack-SN850X-2TB/ctrl87-deploy/run.sh (PID 57895, PPID 1, 'N87D:' lines). On 'N87 DONE' + no controller running it merges, installs controller ABI 68, verifies, dry-runs and launches N87_ARMS=l2bnmw (l2bnm + --train-motor-asym-mag 0.30 --train-motor-lag-range 0.15 0.30; tags …_a68_…_gt_l2bnmw_full_sN; rule A' vs l2bnm sN = fewer wear30 fails on a majority, B-D non-inferiority). Any 'N87D: !!' line = one '!!' tick line, nothing launched. When l2bnmw flies, line 2: 'gt_l2bnmw sN (wider training spread: robust to worn and slow motors?)'; FF table add `--arm 'l2bnmw=_a68_.*_L1_yld_gt_l2bnmw_full_s{s}$'`; each END paired vs l2bnm sN + its stress re-score.
AS OF 28/11/2026 11:00 UTC — CTRL-87 FLYING (Luiz 28/11: D2 option a): arm l2bnm = l2b + --anchor-mass nominal (fairness: the WNN no longer gets the true episode mass), s1-s3, driver logs/controller/ctrl87/ab_nm87.sh ('N87' lines; tags …_a66_…_gt_l2bnm_full_sN), ABI 66, prereg docs/ctrl87_nominal_mass_wide_spread_prereg.md. Readout per END: paired vs l2b sN as a COST / fairness readout (not adopt/drop) + rescore_end.sh <arm> <l2b sN> + the driver's own CTRL-83 stress re-score on the 6 primary cells ('N87 STRESS' lines). Line 2: 'gt_l2bnm sN (nominal mass: what does removing the WNN's privileged mass information cost?)'. FF table: add `--arm 'l2bnm=_a66_.*_L1_yld_gt_l2bnm_full_s{s}$'`. Arm l2bnmw (wider spread) is blocked on code (no training-only wear flag; no training lag range) — awaiting Luiz.
AS OF 28/11/2026 06:20 UTC — CONTROLLER WHEEL ABI 66 INSTALLED (CTRL-83 sim fairness merged cc3539d5 after review GO; cf21 bit-identical). CTRL-80 driver asserts ABI 66 (059e7fe7). CTRL-83 stress grid RE-SCORE on ABI 66 running (logs/controller/ctrl83/run_grid_abi66.out, ~1.5 h, score-only, no phased_ga): run-1 caches archived to data_abi65_run1/. In the controller lines say 'CTRL-83 stress re-score <n>/<total>' while it runs. The per-bank-width branch (CTRL-80 option 3) must now target ABI 67.
AS OF 28/11/2026 05:00 UTC — CONTROLLER WHEEL ABI 65 INSTALLED (CTRL-86 S0-S2 merged 9135fe49 after an independent review GO; cf21 bit-identical). The CTRL-80 driver asserts ABI 65. CTRL-80 amendment 2 (l2byleadngz) DROPPED (rule B, steady worse 3/3). Next CTRL-80 arm = per-bank connection widths (branch ctrl80-perbank-width, ABI 66, not built yet) — nothing flying until it is reviewed; meanwhile the box may run the CTRL-83 stress panel (score-only) once its prereg/runner is ready. Recipe duplicate flags cleaned (5c9ebbc1): rebuild_argv dedupes keeping the last value; the 180k cell cap was never in force (1e9 since 22/09); current runs show GRID / NEURONS / MEMORY.
AS OF 27/11/2026 22:30 UTC — CTRL-80 AMENDMENT 2 FLYING (Luiz 27/11 ~18:20 EST 'ok, let's go'): l2bylead n=3 was mixed (tails + transient better 3/3, hold worse; dropped on (B) by the letter). VAL diagnosis: the lead diluted the yaw integral's bits (27-28% -> 20-21%), not noise chatter. New arm l2byleadngz = l2bylead + --drop-features gyro_z (lead replaces gyro_z in the yaw bank), ABI 64, no rebuild; ab_ylead80.sh default arm = l2byleadngz, started 22:25:50Z ('Y80' lines, ends 'Y80 DONE seeds [1 2 3] arms [l2byleadngz]'). Line 2: 'gt_l2byleadngz sN (the lead replaces gyro_z: keep the transient gain, give the yaw integral its bits back?)'. Each END: paired vs l2b sN + rescore_end.sh <arm> <l2b sN> + yawrun_end.sh <arm> <l2b sN>, l2bylead sN as a descriptive row; post on CTRL-80. FF table: add `--arm 'l2byleadngz=_a64_.*_L1_yld_gt_l2byleadngz_full_s{s}$'`. Prereg docs/ctrl80_yaw_lead_prereg.md amendment 2 (0c4fceec).
AS OF 27/11/2026 22:10 UTC — IDS-81 SWAP ARMED (Luiz 27/11: no ABI bump, re-timed waiter, +3 LM sites). Independent pre-deploy review of origin/ids81-swap-batch (dca62e5d) = GO (live-config pin identical, cargo all green, waiter dry runs pass). Old waiter 93898 KILLED; new waiter /Volumes/20260401-WDBlack-SN850X-2TB/ids81-swap/run.sh (= scripts/ids81_swap_then_restart.sh on the branch; PID 83100, PPID 1; log logs/ids/ids81_restart.log): builds the wheel, waits for 7641 COMPLETED + worker idle (stands down if anything else queued), swaps wheel + three-dot Python patch via worker_swap.py, verifies the new .so sha256, archives 4 stale ckpt folders, restarts 6433/6438/7535/7549 from zero on the new worker. Any '!!' line in that log = one '!!' tick line. ARM ONCE ONLY (no lock). After a successful swap, from the main session: controller wheel rebuild in a gap between controller runs (maturin develop -m controller/Cargo.toml, must print 64) and dashboard rebuild + restart (PID 83585). IDS block line: 'IDS-81 swap: <last log line>'.
AS OF 27/11/2026 20:00 UTC — IDS-81 (522f98a4-4417-4350-962c-d2e9d67b2764): step 1 MERGED (8756463b: checkpoint worker-ABI guard + worker_swap rollback). Waiter scripts/ids81_restart_after_7641.sh (PID 93898, log logs/ids/ids81_restart.log) restarts 6433/6438/7535/7549 from zero once 7641 has started and nothing else is queued. In the IDS block add one line while it waits: 'IDS-81 restart: waiting for 7641' (or its last log line). A 'standing down' log line = one '!!' line. The worker-swap batch (#2 #3 #5 #6 #9 #8 + #7 guard + dashboard folder-name fix + grid-reuse ABI guard) is NOT scheduled — do not start it from a tick.
AS OF 27/11/2026 18:55 UTC — CTRL-80 ARMED: Y79 DONE (l2byil drops vs l2b on rules A+C, verdict posted, closure = Luiz). Wheel review: the workflow run reviewed the WRONG range (main...HEAD) — its 10 findings are in already-deployed code (task: triage, ask Luiz); a FOCUSED review of the ctrl80 + cascade-fix diffs = GO (5/5 gates; cargo 475/0/28; flag-off == ABI 63 incl. on the l2b base). Merged 88e112d5 (CTRL-80) + dc660501 (CTRL-81 fix); controller wheel ABI 64 installed (64 64); dry run 3/3; ab_ylead80.sh launched ('Y80' lines, l2bylead s1-s3, ends 'Y80 DONE'). Each END: paired vs l2b sN + rescore_end.sh <arm> <l2b sN> + yawrun_end.sh <arm> <l2b sN>; post on CTRL-80. The 01:40 UTC launch procedure is DONE — do not re-run it.
AS OF 27/11/2026 14:15 UTC — CTRL-82 CLOSED (Luiz 27/11 ~09:10 EST): no lever, selection effect; tilt-gated leak NOT flown. YAW-RUNAWAY CHECK folded into CTRL-80: at every l2bylead END, besides the paired vector + rescore_end.sh (control = l2b sN), report vs l2b same seed the whole-error p99.9 (TEST, eps[:,2] of the re-score npz in logs/controller/ctrl80/data/) and per-episode max |yaw err| p99.9 + count of episodes > 5 / > 10 deg. TOOL BUILT: run `logs/controller/ctrl80/yawrun_end.sh <arm_tag> <l2b sN tag>` (CPU, ~45 s per uncached tag, report-only) and print its table: lead with whole-err p99.9 and YAW GROWTH past the start (p50/p99/p99.9/max, eps >1 / >2 deg); the max|yaw err| rows are labelled context only (they mostly equal the start yaw). Descriptive only. After l2bylead s1 END, re-run the VAL u136 ep71 check (logs/controller/ctrl82/yawrun82.py).
AS OF 27/11/2026 13:00 UTC — RE-BASE (Luiz 27/11 ~07:45 EST 'go ahead'): (1) yil s4-s5 unchanged, paired vs G+T sN. (2) l2byil s1-s3: PRIMARY pair = l2b sN (…_a63_…_gt_l2b_full_sN), G+T and yil descriptive (CTRL-79 amendment 2). (3) CTRL-80 flies arm l2bylead = l2b + --obs-yaw-lead 0.10 (branch origin/ctrl80-yaw-lead 3d978a15, tag …_a64_…_gt_l2bylead_full_sN), PRIMARY pair = l2b sN; driver default arms = l2bylead, dry run 3/3. FF table: add `--arm 'l2bylead=_a64_.*_L1_yld_gt_l2bylead_full_s{s}$'`. Line 2 while it flies: 'gt_l2bylead sN (yaw lead on the l2b base: can the student see when to brake the yaw transient?)'. rescore_end.sh control for l2byil / l2bylead = the l2b sN tag. The CTRL-80 launch procedure in the 01:40 UTC entry is otherwise unchanged (merge origin/ctrl80-yaw-lead + origin/fix-cascade-columns-refit, install the controller wheel, dry run, arm).
AS OF 27/11/2026 12:40 UTC — NEW BASE l2b (Luiz 27/11 ~07:30 EST): CTRL-77 CLOSED, l2b ADOPTED at n=5 (no n=7); CTRL-78 CLOSED not adopted; CTRL-74/75/76 closed (75 adopted as L2-b). Stories set Done. CTRL-82 opened (714a59f4-8ee1-4e9a-83a7-a0d347140e13): why a yaw leak tames hard roll episodes — VAL diagnosis running, then a hardness-scheduled leak lever on the l2b base (Luiz decides). The queued yil s4-s5 / l2byil s1-s3 / CTRL-80 gt_ylead still pair vs G+T as flown; re-basing them on l2b is Luiz's call — do not change them from a tick. In the FF table add l2b as a second reference row; keep G+T as the pairing control for arms flown against it.
AS OF 27/11/2026 09:05 UTC — (1) L78 DONE 08:20Z: CTRL-78 n=3 = both lk85 and lk90 DROP on rule (A) (worse than G+T on err AND steady 3/3); verdict posted, closure is Luiz's call. (2) l2b s4 VOID: rc=1 at 08:39Z on a transient Metal error ('command buffer did not complete (status=Error)'); .out + ckpt archived to ctrl48/void/*.gpu_error_20261127; it RE-FLIES on its plain tag. The waiter yil_n5_l2byil_after_f77n5.sh (35098) was stopped by hand and replaced by logs/controller/ctrl63/l2bs4_yil_l2byil_after_f77n5.sh (PID 68932, 'Y79Q:' lines): on 'F77 DONE seeds [4 5]' -> F77_SEEDS=4 F77_ARMS=l2b ab_fact77.sh (ends 'F77 DONE seeds [4] arms [l2b]') -> yil s4-s5 -> l2byil s1-s3. The CTRL-80 trigger stays 'Y79 DONE seeds [1 2 3] arms [l2byil]'. Any new rc!=0 END on a controller run = one '!!' line with the error's last line.
AS OF 27/11/2026 03:10 UTC — CTRL-79 AMENDMENT 1 (Luiz 26/11 ~22:05 EST: 'Yil is not bad, it deserves n=5 and maybe be part of l2b + yil'; 3c9969a7): yil OVERRIDES its n=3 drop (rule C) -> s4-s5; NEW stacking arm l2byil = G+T + --gyro-xy-ladder dense_hold + --yaw-integral-ladder dense, n=3 s1-s3 vs G+T same seed (l2b and yil same seed as descriptive refs). Waiter logs/controller/ctrl63/yil_n5_l2byil_after_f77n5.sh (PID 35098, 'Y79Q:' lines) starts on 'F77 DONE seeds [4 5]' (or N5Q 'no arm meets'): Y79_SEEDS='4 5' Y79_ARMS=yil ab_yil79.sh, then Y79_SEEDS='1 2 3' Y79_ARMS=l2byil (ends 'Y79 DONE seeds [1 2 3] arms [l2byil]'). Line 2: 'gt_yil sN (yaw-integral ladder, n=5 extension)' / 'gt_l2byil sN (l2b + yil stacked: do the two levers add?)'. FF table: add `--arm 'l2byil=_a63_.*_L1_yld_gt_l2byil_full_s{s}$'`; use --seeds 1-5 once any s4 lands. QUEUE NOW: CTRL-78 (flying) -> CTRL-77 n=5 (l2b, l2bl3) -> yil s4-s5 -> l2byil s1-s3 -> CTRL-80. THE CTRL-80 LAUNCH TRIGGER IN THE ENTRY BELOW MOVES to 'Y79 DONE seeds [1 2 3] arms [l2byil]' (not 'F77 DONE seeds [4 5]'); any Y79Q stand-down / Y79 ABORT = '!!' and do not arm CTRL-80.
AS OF 27/11/2026 01:40 UTC — CTRL-80 FLIES AFTER THE WHOLE QUEUE (Luiz 26/11 ~20:30 EST: 'option A, after the whole queue'). Branch origin/ctrl80-yaw-lead (083bbfe5) is READY (ABI 64, cargo 475 pass, flag-off pin == ABI 63, driver dry run 3/3). WHEN runs.log shows the n=5 block finished ('F77 DONE seeds [4 5]', after 'Y79 DONE' and 'L78 DONE') AND no controller is running AND the pre-deploy wheel review has passed, the tick itself does, in order: (1) `git merge --no-ff origin/ctrl80-yaw-lead` (+ origin/fix-cascade-columns-refit if that branch exists and Luiz has seen its readout); (2) `unset CONDA_PREFIX && source wnn/bin/activate && cd src/wnn/ram/strategies/accelerator && maturin develop --release -m controller/Cargo.toml` (controller wheel only, no worker swap); (3) `Y80_DRY=1 bash logs/controller/ctrl80/ab_ylead80.sh` must validate 3/3; (4) `nohup bash logs/controller/ctrl80/ab_ylead80.sh > /tmp/ab_ylead80.log 2>&1 &` ('Y80' lines); commit + push; say so in that tick. Any F77/L78/Y79 ABORT, a failed dry run or a failed build = one '!!' line and STOP (do not arm). Line 2 while it flies: 'gt_ylead sN (yaw lead input: can the student see when to brake the yaw transient?)'; each END paired vs G+T same seed + rescore_end.sh; post on CTRL-80; add `--arm 'ylead=_a64_.*_L1_yld_gt_ylead_full_s{s}$'` to the FF table (check the real tag in runs.log). The model-free question is put to Luiz ONLY if the arm improves. This supersedes 'do NOT merge, install or arm from a tick' in the entry below.
AS OF 27/11/2026 00:15 UTC — CTRL-80 YAW LEAD: TEST FIRST (Luiz 26/11 ~19:10 EST: 'let's test first and then if it improves anyhow, we decide, otherwise it's a moot point' — the model-free question is decided ONLY if the arm improves). Arm gt_ylead = G+T + --obs-yaw-lead (yaw_lead = yaw_err - 0.10 s * gyro_z, own ladder), s1-s3 vs G+T same seed. Being prepared on branch ctrl80-yaw-lead (controller ABI 63 -> 64, prereg docs/ctrl80_yaw_lead_prereg.md, driver logs/controller/ctrl80/ab_ylead80.sh, 'Y80' lines): NOT merged, NOT installed, NOT armed. Installing ABI 64 would make the live drivers' ABI-63 assert abort the queue (CTRL-79 -> CTRL-78 -> CTRL-77 n=5), so merge + install + arm wait for Luiz's word on WHERE in the queue it goes. Do NOT merge, install or arm it from a tick. Story CTRL-80 = fcedcd79-4e54-4dbd-89af-481b8c3ed97f.
AS OF 26/11/2026 23:10 UTC — CTRL-80 OPENED + GAP FOLLOW-UPS APPROVED (Luiz 26/11 ~18:05 EST, 'yes to all'; gap analysis docs/ctrl77_gap_analysis_n3.md 65998c20). CTRL-80 (fcedcd79-4e54-4dbd-89af-481b8c3ed97f) = yaw transient gap (pre-hold yaw 0.66 vs MPCOF 0.34 deg, uncovered by CTRL-78/79): VAL-trace diagnosis first, then ONE model-free lever by prereg, Luiz decides before anything flies. Roll residual pre-check -> comment on CTRL-75. PER-END RE-SCORE (once logs/controller/ctrl80/rescore_end.sh exists): at every CTRL-79 / CTRL-78 / CTRL-77 n=5 END run `logs/controller/ctrl80/rescore_end.sh <arm_tag> <G+T same-seed tag>` (CPU, ~20 s, nice 15) and print its per-axis VALUE table + hard-episode panel under the paired readout, and include it in the Plane comment; a headline-mismatch exit = one '!!' line. Fails are read on the hard-episode panel as values, not only as a count. STACKING: when CTRL-78/79 read out, any surviving arm is proposed to Luiz as a flight ON l2b (not assumed additive) — propose, do not arm from a tick. FF table for the n=5 block: --seeds 1-5.
AS OF 26/11/2026 21:15 UTC — CTRL-77 n=5 BAR LOWERED (Luiz 26/11 ~16:10 EST, amendment 2, 69a3c0ec): mean err < 1.05 (was 1.00); rest unchanged. PROMOTED: l2b + l2bl3. n=5 waiter re-armed as PID 89446 (old 88826 stopped by hand). Queue unchanged: F77 s3 -> CTRL-79 -> CTRL-78 -> CTRL-77 n=5 (l2b, l2bl3 x s4-s5).
AS OF 26/11/2026 17:45 UTC — CTRL-77 n=5 BAR (Luiz 26/11 ~12:00 EST, prereg amendment 1f9d5184, replaces the n=3 drop rule): promote only arms with stable 100.0 on every seed s1-s3, fails total 0, mean err < 1.00, mean steady < 0.30. Now: l2b PROMOTED; l2bl3 decided on its s3 END (say so in that tick); all others stop at n=3. Queue: F77 s3 -> CTRL-79 (yil) -> CTRL-78 (lk85, lk90) -> CTRL-77 n=5 via logs/controller/ctrl63/n5_after_l78.sh (PPID 1, 'N5Q:' lines; re-applies the bar at launch; F77_SEEDS='4 5'). At F77 DONE give Luiz the n=3 table with the bar verdict per arm instead of the drop-rule table.
AS OF 26/11/2026 02:10 UTC (supersedes the two entries below on queue order) — CTRL-79 MERGED (2429f03a, Luiz 25/11 ~21:00 EST: 'merge now ... fly the ladder before the leak block'); pin 6/6 on the merged tree; F77 s2-s3 dry run still validates. QUEUE AFTER THE n=3 FACTORIAL: logs/controller/ctrl63/yil79_then_leak78.sh (PID 12938, PPID 1, 'Q79:' lines) -> ab_yil79.sh (CTRL-79, yil x s1-s3, 'Y79' lines, ~3 h) -> ab_leak78.sh (CTRL-78, lk85 lk90 x s1-s3, 'L78' lines, ~6 h). Fails closed: stands down on F77 ABORT; no leak block unless 'Y79 DONE'. The old leak-only waiter (88992) was stopped by hand. Y79 line 2: 'gt_yil sN (yaw-integral ladder: read the yaw trim from the integral input?)'; each END paired vs G+T same seed; post on CTRL-79 (9c106c5f-2a01-4fdc-b655-d26c0cb886bd); after yil s1 run the VAL trace diagnosis (hold code occupancy, held-setpoint SD, hold yaw). FF table: add `--arm 'yil=_a63_.*_L1_yld_gt_yil_full_s{s}$'` (+ lk85, lk90). F77 s1 complete 11/11 (01:59Z); the F77 n=3 winnow readout to Luiz still comes at F77 DONE; survivors' n=5 launch on his word, behind whatever is queued.
AS OF 26/11/2026 02:30 UTC — CTRL-79 READY, NOT ARMED (Luiz 25/11 'prepare option 4 for flight'): yaw-integral ladder, arm yil = G+T + --yaw-integral-ladder dense (yaw_err_i cuts +-1.5/3.5/6.5/12.0), s1-s3 vs G+T same seed, ABI 63, no wheel. Prereg docs/ctrl79_yaw_integral_ladder_prereg.md (01795ead). Code on branch origin/ctrl79-yaw-integral-ladder (116bb362), NOT merged: merging changes src/wnn/control under the flying block, so it waits for Luiz's word (flag-off pin: thresholds + token + args identical to a7733d72). Driver logs/controller/ctrl63/ab_yil79.sh ('Y79' lines; refuses until the branch is merged); dry run against the branch worktree validated 3 flights (token ...,gyroz:dense,yawi:dense; digest == control). Plane CTRL-79 = 9c106c5f-2a01-4fdc-b655-d26c0cb886bd. Do NOT merge or arm it from a tick.
AS OF 26/11/2026 01:45 UTC — CTRL-78 QUEUED BEHIND F77 (Luiz 25/11 evening 'queue 2'): intermediate yaw-bank leak, gain-matched, arms lk85 (--delta-leak-yaw 0.85, --delta-max-yaw 0.25) and lk90 (0.9 / 0.16667), s1-s3 vs G+T same seed, ABI 63, 6 flights ~6 h. Prereg docs/ctrl78_leak_prereg.md; driver logs/controller/ctrl63/ab_leak78.sh ('L78' lines; ends 'L78 DONE', abort 'L78 ABORT'); waiter logs/controller/ctrl63/leak78_after_f77.sh (PPID 1, 'L78Q:' lines) starts it when the n=3 factorial logs F77 DONE and stands down on F77 ABORT. A 'L78Q: FALSE START' line at 01:37Z is history (waiter matched its own line; killed in preflight, nothing flown). While F77 flies the controller lines stay CTRL-77. When L78 flies: line 2 'gt_lk85|lk90 sN (intermediate yaw leak: less trim chatter without the L1 lag?)'; each END paired vs G+T same seed + the leak dose-response VALUES (G+T, lk85, lk90, l1); post on CTRL-78 (452b2f06-ed14-49e6-8394-5f350627a93d). Add to the FF table: `--arm 'lk85=_a63_.*_L1_yld_gt_lk85_full_s{s}$' --arm 'lk90=_a63_.*_L1_yld_gt_lk90_full_s{s}$'`. NOTE: the F77 n=3 winnow readout to Luiz still comes first at F77 DONE; n=5 survivors launch on his word and queue behind L78 (one controller at a time). Yaw pre-checks (VAL, posted on CTRL-77): yaw_err_i ladder STRONG (hold uses 3 of 9 codes; integral vs held trim r=+0.97) -> candidate lever awaiting Luiz; yaw_err mid cuts WEAK.
AS OF 26/11/2026 01:30 UTC — IDS TICK TABLE = IDS-78/76/79 NOW (Luiz 25/11 evening): `python3 scripts/ids_width_tick_table.py` prints E (IDS-70, control 7591-93) | E+conn (IDS-78, 7633-35) | E+rot (IDS-76, 7636-38) | E500 (IDS-79, 7639-41); cell = the flow's LAST GA phase (ga_connections for IDS-78). C | C+E dropped (IDS-71 closed, C+E adopted <=64b). Same-start check for IDS-78 s1 PASSED: 7633 ga_connections init TEST cell == 7591 ga_neurons final (F1 95.366 / FPR 0.278 / 1,306,543 cells); repeat the check per seed before each IDS-78 readout, and the after-grid check for IDS-76.
AS OF 25/11/2026 21:20 UTC — IDS-71 CLOSED: Luiz ADOPTED C+E (config C + cut E, ≤64b) as the ≤64-bit unswr config, replacing C (n=3 TEST: F1 95.118 vs 95.022, FPR 0.254 vs 0.269, cells 0.77M vs 1.85M; posted on IDS-71). IDS-78 flying (7633 GA Connections; 7634-7635 queued) -> IDS-76 7636-38 -> IDS-79 7639-41. Cohorts line: `IDS78 n/3 · IDS76 n/3 · IDS79 n/3`. Width table unchanged (C | C+E | E). CTRL-77 unchanged (entry below governs the controller lines).
AS OF 25/11/2026 14:30 UTC — CTRL-77 FACTORIAL FLYING (Luiz 25/11: 11 arms at n=3, L1 gain-matched only, his usual adoption rule for all arms). Driver logs/controller/ctrl63/ab_fact77.sh (PID 37464, PPID 1; 'F77' lines in ctrl48/runs.log; first START 14:21:59Z = l1 s1), ABI 63 controller wheel (flags-off == ABI 62, pinned). Seeds s1-s3 seed-major, arms l1 l2a l2b l3 l1l2a l1l2b l1l3 l2al3 l2bl3 l1l2al3 l1l2bl3 = 33 runs, tags C-S2-d_wposx2_a63_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_<arm>_full_sN. L1 = --delta-leak-yaw 0.95 + --delta-max-yaw 0.08333 (gain 1.667 = today); L2a = --gyro-xy-ladder dense; L2b = dense_hold; L3 = --yaw-err-outer-cut 4.5. Control = G+T ..._a62_..._yld_n0g3gz_full_sN (already flown, never re-flown). Ends 'F77 DONE' (abort 'F77 ABORT: why' = '!!'). Prereg docs/ctrl77_factorial_prereg.md (0312d96b): n=3 DROP rule (A) not majority-better on err nor on steady, (B) fails sum > G+T's +2, (C) more fails than G+T on a majority of seeds; survivors -> n=5 (F77_SEEDS="4 5" F77_ARMS=...), n=7, n=10 adoption. Line 2: 'gt_<arm> sN (<levers>: closes the yaw err/steady gap to MPCOF?)'. Each END: paired vs G+T same seed (stable/err/steady/pos/fails). Post on CTRL-77 (f95905fe-bb1a-498b-9b90-2fa42b7da405) + the lever stories CTRL-74/75/76. FF TABLE NOW (replaces the Y+F+L/N0/G/T table): TRANSPOSED one row per arm: `python3 scripts/ctrl_seed_table.py --style arms --seeds 1-3 --arm 'G+T=_a62_.*_L1_yld_n0g3gz_full_s{s}$' --arm 'l1=_a63_.*_L1_yld_gt_l1_full_s{s}$' --arm 'l2a=_a63_.*_L1_yld_gt_l2a_full_s{s}$' --arm 'l2b=_a63_.*_L1_yld_gt_l2b_full_s{s}$' --arm 'l3=_a63_.*_L1_yld_gt_l3_full_s{s}$' --arm 'l1l2a=_a63_.*_L1_yld_gt_l1l2a_full_s{s}$' --arm 'l1l2b=_a63_.*_L1_yld_gt_l1l2b_full_s{s}$' --arm 'l1l3=_a63_.*_L1_yld_gt_l1l3_full_s{s}$' --arm 'l2al3=_a63_.*_L1_yld_gt_l2al3_full_s{s}$' --arm 'l2bl3=_a63_.*_L1_yld_gt_l2bl3_full_s{s}$' --arm 'l1l2al3=_a63_.*_L1_yld_gt_l1l2al3_full_s{s}$' --arm 'l1l2bl3=_a63_.*_L1_yld_gt_l1l2bl3_full_s{s}$' --ref 'MPCOF (ABI 61)=100.00,0.691,0.165,0.357,0'`. ETA 33 x ~55-65 min from 14:22Z -> F77 DONE ~26/11 18:00-22:00 EST; then the n=3 winnow readout to Luiz.
AS OF 25/11/2026 11:20 UTC — CTRL-71/72 CLOSED: Luiz ADOPTED G+T (N0 + --ctbr-gamma 1 2 2 3 + --gyro-z-ladder dense) = new model-free base; G, T alone not adopted; stories Done. No controller block queued yet — lines 1-2 say 'lever — awaiting Luiz's pick of the next block (base = G+T)'. FF table: keep the same arms and --seeds 1-10 until the next block defines its arms; the next block pairs against N0+G+T sN.
AS OF 25/11/2026 10:15 UTC — GT10 DONE (09:48:39Z): CTRL-71/72 n=10 complete, ab_gt7172_n10b.sh exited, NO controller flying. Decision table shown to Luiz (n=10 vs N0: G err 5/10 steady 4/10; T err 10/10 steady 3/10; G+T err 10/10 steady 6/10, fails 4 vs 7, pos +0.002 m mean). Until Luiz picks, lines 1-3 say 'lever — awaiting Luiz's decision on CTRL-71/72 (G / T / G+T vs N0, n=10)' and 'no controller running'; stage/elite/gen lines '—'. Keep printing the FF table (same arms, --seeds 1-10). IDS-71 C+E s1 (7597) done: F1 95.25 / FPR 0.247 vs C 94.99 / 0.272 (posted).
AS OF 24/11/2026 23:50 UTC — N0 s9 TAG IS PLAIN `s9` NOW (Luiz 24/11 ~18:40 EST: 'a different tag just confuses'). Still ONE run at a time, same recipes/seeds/rule. The killed 23/11 N0 s9 .out is archived to logs/controller/ctrl48/void/; N0 s9 flies as `..._a62_..._L1_yld_n0_full_s9` (s9r is never flown). HANDOVER: logs/controller/ctrl62/handover_n10b.sh (PID 25274, PPID 1) holds a blocker process (argv 'HANDOVER-BLOCKER MacOS/Python -u -m wnn.control.phased_ga', PID 25278) so the old driver ab_gt7172_n10.sh (PID 14510) parks after the CURRENT flight's END (T s8, ~19:40 EST); it then kills the parked old driver and starts ab_gt7172_n10b.sh (identical, plain s9 tag, skips .done tags). runs.log lines: 'GT10 HANDOVER armed' -> 'GT10 HANDOVER: ...' -> 'GT10 HANDOVER DONE: ab_gt7172_n10b.sh pid N'. Any 'GT10 HANDOVER FAILED/DEFERRED/REFUSED' = one '!!' line. While the blocker lives the controller pgrep count reads 2 (blocker + real run) — expected, not two controllers; after DONE it is 1 again. After the handover the driver PID is the n10b one; 'GT10 DONE' still ends the block. Table N0 regex unchanged (`s{s}r?$` matches plain s9). Prereg note committed (ae73579d), handover script 89aa9a3b.
AS OF 24/11/2026 16:36 UTC — CTRL-71/72 n=10 EXTENSION FLYING (Luiz 24/11 ~11:15 EST; GT DONE 12:50:58Z = G, T, G+T s1-s5 all finished; ab_gt7172b.sh is gone). Driver logs/controller/ctrl62/ab_gt7172_n10.sh (PID 14510, PPID 1; 'GT10' lines in ctrl48/runs.log; first START 16:35:01Z = G s6) flies per seed N0 sN (s9, s10 only), G sN, T sN, G+T sN over s6-s10 = 17 runs on ABI 62 FLAGS-OFF, asserting ram_controller + facade = 62 before each flight. Tags: G ..._a62_..._L1_yld_n0g3_full_sN, T ..._yld_n0gz_full_sN, G+T ..._yld_n0g3gz_full_sN, N0 controls ..._a62_..._L1_yld_n0_full_s9r and ..._yld_n0_full_s10. The tag ..._a62_..._L1_yld_n0_full_s9 is VOID (killed 23/11 at the MF10 stop) and never reused; s9r is the FIRST completed N0 flight on s9, not a repeat. Every argv = the flown N0 a61 s1 argv with only --base-seed, save paths and the arm's flag(s); arms checked byte for byte against N0 sN and through the resolver. If N0 s9r or s10 ends rc != 0 the driver stops ('GT10 ABORT: the N0 sN control ...' = escalate, one '!!' line) rather than fly arms without a control. Ends 'GT10 DONE' (abort 'GT10 ABORT: why'). Prereg docs/ctrl71_72_levers_prereg.md, n=10 addendum (d08ff083): arm sN vs N0 sN, n=10 pairs per arm, same rule read at n=10; G+T vs G / T descriptive. Line 2: 'n0 sN (model-free control, n=10 extension)', 'n0g3 sN (steeper yaw alphabet: Y3's hold-yaw gain without its transient cost?)', 'n0gz sN (yaw-rate ladder that no longer saturates: damps the yaw ringing and hold chatter?)' or 'n0g3gz sN (yaw gamma 3 + gyro_z ladder together: do the two levers add up?)'. Report each END vs N0 same seed (G+T also vs G and T, descriptive); post on CTRL-72 / CTRL-71. FF table arms Y+F+L | N0 | N0+G | N0+T | N0+G+T: keep the Y+F+L arm and the MPCOF ref row as they are, then `--arm 'N0=_a6[12]_.*_L1_yld_n0_full_s{s}r?$' --arm 'N0+G=_a62_.*_L1_yld_n0g3_full_s{s}$' --arm 'N0+T=_a6[0-9]_.*_L1_yld_n0gz_full_s{s}$' --arm 'N0+G+T=_a62_.*_L1_yld_n0g3gz_full_s{s}$' --seeds 1-10` (the N0 regex now ends `r?$` so it picks up s9r; until s9r ENDs the N0 s9 cell reads 'flying' from the void START — that is expected, not a live flight). ETA: 17 runs x ~55 min (s1-s5 block: 47-67 min each) from 16:35Z -> GT10 DONE ~03:00 EST Wed 25/11 (range ~00:30-10:00).
AS OF 24/11/2026 06:20 UTC — IDS WORKER SWAPPED to ABI 30 (IDS-76 fold rotation, merge 78cc63bd) at the 7594->7595 boundary: new worker PID 62887 (old 85719 gone, expected). In the IDS BLOCK print `ABI 30`. Queue order: IDS-70 B 7595-7596 -> IDS-71 7597-7599 -> IDS-78 GA Connections 7633-7635 -> IDS-76 fold rotation 7636-7638 -> IDS-79 max_neurons 500 7639-7641 (all unswr, paired vs IDS-70 E 7591-7593 same seed; prereg docs/ids78_76_79_unswr_prereg.md). Cohorts line adds `IDS-76 fold-rot n/3 · IDS-79 500n n/3`. Before reading IDS-78 or IDS-76: start / after-grid TEST cells must equal the control's (checkpoint / same-start check). Post each readout on its story.
AS OF 24/11/2026 02:40 UTC — TABLE WIDTH (Luiz 23/11): the MPCOF ref row label is now `--ref 'MPCOF (ABI 61)=100.00,0.691,0.165,0.357,0'` (was 'MPCOF eq-info (ABI 61)'; same row B values), and ctrl_seed_table.py joins arm values with '|' (291a2b41) so the table fits the terminal. Everything else in the entries below stands.
AS OF 23/11/2026 22:50 UTC — THIRD ARM G+T ADDED (Luiz 23/11 ~18:00 EST: fly the combination in parallel, not after the G and T readouts). SUPERSEDES the order / PID / table arms of the 22:26 entry below; everything else there stands. Driver now logs/controller/ctrl62/ab_gt7172b.sh (PID 56515, PPID 1; 'GT' lines in ctrl48/runs.log), order per seed G sN, T sN, G+T sN, seeds 1-5 (15 runs) on ABI 62 FLAGS-OFF: G = N0 + --ctbr-gamma 1 2 2 3 (CTRL-72, tags ..._a62_..._L1_yld_n0g3_full_sN), T = N0 + --gyro-z-ladder dense (CTRL-71, tags ..._yld_n0gz_full_sN), G+T = N0 + both flags (CTRL-71/72, tags ..._a62_..._L1_yld_n0g3gz_full_sN; on T's threshold lineage). HANDOVER: the old driver ab_gt7172.sh (PID 26648) keeps flying G s1 and logs its END + .done; the new driver stops it right after that END, before its next launch, logs 'GT HANDOVER: ...' and a second 'GT START (3 arms)' line, then flies T s1, G+T s1, G s2, ... (if the old driver had already launched T s1, the handover happens at T s1's END instead; 'GT ABORT: handover missed twice' = escalate, one '!!' line). After the handover exactly ONE driver must be alive (ab_gt7172b.sh); PID 26648 alive after a 'GT HANDOVER' line = '!!'. Ends 'GT DONE' (abort 'GT ABORT: why'). Prereg docs/ctrl71_72_levers_prereg.md, G+T addendum (b652cc5d): G+T sN vs N0 sN same seed, n=5, same rule, registered direction err lower and steady lower, stable/fails/pos not worse; G+T vs G and vs T same seed is DESCRIPTIVE only (does the combination add up?). Line 2: 'n0g3 sN (steeper yaw alphabet: Y3's hold-yaw gain without its transient cost?)', 'n0gz sN (yaw-rate ladder that no longer saturates: damps the yaw ringing and hold chatter?)' or 'n0g3gz sN (yaw gamma 3 + gyro_z ladder together: do the two levers add up?)'. Report each END vs N0 same seed (G+T also vs G and T same seed, descriptive); post on CTRL-72 / CTRL-71. FF table arms Y+F+L | N0 | N0+G | N0+T | N0+G+T: keep the Y+F+L arm and the MPCOF ref row as they are, then `--arm 'N0=_a6[12]_.*_L1_yld_n0_full_s{s}$' --arm 'N0+G=_a62_.*_L1_yld_n0g3_full_s{s}$' --arm 'N0+T=_a6[0-9]_.*_L1_yld_n0gz_full_s{s}$' --arm 'N0+G+T=_a62_.*_L1_yld_n0g3gz_full_s{s}$' --seeds 1-8`. ETA: 15 runs x ~63 min (N0 runs: 45-84 min) from 22:25Z -> GT DONE ~09:15 EST Tue 24/11 (range ~05:00-14:30).
AS OF 23/11/2026 22:26 UTC — CTRL-72 (G) + CTRL-71 (T) FLYING IN TANDEM (Luiz 23/11 ~17:20 EST: **Y3 NOT ADOPTED**, the CTRL-67/68 n=10 extension is STOPPED ('MF10 STOPPED BY LUIZ' in ctrl48/runs.log; ab_mf61_n10.sh PID 53845 is gone), N0 (CTRL-67) stays the model-free control; levers 1 and 2 of docs/ctrl70_gap_analysis.md §6 pre-registered and flown together): logs/controller/ctrl62/ab_gt7172.sh (PID 26648, PPID 1; 'GT' lines in ctrl48/runs.log; first START 22:25:12Z = G s1) flies seed-interleaved G s1, T s1, G s2, T s2, ..., G s5, T s5 on ABI 62 FLAGS-OFF, asserting ram_controller + facade = 62 before each flight: G = N0 + --ctbr-gamma 1 2 2 3 (CTRL-72, lever 2, tags ..._a62_..._L1_yld_n0g3_full_sN; yaw bank exponent 2 -> 3, --delta-max-yaw 0.5 kept), T = N0 + --gyro-z-ladder dense (CTRL-71, lever 1, tags ..._a62_..._L1_yld_n0gz_full_sN; gyro_z ladder fixed at +-0.011/0.05/0.15/0.45 rad/s, a NEW threshold lineage; Python-side only, no wheel change, merge 0fe3e8be; flag off == N0 pinned by tests/controller_ctrl71_gyro_z_ladder.py; VAL pre-check passed: beyond-outer-cut ticks in the hold 63 % -> 0.1 %). Each argv = the flown N0 a61 s1 argv with only --base-seed (31337000+N), the save paths and the arm's one flag; checked byte for byte against the flown N0 sN argv and through the resolver. Ends 'GT DONE' (abort 'GT ABORT: why'). Prereg docs/ctrl71_72_levers_prereg.md (4959e143 + a425da68): arm sN vs N0 sN same seed, n=5, Luiz's rule (consistently better on err/steady in the expected direction, not worse on stable/fails/pos, no magnitude bar; cells + wall minutes tie-breakers only); s6-s8 only on Luiz's word; G+T combination decided only after both read out. Line 2: 'n0g3 sN (steeper yaw alphabet: Y3's hold-yaw gain without its transient cost?)' or 'n0gz sN (yaw-rate ladder that no longer saturates: damps the yaw ringing and hold chatter?)'. Report each END vs N0 same seed; post on CTRL-72 / CTRL-71. FF table: `--arm 'N0=_a6[12]_.*_L1_yld_n0_full_s{s}$' --arm 'N0+G=_a62_.*_L1_yld_n0g3_full_s{s}$' --arm 'N0+T=_a6[0-9]_.*_L1_yld_n0gz_full_s{s}$' --seeds 1-8`; keep Y+F+L and the MPCOF ref row; drop the N0+Y3, N0a60 and N0+Rerr arms (Y3 not adopted; final Y3 rows s1-s8 stay in runs.log). VOID, never reuse the tag: ..._a62_..._L1_yld_n0_full_s9 (.out, no END, no .done — the flight that was killed at the stop; n0dmy03 s8 had ENDed rc=0 at 22:13:40Z and is a finished row, although the STOPPED line names it as the killed one). ETA: 10 runs x ~63 min (N0 runs: 45-84 min) -> GT DONE ~04:00 EST Tue 24/11 (range ~02:30-07:30).
AS OF 23/11/2026 12:25 UTC — CTRL-67/68 n=10 EXTENSION ARMED (Luiz 23/11 ~07:30 EST: n=5 too close — B steady 0.240 vs A 0.308, err 1.100 vs 1.088, rest equal): logs/controller/ctrl62/ab_mf61_n10.sh (PID 53845, PPID 1; 'MF10' lines in ctrl48/runs.log) waits for 'R62 DONE' (stands down on 'R62 ABORT'/'R62 STAND DOWN'/'R62: REFUSED' -> 'MF10 STAND DOWN', nothing flown), then for ab_r62.sh + every phased_ga to exit, asserts ram_controller + facade = 62 before each flight, and flies seed-interleaved A s6, B s6, ..., A s10, B s10 on ABI 62 FLAGS-OFF (byte-identical to ABI 61, tests/controller_ctrl62_abi61_pin.py): A = N0 (CTRL-67, tags ..._a62_..._L1_yld_n0_full_sN), B = N0 + --delta-max-yaw 0.3 (CTRL-68, tags ..._a62_..._L1_yld_n0dmy03_full_sN); each argv = the flown a61 s1 argv of the same arm with only --base-seed (31337000+N) and the save paths changed, same 35 TEST units. Ends 'MF10 DONE' (abort 'MF10 ABORT: why'). Prereg addendum 'n=10 extension' in docs/ctrl_modelfree_prereg.md (2b3f08e0): B sN vs A sN same seed, n=10 pairs, same adoption rule. Line 2: 'n0 a62 sN (model-free control, n=10 extension)' or 'n0dmy03 sN (yaw decode 0.3, n=10 extension)'. Report each B END vs A same seed; post on CTRL-67 / CTRL-68. FF table from the first MF10 START: replace the N0a61 and N0+Y3 arms with `--arm 'N0=_a6[12]_.*_L1_yld_n0_full_s{s}$' --arm 'N0+Y3=_a6[12]_.*_L1_yld_n0dmy03_full_s{s}$'` and use `--seeds 1-10`; keep Y+F+L, N0a60 and N0+Rerr as they are (checked 23/11: the script accepts the [12] class; 5 arms x 10 seeds = 214 cols, same width as today). ETA: R62 DONE ~13:30 EST 23/11, then 10 runs x ~63 min (A/B s1-s5: 45-84 min) -> MF10 DONE ~00:00 EST Tue 24/11 (range ~22:30-01:30).
AS OF 23/11/2026 02:30 UTC — CTRL-69 ARM R ARMED (Luiz 22/11 ~21:15 EST: prereg + land ABI 62 + fly R): logs/controller/ctrl62/ab_r62.sh (PID 90420, PPID 1; 'R62' lines in ctrl48/runs.log) waits for 'MF61 DONE' (stands down on 'MF61 ABORT'/'MF61 STAND DOWN' -> 'R62 STAND DOWN'), then LANDS ABI 62 (merge ctrl62-rate-err aa2854d0, wheel sha 8bd004fe, ABI + facade = 62, push -> 'R62: ABI 62 LANDED'; 'R62: REFUSED: why' = escalate, one '!!' line), then re-scores the rival rows on the installed f32 lineage (cargo probe MPCOF A/B/C + PID -> docs/ctrl61_rival_rows.md, 'R62: RIVALS ...'; capped 1 h, else 'R62: RIVALS DEFERRED' and done after the flights), then flies R s1-s5 = A sN's argv + --obs-rate-err --obs-rate-err-tau 0.05 --obs-rate-err-axes roll,pitch --obs-rate-i --obs-rate-i-axes yaw, tags ..._a62_..._L1_yld_n0rerr_full_sN, ends 'R62 DONE' (abort 'R62 ABORT: why'). Prereg docs/ctrl69_rate_err_prereg.md (c064740f): R vs A (ABI-61 N0) same seed, n=5, Luiz's rule on err/steady, not worse on stable/fails/pos; R vs B (n0dmy03) descriptive only. Line 2: 'n0rerr sN (model-free rate-loop error replaces the MPCOF residual: closes N0's gap?)'. Report each R END vs A same seed; post on CTRL-69. FF table: add `--arm 'N0+Rerr=_a62_.*_L1_yld_n0rerr_full_s{s}$'`. MPCOF ref row: once docs/ctrl61_rival_rows.md exists, switch --ref to its NEW-column row B ('MPCOF eq-info (ABI 61)'); until then keep 'MPCOF eq-info (ABI 60)'.
AS OF 22/11/2026 23:35 UTC — ABI-61 MODEL-FREE BLOCK QUEUED (Luiz 22/11: control = N0; improve it without MPCOF): logs/controller/ctrl61/ab_mf61.sh (PID 89275, 'MF61' lines) waits for 'F32: ABI 61 LANDED' then flies seed-interleaved A = N0 on ABI 61 (CTRL-67, tags ..._a61_..._L1_yld_n0_full_sN) and B = N0 with --delta-max-yaw 0.3 instead of 0.5 (CTRL-68, tags ..._a61_..._L1_yld_n0dmy03_full_sN), s1-s5, ends 'MF61 DONE' (abort 'MF61 ABORT', stand-down 'MF61 STAND DOWN'). Prereg addendum in docs/ctrl_modelfree_prereg.md. Line 2: 'n0 a61 sN (ABI-61 model-free control: lineage check vs ABI-60 N0)' or 'n0dmy03 sN (yaw decode gain 1 on N0: recovers F's share model-free?)'. Report B vs A same seed (A vs ABI-60 N0 = lineage check only). FF table once A s1 starts: `--arm 'N0a60=_a60_.*_L1_yld_n0_full_s{s}$' --arm 'N0a61=_a61_.*_L1_yld_n0_full_s{s}$' --arm 'N0+Y3=_a61_.*_L1_yld_n0dmy03_full_s{s}$' --seeds 1-5`; MPCOF ref row = the ABI-61 re-score once done (until then label the old row 'MPCOF eq-info (ABI 60)'). CTRL-69 rate-error pre-check runs OFFLINE (agent), no flights.
AS OF 22/11/2026 21:15 UTC — IDS-65 (Luiz, option A): D24/D16 run AS QUEUED — neuron count is a CAP, the GA picks the size; no pinning, no re-queue. Report each D flow with its realized cells next to F1/FPR/acc; flag (no '!!') when realized cells fall outside ±10% of the control's, but it is NOT an escalation any more.
AS OF 22/11/2026 18:25 UTC — CTRL-67 ABI 61 is now SYMMETRIC (Luiz 22/11: rivals must read the same f32 estimator): dbd123b0 on ctrl-f32-estimator switches every on-board estimate (rival [est] scorer, rival traces, position teacher, bias-predictor input) to MahonyF32; oracle labels untouched; 446 tests pass, MCU parity passes. Landing script RE-ARMED: PID 49085 (old 60618 stopped by hand), wheel logs/controller/ctrl61/sym/. After it lands: re-score the MPCOF rows (no-bias-comp, eq-info, oracle) and the PID row on ABI 61 — the MPCOF eq-info reference row is a NEW lineage under ABI 61, never pair ABI-60 rival rows with ABI-61 runs. abi38 ABI37_RIVALS re-pin APPROVED by Luiz 22/11.
AS OF 22/11/2026 17:15 UTC — CTRL-67 f32 estimator (ABI 61): ctrl46 tests green 15/15; logs/controller/ctrl61/land_abi61_after_mf.sh (PID 60618, 'F32:' lines in ctrl48/runs.log) waits for 'MF DONE' → merges ctrl-f32-estimator → installs the ABI-61 ram_controller wheel → verifies wheel + facade = 61 → pushes. It flies NOTHING. Luiz 22/11: the new-lineage control will be a MODEL-FREE arm, N0 vs NR picked from the n=5 readout — bring him that pick at MF DONE. An 'F32: REFUSED' line = escalate (one '!!' line).
AS OF 22/11/2026 16:30 UTC — (supersedes a 16:20 entry, removed: Luiz had mixed up unswr/unswt) cut E is the STANDARD on unswt only (E + dedupe on, 7600-7602); unswr NOT adopted, decision after E s3 (7593); unswr controls stay IDS-68 7585-7587. IDS-73 COMPLETE (Eoff ≈ Eon). N0 s1 done (err +0.28° vs Y+F+L — Luiz: better than expected).
AS OF 22/11/2026 14:50 UTC — R/H STOPPED (Luiz: no MPCOF inside the WNN). R s1 valid (worse on all columns), H s1 killed. MODEL-FREE BLOCK flying since 09:44 EST: logs/controller/ctrl48/ab_n0_nr.sh (PID 43161), N0 = Y+F+L − --obs-cascade-dhat-residual − --yaw-trim-ff, NR = N0 + --obs-rate-i, s1-s5 interleaved (N0 sN, NR sN), ABI 60, tags ..._L1_yld_n0_full_sN / _yld_nr_full_sN, ends 'MF DONE' (abort 'MF ABORT'); prereg docs/ctrl_modelfree_prereg.md; Plane = the new model-free CTRL story. Line 2: 'n0 sN (no MPCOF observer: what does dropping it cost?)' or 'nr sN (rate-PID integrator replaces the MPCOF observer: model-free recovery?)'. FF table arms: Y+F+L | N0 | NR (`--arm 'Y+F+L=_a59_.*_ffF_yld_full_s{s}$' --arm 'N0=_a60_.*_L1_yld_n0_full_s{s}$' --arm 'NR=_a60_.*_L1_yld_nr_full_s{s}$' --seeds 1-5`), MPCOF ref. Report each END vs Y+F+L same seed (NR also vs N0).
AS OF 22/11/2026 14:20 UTC — (1) IDS: after IDS-73 Eoff, Luiz agreed to SCREEN levers on unswt first (C feature selection train_only ranking, D width-vs-count at equal cells, MDL cuts) on the adopted base 7600-7602, n=3 per arm; design agent running, Luiz approves before queueing. Flows queued with id>7617 run BEFORE the paused unswr 7593-7599 (resume waiter 99059 waits for no id>7599 queued) — expected, not a reorder. (2) Controller offline (does not touch the GA box): CTRL-51 MPCOF-vs-WNN on-board cost bench (agent, QEMU Cortex-M4), then CTRL-60 PEF compression. (3) Plane CTRL-55/57/58/62/63 closed, CTRL-38 In Progress.
AS OF 22/11/2026 13:40 UTC — CTRL-54 + CTRL-56 CLOSED (tolerance pinned; grid ckpt already fixed 17/11 + test). CTRL-38 RE-TEST FLYING since 08:36 EST (Luiz 22/11): logs/controller/ctrl48/ab_ri_dh.sh (PID 41033), R = Y+F+L + --obs-rate-i, H = Y+F+L + --obs-cascade-dhat, s1-s5 seed-major interleaved (R sN then H sN), ABI 60, tags ..._ffF_yld_ri_full_sN / _yld_dh_full_sN, ends 'RIDH DONE' (abort 'RIDH ABORT'). Prereg docs/ctrl38_ri_dh_retest_prereg.md. Line 2: 'ri sN (rate-PID integrator as input: closes the err/steady gap to MPCOF?)' or 'dh sN (MPCOF observer d-hat as input: closes the err/steady gap to MPCOF?)'. Report each END vs Y+F+L same seed; post on CTRL-38. FF table arms: Y+F+L | R | H (`--arm 'Y+F+L=_a59_.*_ffF_yld_full_s{s}$' --arm 'R=_a60_.*_ffF_yld_ri_full_s{s}$' --arm 'H=_a60_.*_ffF_yld_dh_full_s{s}$' --seeds 1-5`), MPCOF ref.
AS OF 22/11/2026 12:00 UTC — IDS TABLES = the `ids-tables` skill (.claude/skills/ids-tables/SKILL.md; Luiz 22/11: 'where are the acc and the mean?'). Print BOTH scripts' output verbatim with their header lines; unswt table columns are F1 / FPR / acc, each 's1 | s2 | s3 | mean', plus paired Δ, cells, hours. Never drop a metric or build an ad-hoc IDS table. IDS-74 BC n=3 done: F1 0/3 (not adopted by the rule).
AS OF 22/11/2026 11:35 UTC — (1) IDS-73 cut E + dedupe on ADOPTED for unswt (Luiz 22/11 ~06:30 EST): new production unswt = IDS-56 encon + ids_cut_method=info_gain_mc; new unswt controls = 7600-7602. (2) A1+A2 DONE n=5, NOT ADOPTED (Luiz agreed); Y+F+L stays the controller base. (3) IDS-74 D n=3 not adopted (F1 0/3). Controller: next block being chosen with Luiz — until something launches, lines 1-2 say 'lever — awaiting Luiz's pick of the next block'.
AS OF 22/11/2026 02:35 UTC — TABLES EVERY TICK (Luiz 21/11 ~21:30 EST: 'where is my table? and the ids unswt table'): after the six controller lines print the FF seed table (scripts/ctrl_seed_table.py, arms Y+F | Y+F+L | A2 | A1 | A1+A2, --ref MPCOF), and after the IDS BLOCK print BOTH IDS tables verbatim: `python3 scripts/ids_width_tick_table.py` (unswr) and `python3 scripts/ids_unswt_tick_table.py` (unswt: ctrl | D | BC | V02 | Eon | Eoff). Any END readout is printed IN ADDITION to the table, never instead.
AS OF 22/11/2026 02:20 UTC — 7600-7602 RE-QUEUED BY LUIZ (21/11 evening) — do NOT flag them. They run first (oldest ids) on the fixed encoder = IDS-73 Eon (control + cut E, dedupe on); 7615-7617 CANCELLED 21/11 21:45 EST (Luiz: never repeat a recipe on the same seed). VAL scores persist from the next flow after 7604 (worker_swap 2601: wheel + val_partition patch; Plane IDS-75). IDS BLOCK cohorts: `IDS-74 unswt D|BC|V02 n/9 · IDS-73 unswt Eon|Eoff n/6 (7600-02, 7612-14) · IDS-70 E|B n/6 · IDS-71 C+E n/3`.
AS OF 22/11/2026 01:15 UTC — IDS-73 RERUN = IDS73b (Luiz 21/11 ~17:45 EST): 7600-7602 failed on the encoder guard; fix d4556ddc (supervised cuts at full width, then dedupe on the final cuts) DEPLOYED 20:05 EST via worker_swap (new worker PID 14868, replaces 4553). Three arms per seed r20421-23: control = IDS-56 encon 7492/7496/7500 (not re-flown) | Eoff = 7612-7614 (info_gain_mc, dedupe off) | Eon = 7615-7617 (info_gain_mc, dedupe on, fixed); they run after IDS-74, the resume waiter (99059) waits for them too. On 7615 check the worker log for '[CUTS] dedupe after cut_method=info_gain_mc'. IDS BLOCK cohorts: `IDS-74 unswt D|BC|V02 n/9 · IDS-73 unswt Eoff|Eon n/6 · IDS-70 E|B n/6 · IDS-71 C+E n/3`. Read each IDS73b flow vs the same-seed control (and Eon vs Eoff); post on IDS-73. IDS-74 D s1 (7603): F1 −0.46 / FPR −0.22 pp vs 7492, 3.7x wall time (posted).
AS OF 21/11/2026 22:30 UTC — IDS-74 QUEUED after IDS-73 (Luiz 21/11 ~17:20 EST): one-setting A/Bs on the production unswt recipe, clones of 7492/7496/7500: D = desirability + zrank clamp 3.0 (7603-7605), BC = balance_classes false (7606-7608), V02 = ids_vote_share 0.02 (7609-7611); prereg docs/ids74_unswt_ab_prereg.md. The IDS-73 resume waiter (PID 99059) now fires after ALL flows id>7599 (IDS-73 + IDS-74) have left 'queued'. A1 DONE n=5 (flat); A1+A2 flying. IDS BLOCK cohorts: `IDS-73 unswt E n/3 · IDS-74 unswt D|BC|V02 n/9 · IDS-70 E|B n/6 · IDS-71 C+E n/3`. Read each IDS-74 flow vs the same-seed IDS-56 control; post on IDS-74.
AS OF 21/11/2026 22:05 UTC — IDS-73 QUEUED FIRST (Luiz 21/11 ~16:40 EST: unswt = fast screen; cut E on the production unswt recipe first): flows 7600-7602 = clones of IDS-56 ms01-encon 7492/7496/7500 + ids_cut_method=info_gain_mc (prereg docs/ids73_cut_e_unswt_prereg.md). 7593-7599 are PAUSED BY DESIGN (POST /pause) — do NOT escalate; logs/ids/ids73_resume_waiter.sh (PID 99059, log logs/ids/ids73_resume_waiter.log) resumes them via POST /resume once no flow id>7599 is queued. IDS BLOCK cohorts: `IDS-73 unswt E n/3 · IDS-70 cut-method E|B n/6 · IDS-71 C+E n/3`. Read each IDS-73 flow vs the same-seed IDS-56 control (GA best_f1 · margin_val_cal · TEST); post on IDS-73.
AS OF 21/11/2026 12:50 UTC — (1) A2 DONE n=10, NOT ADOPTED (Luiz 21/11 ~07:40 EST: right direction on err/steady, not consistent; pos worse 7/10, fails 7 vs 1). (2) A1 (CTRL-57) FLYING since 07:34 EST (ab_a1.sh, s1-s5, tags ..._a1_full_sN, ends 'A1 DONE'). (3) A1+A2 QUEUED after A1: a1a2_after_a1.sh (PID 72119, 'A1A2Q:' lines) → ab_a1a2.sh, Y+F+L + np 6 / mp 10 + refine steady .40 / mid .25 / reward .10, s1-s5, ABI 60, tags ..._ffF_yld_a1a2_full_sN, ends 'A1A2 DONE'; prereg addendum in docs/ctrl57_a1_prereg.md. Line 2 for A1+A2: 'a1a2 sN (looser stopper + refine: do they fix each other's weak spots?)'. Report each A1 and A1+A2 END vs Y+F+L same seed (A1+A2 also vs A1 and A2); post on CTRL-57. FF table arms now: Y+F | Y+F+L | A2 | A1 | A1+A2 (drop Y3+L; add `--arm 'A1+A2=_a60_.*_ffF_yld_a1a2_full_s{s}$'`). (4) IDS-71 QUEUED (Luiz: 'test E with 64b as well'): flows 7597-7599 = config C (≤64b, clones of 7567-7569) + ids_cut_method=info_gain_mc, at the END of the IDS queue (after IDS-70 B); prereg docs/ids71_cut_e_c64_prereg.md. IDS BLOCK cohorts line: `IDS-70 cut-method E|B n/6 · IDS-71 C+E n/3`. Width table: add an 'E64' column (vs C) once 7597 runs.
AS OF 21/11/2026 01:20 UTC — IDS-69 CLOSED (Luiz 20/11 ~20:20 EST): 80b STAYS (96b F1 −0.045 pp on 3/3, +31% cells). IDS-70 deployed 19:46 EST (flows 7591-7593 = E, 7594-7596 = B, worker 4553). IDS BLOCK cohorts line: `IDS-70 cut-method E|B n/6`. Width table: replace the 96 column by IDS-70 E | B once 7591 ends (80 = Plane IDS-68 stays the control).
AS OF 21/11/2026 01:10 UTC — Luiz 20/11 ~20:00 EST: (1) A2 flies s1-s10 straight through (ab_a2.sh default seeds 1-10; A2 DONE after s10, ETA ~Sat 21/11 midday EST). (2) A1 (Plane CTRL-57) QUEUED after A2 regardless of the A2 verdict: logs/controller/ctrl48/a1_after_a2.sh ('A1Q:' lines; stands down on 'A2 ABORT:' / 'A2 CHAIN: REFUSED') then ab_a1.sh: Y+F+L with --neurons-patience 6 --memory-patience 10 (was 3 / 2), no refine, s1-s5, ABI 60, tags ..._a60_..._ffF_yld_a1_full_sN, ends 'A1 DONE'; prereg docs/ctrl57_a1_prereg.md. Line 2: 'a1 sN (looser stopper on Y+F+L: does the search keep improving steady?)'. Report each A1 END vs Y+F+L same seed; post on CTRL-57. A2 adoption + A1+A2 = discussion with Luiz in the morning. (3) IDS-70 UNCHANGED (Luiz: no grid-only screen; E then B n=3 at the full 80b recipe). FF table arms during A2/A1: Y+F | Y+F+L | Y3+L | A2 | A1 (add `--arm 'A1=_a60_.*_ffF_yld_a1_full_s{s}$'`).
AS OF 21/11/2026 00:40 UTC — Y3+L (Plane CTRL-65) CLOSED AT n=5, NO s6-s10 (Luiz 20/11 ~19:20 EST: 'n=5 is good enough … go to A2'); at n=4 it trails Y+F+L err +0.063° / steady +0.033° on 4/4 seeds. When s5 ENDS post the n=5 readout on CTRL-65 (vs Y3 AND vs Y+F+L) and mark it closed. A2 CHAIN ARMED: logs/controller/ctrl48/chain_abi60_a2.sh (PID 95936, 'A2 CHAIN:' lines in runs.log) waits for 'Y3L DONE' → merges this branch into ctrl60-mid-window (worktree .claude/worktrees/agent-ab1556f76be012006) → cargo test ram_controller → determinism gate flag-off ABI 60 x2 vs 59 on the Y+F+L s1 argv (logs/controller/detgate/c60_*) → pytest ctrl60/ctrl58 + mid parity → merges into main tree + push → refine smoke → exec ab_a2.sh: A2 = Y+F+L + --refine-fitness --refine-w-steady 0.40 --refine-w-mid 0.25 --refine-w-reward 0.10, s1-s5, ABI 60, tags ..._a60_..._ffF_yld_a2_full_sN, ends 'A2 DONE' (abort 'A2 ABORT'; chain failure = 'A2 CHAIN: REFUSED', ABI 59 restored). Short detgate/smoke runs are NOT results. Line 2: 'a2 sN (refine fitness steady/mid on Y+F+L: less steady + transient err?)'. Report each END vs Y+F+L same seed; post on CTRL-58. FF table: drop D+F and Y3, add `--arm 'A2=_a60_.*_ffF_yld_a2_full_s{s}$'` (arms Y+F | Y+F+L | Y3+L | A2).
AS OF 20/11/2026 17:05 UTC — IDS-70 DEPLOY ARMED (Luiz 20/11: build ids_cut_method, queue arms E and B). Branch origin/ids-cut-method (a8cbf100 + 2d0aa05d; quantile byte-identical, E/B match the pre-check, no leakage; tests pass). logs/ids/deploy_ids70_waiter.sh (PID 67069, log logs/ids/deploy_ids70_waiter.log) waits for 7590 terminal + 0 running/queued → merges the branch, worker_swap (no wheel, ABI 29), checks a NEW worker pid, then logs/ids/queue_ids70.sh POSTs 6 flows (arm-major: E = info_gain_mc r20421-23, then B = xgb_splits r20421-23), each verified for experiments + the stored param. A brief worker restart after 7590 is EXPECTED. On the first IDS-70 flow check the worker log for `cut_method=info_gain_mc` and `[CUTS] … 1104 total bits` and no UNKNOWN PARAM. IDS BLOCK cohorts line: `IDS-70 cut-method E|B n/3`. Readout per flow vs the fixed-80b control (Plane IDS-68) same seed; post on IDS-70. Compression merged (7fd1a425). The controller does not import the IDS encoder (checked).
AS OF 20/11/2026 16:45 UTC — Y3+L ARMED (Plane CTRL-65; Luiz pre-approved, condition met: per-axis VAL split shows the Y3−Y+F gap is all yaw, ~90% of the yaw err gap is transient). logs/controller/ctrl48/y3l_after_yld610.sh ('Y3L:' lines) waits for the Y+F+L s6-s10 waiter 78821, then ab_y3l.sh flies Y3 + --yaw-centred-ladder dense, no F, s1-s5, ABI 59, tags ..._dmy03_yld_full_sN, ends 'Y3L DONE'. Line 2: 'y3l sN (Y3 + dense yaw ladder: pure-table catch-up on the yaw transient)'. Report each END vs Y3 AND vs Y+F+L same seed; add `--arm 'Y3+L=_a59_.*_dmy03_yld_full_s{s}$'` to the FF table (drop D+F if width demands). The steady gap = per-unit standing yaw offset +0.036° → --delta-max-yaw gain pre-check offline (flight-dynamics), to Luiz before any flight. Queue: Y+F+L s6-s10 → Y3+L s1-s5 → ABI 60 install + gate → A2 (CTRL-58) on Y+F+L.
AS OF 20/11/2026 16:05 UTC — Luiz 20/11: Y3 (Plane CTRL-63) CLOSED at n=5, NO s6-s10. Goal now: make Y3 catch Y+F+L (Y3+L or the gain pre-check, per the per-axis split in logs/controller/ctrl48/y3_gap/) or improve Y+F+L (A2 = Plane CTRL-58, then A1 = CTRL-57). Queue: Y+F+L s6-s10 → ABI 60 install + gate → A2 on Y+F+L.
AS OF 20/11/2026 15:40 UTC — NAMING RULE (Luiz 20/11): every piece of work gets a Plane story; only Plane ids are written as IDS-x / CTRL-x. Story map: CTRL-61 = F on bases D/Y (base Y+F), CTRL-62 = dense yaw ladder L (ADOPTED, base Y+F+L; s6-s10 flying), CTRL-63 = Y3 (--delta-max-yaw 0.3, no F), CTRL-57 = A1, CTRL-58 = A2, CTRL-60 = cell compression (PEF build), CTRL-59 = bibliography; IDS-68 = fixed-80b cohort (flows 7585-7587), IDS-69 = fixed-96b cohort (flows 7588-7590), IDS-62..67 = UNSW levers A-F (A ensemble and E FPGA scoping STARTED 20/11, offline). In the IDS BLOCK 'cohorts:' line write the cohort by its Plane id, e.g. `IDS-69 fixed-96b 2/3`, never the flow-name prefix 'IDS63'. In the width table legend: 80 = Plane IDS-68, 96 = Plane IDS-69. Post each END/readout as a comment on its story.
AS OF 20/11/2026 15:00 UTC — IDS HOLD + LEVER ORDER (Luiz 20/11 ~10:00 EST): NO cicids or ciciot flows (and no resuming any held flow) until the UNSW levers are settled. Lever stories on Plane (Backlog, under IDS-1), in Luiz's order: IDS-62 = A seed-ensemble vote (offline VAL), IDS-63 = B supervised cut points, IDS-64 = C feature selection, IDS-65 = D width vs count at equal cells (64b), IDS-66 = E FPGA fit check (Vivado, parallel), IDS-67 = F lossy membership (gated on E). NAME CLASH: Plane story IDS-62 (ensemble) is NOT the IDS62 cohort (fixed-80b, tracked on Plane IDS-61) — always write 'Plane IDS-6x' vs 'cohort IDS6x'. After IDS63 s3 (7590) ends the worker is idle with only held flows — expected, not an escalation. Controller PEF compression build: branch ctrl-pef64-export (agent), Plane CTRL-60.
AS OF 20/11/2026 12:20 UTC — QUEUE (Luiz 20/11 ~07:15 EST, 'yes for all'): (1) **Y+F+L s6-s10 BEFORE A2**: logs/controller/ctrl48/yld610_after_dy3.sh (PID 78821, 'YLD610:' lines) waits for the Y3 waiter 26448, then ab_yawladder.sh YLD_SEEDS='6 7 8 9 10' (tags ..._ffF_yld_full_s6..s10, ABI 59, ends a second 'YLD DONE'). Report each END vs Y+F same seed. (2) Y3 s6-s10 AFTER A2 (not armed yet). (3) After Y3 n=5: per-axis split on the Y3 winners (offline, dmax_yaw/dmy_axis.py); if the remaining gap to Y+F is TRANSIENT, queue Y3+L (Luiz pre-approved, conditional); if it is a standing yaw OFFSET, bring the --delta-max-yaw 0.33/0.36 pre-check to Luiz instead. Y3+F+L not planned. (4) ABI 60 install + determinism gate now happens after YLD610 ends (no ABI-59 block armed), then A2 on base Y+F+L. (5) Cell-compression size/cost measurement (controller + IDS winners) running OFFLINE (wnn-specialist; outputs logs/compression_probe/), no flights, no worker contact. Queue order: Y3 s3-s5 → Y+F+L s6-s10 → ABI 60 gate → A2 → Y3 s6-s10.
AS OF 20/11/2026 11:40 UTC — LUIZ RULINGS (20/11 ~06:30 EST): (1) **BASE = Y+F** (D+F dropped; F-on-D confirmation moot). (2) **Dense yaw ladder ADOPTED → NEW BASE = Y+F+L** (Y+F + `--yaw-centred-ladder dense`): Luiz reads 'consistently better, not worse' as adopt — no magnitude bar (n=5 err −0.016°, steady −0.004°, pos 0.000, 0 fails; better on 3/5, worse on none beyond 0.01°). (3) Y3 keeps flying to n=5 as the 'can we drop F?' question; its follow-up is pure-table only. A2 now targets base Y+F+L. Readouts: say 'consistently better / not worse', never 'below the prereg threshold' for such a lever.
AS OF 20/11/2026 09:15 UTC — DENSE LADDER BLOCK DONE n=5 (03:34 EST): Y+F+L − Y+F paired err −0.016° / steady −0.004° / pos 0.000 / fails 0 vs 0 of 17500; err better on 3/5 seeds (s1 −0.02, s2 −0.02, s3 −0.05, s4 0.00, s5 +0.01). Does NOT meet the prereg rule (needs ≥ 0.03° and ≥ 4/5) — verdict is Luiz's; per-axis yaw check still to run. Y3 BLOCK FLYING since 03:34 EST (ab_dmaxyaw03.sh PID 73648; s1 confirms dmax_yaw=0.3, yaw:centred). FF box table arms are now D+F | Y | Y+F | Y+F+L | Y3 (D dropped to keep the width; M|Y|D table still carries D): `--arm 'D+F=_a59_.*_ffD_F_full_s{s}$' --arm 'Y=_dmyY_full_s{s}$|_n10Y_full_s{s}$' --arm 'Y+F=_a59_.*_ffF_full_s{s}$' --arm 'Y+F+L=_a59_.*_ffF_yld_full_s{s}$' --arm 'Y3=_a59_.*_dmy03_full_s{s}$'`. Report each Y3 END vs Y AND vs Y+F, same seed. After DY3 DONE: no ABI-59 block is armed -> merge ctrl60-mid-window, install ABI 60, determinism gate, smoke; A2 waits for Luiz's base call (still open: Y+F vs D+F; F-on-D ADOPT confirmation).
AS OF 19/11/2026 22:45 UTC (later than the 22:55 entry's rulings; newest) — Y3 BLOCK ARMED (Luiz 19/11 ~18:40 EST: 'is F needed at all?'). C2 pre-check = NO-GO (a longer yaw leak RAISES the trim-proportional offset; the yaw bank holds G = delta_max_yaw/(1-leak) times the label, G = 1.67 on Y). `--delta-max-yaw 0.3` makes G exactly 1. logs/controller/ctrl48/dy3_after_yld.sh (PID 26448, 'DY3:' lines) waits for the dense-ladder waiter 27425 to end, then ab_dmaxyaw03.sh flies arm Y3 = base + --delta-max-yaw 0.3, NO F, quantile ladder, s1-s5, ABI 59, tags ..._a59_..._dmy03_full_sN, ends 'DY3 DONE' (abort 'DY3 ABORT'). Prereg docs/ctrl48_dmaxyaw03_prereg.md. Line 2: 'dmy03 Y3 sN (yaw decode gain 1, no F: is F needed at all?)'. Report each END as Y3 vs Y AND vs Y+F, same seed. Queue order: F on Y s6-s10 -> dense ladder L s1-s5 -> Y3 s1-s5. When a block starts add its arm to the tick's FF box table (`--arm 'Y+F+L=_a59_.*_ffF_yld_full_s{s}$'`, `--arm 'Y3=_a59_.*_dmy03_full_s{s}$'`). ABI 60 (branch ctrl60-mid-window, mid-window row only, built + tested, NOT installed): merge + install + determinism gate only when NO ABI-59 block is armed or flying (i.e. after DY3 DONE), then A2. C2 scratch worktree/branch removed.
AS OF 19/11/2026 22:55 UTC — LUIZ RULINGS (19/11 ~17:50 EST): A2 weights CONFIRMED (steady 0.40 / mid 0.25 / tail 0.15 / reward 0.10 / pos 0.10); trim-coarseness measurement is enough (Route A does not fly); F = one sentence + ablation row, FINAL; ABI 60 branch being STRIPPED of the P-term (new branch ctrl60-mid-window = mid-window row only; install + determinism gate at a block boundary, by hand); C2 pre-check (yaw-only longer accumulator memory) running OFFLINE on VAL (no flight) — result appended to docs/ctrl60_pure_table_routes_spec.md.
AS OF 19/11/2026 22:25 UTC — LUIZ RULINGS (19/11 ~17:20 EST). (1) **Lever 3 (float yaw P-term) DROPPED**: stage 0 showed P alone is weak (VAL yaw 1.55-1.87x the label law); branch ctrl59-yaw-p-ff (ABI 60, not merged, not installed) is kept only for the A2 mid-window scorer row until Luiz decides. (2) **F stays** (one sentence + ablation row in the paper); pure-table routes being specced: docs/ctrl60_pure_table_routes_spec.md (finer cuts on the trim input, F without a multiplier). (3) A2 uses the exact 0.3-1.6 s window on ABI 60 (agreed); A2 weights still pending Luiz. (4) Paper positioning + bibliography = Plane CTRL-59 (under CTRL-1); survey docs/papers/nn_drone_controller_survey.md. (5) **FF TABLE = FULL, ALL SEEDS, BOX STYLE on every tick** (Luiz: 'show all seeds, like the M|Y|D table'): print the VERBATIM fenced output of `python3 scripts/ctrl_seed_table.py --style box --seeds 1-10 --arm 'D=_dmD_full_s{s}$|_n10D_full_s{s}$' --arm 'D+F=_a59_.*_ffD_F_full_s{s}$' --arm 'Y=_dmyY_full_s{s}$|_n10Y_full_s{s}$' --arm 'Y+F=_a59_.*_ffF_full_s{s}$' --ref 'MPCOF eq-info=100.00,0.691,0.165,0.357,0'` — never an excerpt, and NO --delta columns (Luiz 19/11: they make the table wrap in the terminal; state the paired deltas in one sentence under the table instead).
AS OF 19/11/2026 19:20 UTC — Y+F GAP LEVERS (Luiz 19/11 ~14:15 EST, after the flight-dynamics gap report: the residual Y+F gap to MPCOF eq-info is a yaw TRANSIENT, yaw input blind inside ±0.39°). (1) **Dense yaw ladder A/B ARMED**: logs/controller/ctrl48/yld_after_ffy.sh (PID 27425, 'YLD:' lines) waits for the F-on-Y driver 58458 to end, then ab_yawladder.sh flies arm L = Y+F with `--yaw-centred-ladder dense` (replaces the base's quantile ladder), s1-s5, ABI 59, tags ..._a59_..._ffF_yld_full_sN, ends 'YLD DONE' (abort 'YLD ABORT'; the driver refuses to fly without docs/ctrl48_yawladder_prereg.md). B rows = the existing Y+F rows, same seed. Line 2: 'yld L sN (dense yaw ladder on Y+F: proportional yaw inside ±0.39°, less err?)'. Report each END as pair Y+F vs Y+F+L (stable/err/steady/pos/fails). Add arm `Y+F+L=_a59_.*_ffF_yld_full_s{s}$` + `--delta 'Y+F+L:Y+F'` to the FF table once the first L run starts. (2) A2 draft gets a mid-window (0.3–1.6 s) err term before it flies (docs/ctrl58_a2_prereg.md amendment). (3) Float yaw P-term (extend F; Rust, ABI 60) NOT held — spec docs/ctrl59_yaw_pterm_spec.md, build in a worktree; never install while an ABI 59 block flies (drivers assert ABI 59). Luiz leans Y+F as the base; the formal D+F vs Y+F call still comes at F-on-Y n=10.
AS OF 19/11/2026 15:20 UTC — FF TABLE = D | D+F | Y | Y+F (Luiz 19/11: the two pair tables both said "B" for different bases). Each tick prints ONE FF table from the ctrl-seed-table skill's "FF comparison" invocation (arms named by recipe, Δ D+F−D and Y+F−Y), then the M | Y | D box table. F on D: n=10 DONE 09:21 EST, meets the ADOPT rule (10/10 seeds; Δ err −0.139 / steady −0.130 / pos −0.002; fails 2 vs 0 of 35000) — Luiz to confirm. F on Y flying since 09:22 EST (ETA ~20:00 EST); then D+F vs Y+F picks the base for CTRL-58 A2 (docs/ctrl58_a2_prereg.md).
AS OF 19/11/2026 11:10 UTC — LUIZ RULINGS + TABLE SKILL (19/11 ~06:00 EST). (1) **D is the delta-gain base** (Luiz: 0 fails, 100% stable, lower err+steady; pos the only loss and still better than MPCOF) — the fitness-only prereg read pointing to Y is overruled. (2) **IDS62 fixed-80b = ADOPT** (Luiz reads a win as dF1 > 0: 3/3 F1 up, mean FPR lower, acc higher). (3) **F on Y too**: logs/controller/ctrl48/ff_on_y_after_d.sh (PID 58458, 'FFY:' lines) flies arm F on base Y s1-s10 (ABI 59, tags ..._a59_..._ffF_full_sN) after the base-D FF block ends; D+F vs Y+F is the decision. (4) **Every controller table comes from the `ctrl-seed-table` skill** (`scripts/ctrl_seed_table.py`; stable FLOORED from fails). Each tick prints: the FF pair table for each active FF block (pair style, B = base rows · F = base + --yaw-trim-ff), then the M | Y | D box table — exact invocations in .claude/skills/ctrl-seed-table/SKILL.md. logs/controller/ctrl48/ymd_tick_table.py is RETIRED (replaced by the skill). Pair-table legend line: `B = D (dm D s1-5 / n10 D s6-10) · F = D + --yaw-trim-ff` (Y analogously).
AS OF 19/11/2026 02:15 UTC — ABI 59 FIRST (Luiz 18/11 ~21:15 EST: "fix 59 and run on 59; if you need my answer to fix, run on 58"). Orchestrator re-armed as PID 50188 (38048 stopped before it acted). If runs.log shows `OVERNIGHT: HOLD` (chain REFUSED / ABI 59 not installed): at that tick, diagnose the CTRL58 CHAIN REFUSED line + logs (worktree /Users/lacg/wnn-ctrl58, logs/controller/ctrl48/c58_chain_*.log / gate logs), fix in the ctrl58 worktree, re-run the failed steps (cargo/gate/install/pytest/merge+push), and when ABI 59 is installed write `59` to logs/controller/ctrl48/overnight_ff_go. Write `58` there ONLY if the fix needs Luiz's decision (then say what, in the tick). The offline n10 scoring runs regardless of the hold.
AS OF 19/11/2026 02:05 UTC — D PRE-APPROVED, OVERNIGHT ARMED (Luiz 18/11 ~21:00 EST: "D is pre-approved … do everything I need to decide by the morning"; he may stop it then, runs are kept). logs/controller/ctrl48/overnight_d_ff.sh (PID 38048; 'OVERNIGHT:' lines in runs.log) waits for N10 DONE + the CTRL-58 chain (12515) to end, then (a) FF block on base D, ARM F ONLY, s1-s10 (prereg docs/ctrl48_yawff_prereg.md Addendum 2; tags ..._a<ABI>_..._ffD_F_full_sN; B = existing D rows dm D s1-5 / n10 D s6-10, argv-identical + determinism-gated) and (b) offline scoring of all n10 stage candidates (6 lanes) → logs/controller/ctrl48/ymd_stage/ymd_table_n10.txt (pooled n=10 fitness-only verdict, section 5). Line 2 for an ffD_F run: 'ffD F sN (yaw trim feed-forward on base D: less standing yaw offset?)'. Report each ffD_F END as a compact pair `B = D (same seed) · F = D + --yaw-trim-ff` with stable/err/steady/pos/fails and the F−B column. Note at n=5 (s1-s5) fitness-only: D−Y passes all three thresholds, D−M fails pos by a hair (+0.0106 vs 0.010) — Luiz's call in the morning. Attitude-only D (thrust bank kept at 0.6) needs a NEW Rust per-bank flag (only --delta-max-yaw exists) — proposal for the morning, not built.
AS OF 19/11/2026 01:45 UTC — IDS WIDTH TABLE ON EVERY TICK (Luiz 18/11: "every tick we will have both tables"). After the IDS BLOCK lines, print a blank line, the legend `C = unswr config C (≤64b) · 80 = IDS62 fixed 80b · 96 = IDS63 fixed 96b · classical = Luiz's target rows, same random_3way TEST · cell = GA best_f1 · margin_val_cal · TEST`, then the fenced output of `python3 scripts/ids_width_tick_table.py` VERBATIM (classical rows on top; s1-s3 rows; `flying` + elapsed hours for a running flow; mean row = PAIRED over seeds where every arm with results is done). Columns are fixed by Luiz: F1, FPR, acc, cells/neurons, bits, hours. Classical rows = 5-seed means (r20419-23) from logs/ids/unsw_headroom_1611/bl_random_3way_{thermo64,raw}.jsonl, acc included; classical source story = Plane IDS-10 (Luiz 18/11). Read 96 as a plain per-neuron width (Luiz confirmed 18/11).
AS OF 19/11/2026 01:30 UTC — IDS63 = FIXED 96b ARMED (Luiz 18/11 ~20:30 EST; prereg docs/ids63_unswr_fixed96_prereg.md): logs/ids/queue_ids63_after_swap.sh (PID 95310) waits for '[swap] DONE' in logs/worker_swap_ctrl58.log + worker up, then queues 3 flows (r20421-23, min=max=96, bits_grid [96]) via scripts/queue_ids_unswr_fixed_width.py. Primary pair = IDS62 80b same seed; C descriptive. Luiz: 80b = ADOPT so far; target = RF raw top-20 95.81 / 0.288. ~13-16 h per flow. Held flows stay PAUSED. IDS BLOCK cohorts: `IDS62 n/3 (unswr fixed-80b) · IDS63 n/3 (fixed-96b, after swap) · held: 7535, IDS59 0/3, IDS48c, ciciot, IDS56UC 18`.
AS OF 18/11/2026 19:20 UTC — M/Y/D TABLE ON EVERY TICK (Luiz 18/11: "add it to every tick"). After the six controller lines (and any END pair), print a blank line, the legend `M = base (delta-max 0.6) · Y = M + --delta-max-yaw 0.5 · D = M + --delta-max 0.5 (all banks) · MPCOF eq-info = the COMPARATOR`, then the fenced output of the `ctrl-seed-table` skill's M | Y | D invocation VERBATIM (s1 → current seed, `flying` for the running arm, mean row over seeds where all three arms ended). Do NOT add alt / pos_hold / dz_hold columns, and do NOT add the shipped no-bias-comp MPCOF row (Luiz: only the MPCOF we are trying to beat). Luiz leans D (18/11) but the prereg verdict (fitness-only re-pick after N10 DONE) still decides.
AS OF 18/11/2026 15:10 UTC — WORKER SWAP ARMED (Luiz 18/11): logs/ids/worker_swap_ctrl58_waiter.sh (PID 14676) waits for 7587 terminal + 0 running/queued flows, then worker_swap.py installs the ram_core single-gate rebuild (behaviour-identical, worker ABI stays 29). A brief worker restart after IDS62 is EXPECTED. After the swap: confirm worker up, ABI 29, and held flows still paused (pause_requested intact).
AS OF 18/11/2026 14:45 UTC — CTRL-58 ABI 59 CHAIN ARMED: after '<ts> N10 DONE' → chain_abi59_ctrl58.sh (PID 12515, re-armed after the ram_core one-implementation fix adf8e721, worktree /Users/lacg/wnn-ctrl58; 'CTRL58 CHAIN:' lines in runs.log) merges main, cargo, ABI-58 gate leg, installs ABI 59, 2 legs + compare, Python suites, merges/pushes. NO flight launched — A1 (CTRL-57) / A2 (CTRL-58) wait for Luiz. Short detgate runs after N10 DONE are NOT results.
AS OF 18/11/2026 11:45 UTC — N10 EXTENSION FLYING (Luiz 18/11): logs/controller/ctrl48/ab_n10_ymd.sh, ABI 58, arms M / Y (--delta-max-yaw 0.5) / D (--delta-max 0.5), s6-s10 seed-major, 15 runs ~15-17 h, tags ..._a58_..._n10{M,Y,D}_full_sN, ends 'N10 DONE'. Prereg docs/ctrl48_n10_ymd_prereg.md: decision on the FITNESS-ONLY re-pick (offline, every candidate scored) + stage table, pooled n=10. Tick: report each Y/D END as pair vs n10 M same seed (and Y vs D), flag headline stage. Line 2: 'n10 <arm> sN (Y vs D: which delta-gain base, steady vs pos trade)'. FF block re-launch waits for this verdict.
AS OF 18/11/2026 10:45 UTC — FF BLOCK STOPPED (Luiz 18/11 ~05:30 EST; F s1 killed, not a result). Box idle except OFFLINE stage-for-stage M/Y/D scoring (flight-dynamics agent; no phased_ga). Next: n=10 extension s6-s10 (M?/Y/D, Luiz deciding M), then FF block re-launched on the chosen base. IDS62 7585 DONE + VALID (all 80b): r20421 +0.164 F1, 2.89M cells, 12.6 h; 7586 running.
AS OF 18/11/2026 04:35 UTC — FF CHAIN ARMED (Luiz 17/11 'start overnight'): after '<ts> DMY DONE' → CTRL-56 watcher (PID 93711, merge + gate, log logs/controller/ctrl56_gate/merge.log) → chain_abi58_to_ff.sh (PID 94211, worktree /Users/lacg/wnn-abi58; 'FF CHAIN:' lines in runs.log): verdict GO (base Y) → cargo + determinism gate ABI 57 vs 58 → flag-on smoke → merge/push → ab_yawff.sh arms B (= Y: M + --delta-max-yaw 0.5, re-flown a58) / F (B + --yaw-trim-ff), s1-s5, tags ..._a58_..._ff{B,F}_full_sN, ends 'FF DONE' (abort 'FF ABORT'). Prereg docs/ctrl48_yawff_prereg.md (whole-vector rule; expectation: hold yaw offset ~−12%). Short detgate/smoke runs between blocks are NOT results. Line 2 for F: 'ff F sN (yaw trim feed-forward bypasses the delta-law gain: less standing yaw offset?)'.
AS OF 17/11/2026 20:35 UTC — IDS62 = 80b REDO FLYING (fixed width: min_bits=max_bits=80, bits_grid [80]; prereg docs/ids62_unswr_fixed80_prereg.md, Plane IDS-61→62): flows 7585-7587 (r20421-23, paired C 7567-7569), 7585 started 15:27 EST, ~7-9 h each. 7584 CANCELLED (void). Validity check before reading F1: every neuron of the GA best_f1 final genome = 80 bits. 7535 + IDS59 + all held stay PAUSED (Luiz). IDS BLOCK cohorts: `IDS62 n/3 (unswr fixed-80b) · held: 7535, IDS59 0/3, IDS48c, ciciot, IDS56UC 18`.
AS OF 17/11/2026 19:45 UTC — IDS61 VOID (GA never >64 bits) — Luiz: fix + REDO 80b BEFORE IDS59. 7584 PAUSED by design; ids-security agent diagnosing/fixing (possible worker swap at idle), then queues the redo n=3 (new IDS id). 7535 + IDS59 + all held stay PAUSED. Worker idle until the redo flows are queued — expected, not an escalation. IDS BLOCK cohorts: `IDS61 VOID · IDS-80b redo pending · held: 7535, IDS59 0/3, IDS48c, ciciot, IDS56UC 18`.
AS OF 17/11/2026 19:15 UTC — NEXT BLOCK ARMED (Luiz 17/11): after 'DMX DONE' → wait_dmx_then_abi57.sh installs ABI 57 + determinism gate (log logs/controller/ctrl48/abi57_gate.log, runs.log 'ABI57 WAITER' lines) → chain_abi57_to_dmy.sh (on PASS) merges ctrl48-abi57, pushes, launches ab_dmaxyaw.sh: arms M (base, a57) / Y (M + --delta-max-yaw 0.5), s1-s5 seed-major, tags ..._a57_..._dmy{M,Y}_full_sN, ends 'DMY DONE' (abort 'DMY ABORT', chain failures 'DMY CHAIN:'). Prereg docs/ctrl48_dmaxyaw_prereg.md. Short 'detgate' runs between the blocks = determinism gate, not results. Line 2 for Y: 'dmy Y sN (yaw-only gain 2→1.67: D's attitude gain without the z cost?)'. Report Y vs dmy M (pair) + vs dm D same seed (descriptive).
AS OF 17/11/2026 18:40 UTC — DELTA-GAIN Amendment 1 (Luiz): NO alt guard — pos is the 3-D error incl. altitude; judge the WHOLE vector (stable/err/steady/pos/fails); alt, pos_hold, dz_hold descriptive only. ABI 57 (--delta-max-yaw) building in a worktree — NOT installed until 'DMX DONE' (driver asserts ABI 56 before every run).
AS OF 17/11/2026 14:25 UTC — DELTA-GAIN BLOCK FLYING (Luiz 17/11): logs/controller/ctrl48/ab_dmax.sh (detached PID 12734), ABI 56, arms M (adopted base re-flown at a56, --delta-max 0.6) / D (M + --delta-max 0.5), s1-s5 SEED-MAJOR, 10 runs ~10-12 h, tags C-S2-d_wposx2_a56_rf_c200_dc_biasin_ms01_P_both_L1_dm{M,D}_full_sN, END lines in runs.log, ends 'DMX DONE' (abort 'DMX ABORT'). Prereg docs/ctrl48_dmax_prereg.md. Line 2: 'dm <arm> sN (D: delta-law gain 2→1.67 cuts the trim-proportional yaw offset? | M: a56 base control)'. Report D ENDs as compact pair A = dm M (same seed) · B = dm D with pos_hold/dz_hold + alt (D changes the collective too — alt is a guard); M's END vs yfe M same seed (descriptive determinism check). Expectation: steady −0.04..−0.10, err not worse; flag wrong-direction trends. s2 re-fly DONE (= yfe C s2 byte-identical); ABI 56 merged; determinism gate PASS.
AS OF 17/11/2026 12:20 UTC — DETERMINISM + ABI 56 (Luiz 17/11): (1) s2 divergence RE-FLY flying: logs/controller/ctrl48/refly_yfeC_s2.sh, tag ..._yfeC_full_s2_refly (ABI 55, ~1.2 h, END in runs.log, .done marker, env in .env) — line 2: 'yfe C s2 re-fly (determinism: does it reproduce yfe C s2?)'; report its END vs yfe C s2 AND 10b C s2. (2) ABI 56 build in progress (axis_out on WNN scorer, per-gen digest + env provenance, determinism gate) — after the re-fly, short phased_ga runs tagged 'detgate' may appear: say 'determinism gate, not a result'. CPU/GPU gap ticket = Plane CTRL-54.
AS OF 17/11/2026 11:30 UTC — HEADING BLOCK CLOSED, --obs-yaw-from-att-est ADOPTED (Luiz 17/11): n=5 steady −0.052° (4/5), err +0.002, pos 0, fails 2 vs 2. NEW CONTROLLER BASE = both_L1 + --zrank-pos-floor auto + --obs-yaw-from-att-est (ABI 55); its per-seed rows = yfe M s1-s5 (tags ..._a55_..._yfeM_full_sN). No block flying until Luiz picks the next step.
AS OF 17/11/2026 02:15 UTC — IDS HOLD (Luiz 16/11 ~21:10 EST): 7535 (IDS56C cicids lattice) + IDS59 7574-7576 PAUSED via POST /pause BY DESIGN — do NOT resume, do not escalate. Order now: P2 = IDS60 unswt CE20 (5 flows, being created by the ids-security agent) → P3 = IDS61 unswr max_bits 80 n=3 (only if its VAL gate passes) → then Luiz discusses next steps (resume 7535/IDS59 only on his word). P1 tie-block probe runs OFFLINE in parallel (no flows). A brief idle worker between 7535's pause and IDS60's creation is expected. IDS BLOCK cohorts: `IDS60 n/5 (unswt CE20) · IDS61 n/3 (unswr b80, if gated) · held: 7535, IDS59 0/3, ciciot, IDS56UC 18`.
AS OF 17/11/2026 01:50 UTC — IDS58 CLOSED n=5 (Luiz 16/11): C (vote nb02 + 64b) ADOPTED for unswr under non-inferiority (§6.3 REJECT: mean dF1 +0.127 < +0.15); Plane IDS-58 5278e2be + dca38730. ids-security agent investigating unsw headroom + unswr/unswt vs RF/XGB (no queue changes). ciciot + IDS56UC STAY PAUSED until Luiz decides after that. 7535 running → 7574-7576. IDS BLOCK cohorts: `IDS56C n/6 (cicids lattice; ciciot held) · IDS57 5/5 · IDS58 5/5 DONE (C adopted) · IDS59 n/3 · IDS56UC held 18`.
AS OF 17/11/2026 00:35 UTC — HEADING BLOCK FLYING (Luiz 16/11 'yes, launch the heading block'): logs/controller/ctrl48/ab_yfe.sh (detached PID 78752), ABI 55, arms C (10b C recipe re-flown at a55) / M (C + --obs-yaw-from-att-est), s1-s5 SEED-MAJOR, 10 runs ~10-12 h, tags C-S2-d_wposx2_a55_rf_c200_dc_biasin_ms01_P_both_L1_yfe{C,M}_full_sN, END lines in runs.log, ends 'YFE DONE' (abort line 'YFE ABORT'). Prereg docs/ctrl48_yfe_prereg.md. Line 2: 'yfe <arm> sN (M: Mahony heading cuts yaw steady? | C: a55 control)'. Report M ENDs as compact pair A = yfe C (same seed) · B = yfe M, with pos_hold/dz_hold, alt-off ref rows; C's END vs 10b C same seed (descriptive: does the a55 re-fly reproduce?). Expectation: steady ≥0.04° better, err not worse — flag wrong-direction trends (Luiz's expectation-consistency rule).
AS OF 17/11/2026 00:00 UTC — YAW LEVERS (Luiz 16/11): lever 1 = Mahony heading (--obs-yaw-from-att-est, ABI 55 build in progress; a short phased_ga SMOKE with 'smoke' in its tag may appear — say 'ABI 55 smoke, not a result'); lever 2 = OFFLINE pre-check of yaw trim feed-forward (--yaw-trim-ff spec). Planned block after both: C · C+heading · C+heading+ff on s1-s5 (Luiz's go needed). No block flying.
AS OF 16/11/2026 23:30 UTC — YAW WORK (Luiz 16/11): L2y′ CLOSED (no info gain). Two parallel workstreams, NO block flying: (#3) yaw FLOOR — MPCOF oracle-fed vs est-fed per-axis split, needs a ram_controller per-axis trace export (controller wheel only, swap-free); its teacher/eval processes are measurements, not runs — say 'yaw-floor measurement' on line 2; (#2) OFFLINE pre-check of a finer centred yaw_err ladder / more yaw_err bits on C VAL traces (analysis only). Controller lines: 'idle — yaw floor (#3) + ladder pre-check (#2)' unless a process is up. IDS block unchanged.
AS OF 16/11/2026 22:40 UTC — BLOCK 10b CLOSED (Luiz 16/11 ~17:35 EST): NOTHING ADOPTED (Y not-adopt; P/H fail the err guard; YP/YH moot). Driver 75178 killed, H s5 killed (not a result). NO controller block flying. Plane CTRL-48 comment 705966ab. Next: INVESTIGATION (no runs) of why L2y′ did not improve err/steady. Ticks: controller lines show 'idle — investigation' (0 controller expected; a phased_ga process may be an offline analysis by the investigation, say so). IDS block unchanged.
AS OF 15/11/2026 20:35 UTC — BLOCK 10b AMENDMENT 1 (Luiz 15/11): arms YP (L2y′ + L3 ranked on pos) and YH (L2y′ + L3 ranked on pos_hold) added; driver is now logs/controller/ctrl48/ab_block10b6.sh (detached PID 75178; the 4-arm driver 85651 was killed while H s1 flew — the new driver adopts H s1's END when it exits). Seed order C Y P H YP YH, 60 runs ≈ 60 h, tags ..._10b{C,Y,P,H,YP,YH}_full_sN. YP/YH: pair vs their L3 arm (P / H) AND vs C; pole3 ref rows. Line 2 for YP/YH: 'does L2y′ add on top of L3 (pos | pos_hold ranking)?'.
AS OF 15/11/2026 17:20 UTC — BLOCK 10b FLYING (Luiz 15/11 'yes, launch'): logs/controller/ctrl48/ab_block10b.sh (detached PID 85651), ABI 52, arms C (L1 + floor = control) / Y (+L2y′ --obs-yaw-trim-err-p) / P (+L3 pole3, ranked on pos) / H (+L3, --fit-pos-metric hold), floor --zrank-pos-floor auto in all, s1-s10 SEED-MAJOR (40 runs ~40 h), tags C-S2-d_wposx2_a52_rf_c200_dc_biasin_ms01_P_both_L1_10b{C,Y,P,H}_full_sN, END lines in runs.log, ends 'BLOCK10C DONE'. Prereg docs/ctrl48_block10b_prereg.md (interim looks n=3/5/7, Luiz decides stopping). Line 2: '10b <arm> sN (Y: L2y′ cuts err/steady? | P: L3 ranked on pos | H: L3 ranked on pos_hold keeps attitude? | C: control)'. Report each END as compact pair A = 10b C (same seed) · B = arm; C's own END vs arm-1 L1 (descriptive: the floor's effect). Ref rows: alt-off for C/Y, pole3 for P/H. Show pos_hold/dz_hold.
AS OF 15/11/2026 16:00 UTC — IDS REORDER (Luiz 15/11): 7535 PAUSED so the IDS58 extension 7570-7573 runs right after 7533. Waiter logs/ids/resume_7535_after_7573.sh (detached PID 20674, log logs/ids/resume_7535_after_7573.log) POST /resumes 7535 once 7573 is running → order 7533 → 7570-7573 → 7535 → 7574-7576. 7535 paused is BY DESIGN; escalate `!!` only if 7573 is running/done and 7535 is still paused, or the waiter died before resuming.
AS OF 15/11/2026 15:50 UTC — BLOCK 10 2x2 FULLY STOPPED (Luiz 15/11): L3 halted too until the pos ZRank floor is fixed (driver 6573 killed, L3 s2 killed — not a result). NO controller block flying; a phased_ga process may be the flight-dynamics agent's OFFLINE recalc (--recalc-headline, --zrank-pos-floor) — say so, never treat it as a run. Next: ABI 52 (L2y′ + pos floor) built → install → smoke → re-plan block 10b with Luiz.
AS OF 15/11/2026 15:40 UTC — 2x2 TRIMMED (Luiz 15/11): L2y + L2y_L3 arms STOPPED (design defect, docs/ctrl48_block10_2x2_s1_diagnosis.md; skip markers *.skipped s2-s10; L2y s2 killed rc=143 — not a result). Only L1+L3 flies now (s2..s10, ~9 runs). Report L3 ENDs only (compact pair vs both_L1, pole3 ref rows); interim looks apply to L3 alone. Building (flight-dynamics agent, NOT installed, ABI 52): L2y′ + pos-only ZRank floor.
AS OF 15/11/2026 15:10 UTC — IDS QUEUE (Luiz 15/11): 7533 running, 7535 queued (cicids lattice controls); IDS58 n=5 EXTENSION 7570/7571 (A1 r20419-20) + 7572/7573 (C r20419-20) queued — Luiz's non-inferiority rule (Plane IDS-58 22f7e9d7) reported NEXT TO the original §6.3 verdict; IDS59-cicids-b64 7574-7576 queued (prereg docs/ids59_cicids_b64_prereg.md FROZEN e0f012cb, Plane IDS-59, pairs 7531/7533/7535). IDS56C ms01 7532-7542 even CANCELLED. HELD (paused) until the IDS58 extension verdict: IDS56C ciciot lattice 7537/7539/7541 + all IDS56UC 7549-7566. IDS BLOCK cohorts: `IDS56C n/6 (cicids lattice; ciciot held) · IDS57 n/5 · IDS58 n/5 · IDS59 n/3 · IDS56UC held 18`. Readouts (main session): IDS58 at 5/5, IDS59 at 3/3.
AS OF 15/11/2026 14:00 UTC — IDS58 DONE: primary AMBIGUOUS (A1 stays unswr config), secondary C vs U ADOPT; inconclusive clause NOT triggered (Plane IDS-58). Follow-up (ids-security): no further unswr run clears the bar; plan = cicids-only A1 check. RELEASED (pre-authorised) the cicids lattice controls 7533 (running 13:57Z) + 7535 (queued) via POST /resume. PENDING LUIZ: IDS59-cicids-b64 (3 flows = 7531/7533/7535 clones with max_bits 64, rule to be frozen by experiment-design first), cancel IDS56C ms01 (7532-7542 even), IDS56UC (cicids after IDS59; ciciot ~190 h), optional A1 r20419-20 (paper n=5, ~11 h). IDS BLOCK cohorts: IDS56C n/12 (2 released) · IDS56UC 0/18 paused.
AS OF 15/11/2026 12:15 UTC — BLOCK 10 2x2 FLYING (Luiz 15/11): logs/controller/ctrl48/ab_block10_2x2.sh (detached PID 6573) flies arms L2y (--obs-yaw-trim-err), L3 (--alt-integral pole3), L2y_L3 on top of each seed's both_L1 argv, s1-s10 SEED-MAJOR (30 runs, ~33 h), tags C-S2-d_wposx2_a51_rf_c200_dc_biasin_ms01_P_both_L1_{L2y,L3,L2y_L3}_full_sN, END lines in runs.log, ends 'BLOCK10B DONE'. Control = arm-1 both_L1 as flown. Prereg docs/ctrl48_block10_2x2_prereg.md + Amendment 1: INTERIM LOOKS at n=3/5/7 (99% paired t; the main session evaluates each look and Luiz decides whether to stop). Line 2: 'L1+<arm> sN (L2y: trim-referenced yaw error cuts err/steady? | L3: altitude integrator cuts pos/hold droop? | both: do they add?)'. Report each END as a compact pair table A = both_L1 · B = arm (per-arm tables), pos_hold/dz_hold columns, L3 arms under the pole3 reference rows (56ab6fb1): oracle-fed pole3 100.0 / 0.70 / 0.15 / 0.313 / 0 · MPCOF equal-info pole3 (COMPARATOR) 100.0 / 0.70 / 0.15 / 0.313 / 0 · MPCOF no bias comp pole3 99.97 / 1.36 / 0.67 / 0.293 / 1; L2y arm keeps the alt-off rows.
AS OF 15/11/2026 11:20 UTC — BLOCK 10 ARM 1 DONE: L1 ADOPTED (docs/ctrl48_block10_arm1_result.md). both_L1 = new BASE: s1-s10 mean 100.0 / err 1.07 / steady 0.47 / pos 0.338 / fails 5 vs both 1.37 / 0.77 / 0.361 / 6; 10/10 seeds better on steady+err. Next = the 2x2 on top of L1 (L1 / +L2y / +L3 / +L2y+L3, L3 with re-flown reference rows) — prereg pending Luiz. No controller run flying until then.
AS OF 15/11/2026 00:10 UTC — STRESS DONE (both 19/300000 = 0.0063% vs MPCOF no-bias-comp 5/30000 = 0.017%, p=0.06, NOT significant; docs/ctrl48_stress_test_plan.md). ABI 51 INSTALLED + merged (28288c7b); flags-off smoke reproduced block-9 s3 exactly. BLOCK 10 ARM 1 FLYING (Luiz 14/11): logs/controller/ctrl48/ab_block10_arm1.sh (detached PID 68111) flies both_L1 = each seed's block-9 both argv + --obs-tilt-ref-err, s1..s10, tags C-S2-d_wposx2_a51_rf_c200_dc_biasin_ms01_P_both_L1_full_sN, END lines in runs.log, ends 'BLOCK10A1 DONE' (prereg docs/ctrl48_block10_arm1_prereg.md). Line 2: 'both_L1 sN (L1: does a tilt-reference error input cut steady?)'. Report each END in the COMPACT PAIR form vs the SAME seed's block-9 both END (A = both · B = both_L1), 3 ref rows, running pooled fails vs the 17/35000 ceiling; pos_hold/dz_hold descriptive. Equal-info MPCOF 300-unit fail rate: flight-dynamics agent scoring (append to the stress doc).
AS OF 14/11/2026 20:40 UTC — IDS AFTER IDS58 (Luiz 14/11): when 7568+7569 are terminal the MAIN SESSION (not the tick) (1) does the prereg readout (docs/ids58_vote_b64_prereg.md: best_f1 · margin_val_cal, C vs A1 7546-48, secondary vs IDS56U 7543-45; reporting cell stays best_f1 — see Plane IDS-58); (2) launches ONE ids-security agent to decide which unswr config won and whether any further improvement is worth a run (prereg first); (3) if nothing is worth running, Luiz PRE-AUTHORISED starting the cicids + ciciot validation with the winning configuration (re-base or release IDS56C/IDS56UC to match it; tell Luiz what was released). A background waiter in the main session watches 7568/7569 (dies on CLI exit — re-check by hand). Worker idle after 7569 is BY DESIGN until then.
AS OF 14/11/2026 17:30 UTC — BLOCK 9 DECIDED (docs/ctrl48_block9_result.md bfb149a3): `both` is the BASE (s1-s10: fails 6 vs 12 /35000, steady −0.153° on 10/10, err −0.040°). STRESS TEST FLYING: logs/controller/ctrl48/stress_test.sh (detached PID 92542) re-scores both's 10 controllers on 300 test units each (30,000 episodes; MPCOF no-bias-comp row on the same episodes); progress `STRESS k/10` lines in runs.log, ends 'STRESS DONE'; readout = `python logs/controller/ctrl48/stress_result.py experiments/ctrl_stress/runs_both_s1_10.txt 300` (plan docs/ctrl48_stress_test_plan.md, descriptive). Tick line 2 during it: 'stress k/10 (300 test units per controller: how rare are fails really, vs MPCOF on the same episodes)'. Do NOT install the ABI 51 wheel until 'STRESS DONE'.
AS OF 14/11/2026 16:30 UTC — RIVAL RULING ADOPTED (Luiz 14/11; docs/ctrl_rival_row_ruling.md ca05d043; TEST confirmation f6e084e8). Controller tables carry THREE reference rows, in order: `oracle-fed (label source, bound) 100.0 / 0.69 / 0.16 / 0.357 / 0` · `MPCOF equal-info (COMPARATOR) 100.0 / 0.69 / 0.17 / 0.357 / 0` · `MPCOF no bias comp 100.0 / 1.35 / 0.68 / 0.341 / 0`; gaps are quoted vs the COMPARATOR; never write matches / on par / teacher parity / 100% stable / cheaper than MPCOF. This SUPERSEDES the single 'MPCOF 100.0 1.35 0.68 0.341 0' reference row of the 12:10 entry. BLOCK 10 APPROVED (Luiz): levers L1 (tilt-reference attitude error input), L2 (yaw ladder dense near zero), L3 (altitude integrator, applied to label + all rivals) + hold-window pos column — flight-dynamics agent implementing default-off on branch ctrl-block10-levers, ABI 51 wheel BUILT NOT INSTALLED (block 9 + stress test need ABI 50); install + prereg after the stress test. pos is task-defined (mean distance over the 2 s episode from a ~0.42 m start; floor 0.34-0.36 m for any controller) — make no pos claim.
AS OF 14/11/2026 15:30 UTC — TEACHER PROBE RESULT (docs/ctrl_indi_teacher_spec.md §10-11, VAL): INDI route CLOSED (Luiz). Bias-compensated MPCOF = 0.69° err / 0.17° steady / 0.355 m on VAL (shipped rival 1.35/0.68/0.339) = EQUAL-INFORMATION rival; the shipped MPCOF row lacks the bias info the student has since block 7. Luiz approved: one-shot TEST confirmation of the compensated rival (flight-dynamics agent, running), then experiment-design decides the paper's rival row; then investigations of the student's ~0.6° gap to its oracle-fed label source and of the ~0.35 m pos (task-level, MPCOF itself 0.34 m) -> docs/ctrl_gap_after_block9.md. Until the test confirmation lands, the MPCOF reference row in tables stays the shipped one, LABELLED 'shipped rival (no bias info)'. Stress test (300 units) tooling ready (docs/ctrl48_stress_test_plan.md): launch after the block-9 decision on the winning arm's 10 controllers: `bash logs/controller/ctrl48/stress_test.sh <list> 300` detached, then stress_result.py.
AS OF 14/11/2026 12:10 UTC — REPORT FORMAT (Luiz 14/11: standardize): every paired/head-to-head controller table uses the COMPACT PAIR form — one row per seed (ALL seeds of the comparison, e.g. s1-s10), columns `stable % | err ° | steady ° | pos m | fails` each as `A | B`, then `Δ (B − A): err · steady · pos · fails`; a pool line underneath (`running pools <range>: A x/N · B y/N (gate ceiling ...)`). ALWAYS a legend line ABOVE the table naming A and B (Luiz 14/11), e.g. `A = dc_ms01 · B = both`; and directly under the header a REFERENCE row for the MPCOF cascade (Luiz 14/11): `MPCOF  100.0  1.35  0.68  0.341  0` (same on every seed; docs/ctrl48_fixed_scorer_table.md). Example:
  A = dc_ms01 · B = both
  seed   stable %        err °          steady °       pos m           fails   Δ (both − dc_ms01): err · steady · pos · fails
  s4     99.9 | 100.0    1.44 | 1.40    0.94 | 0.83    0.357 | 0.358   3 | 1   −0.04 · −0.11 · +0.001 · −2
AS OF 14/11/2026 11:50 UTC — IDS58 RUNNING: VAL gate PASS (303e0c5f; vote VAL gain at 64b only +0.04 pp -> realistic AMBIGUOUS/REJECT prior), W3v vote-path certification BIT-IDENTICAL + independent re-run (f280df44). 7549 paused 11:44Z; 7567-7569 released (7567 running since 11:44:27Z, vote/0.02/bal=false/max_bits 64 confirmed in worker log). IDS BLOCK cohorts: `IDS58 n/3` + paused IDS56C/IDS56UC. Cost alert one-shot 15/11 02:47 EST (20 h). Block 9 ticks show ALL seeds s1-s10 per arm (Luiz 14/11), decision on ALL s1-s10 (prereg Amendment 2; dc_ms01 s1-s3 re-picked under P after BLOCK9 DONE, ends "BLOCK9 REPICK DONE").
AS OF 14/11/2026 11:35 UTC — IDS RE-PLAN (Luiz 14/11): CLOSE THE CONFIG ON THE FASTEST DATASET (unswr) FIRST, then port the final config to cicids/ciciot and validate once. ids_sequencer.sh STOPPED; 7549 (IDS56UC cicids nb02 encon r20419, 4.5 h in) PAUSED by POST /pause — resume later on the SAME worker ABI; all IDS56C/IDS56UC flows stay paused (their design may need re-basing on the final unswr config — ask Luiz before releasing). IDS58 (vote+b64, docs/ids58_vote_b64_prereg.md) decisions approved 1,2,3,5: primary = combined vs A1; VAL gate (ids-security, running) must PASS before the 3 flows are created; vote-path ABI-29 certification (QA, running) for the secondary; headline rule fixed (64b not earning its cells -> IDS56U headline, combined = max-accuracy row). Worker idle BY DESIGN until IDS58 flows exist — do not escalate 'worker idle with paused flows'. Then: 100-bit follow-up (prereg needed).
AS OF 13/11/2026 22:50 UTC (amended 23:10: s4-s10 = 14 runs, Luiz) — BLOCK 9 ARMED (Luiz 13/11): HEAD-TO-HEAD dc_ms01 vs both on NEW seeds s4-s10, both with rule P, ABI 50 (prereg docs/ctrl48_block9_prereg.md). logs/controller/ctrl48/ab_block9.sh (detached) waits 'S5P DONE', then 6 runs seed-major: tags C-S2-d_wposx2_a50_rf_c200_dc_ms01_P_full_s{4..10} and C-S2-d_wposx2_a50_rf_c200_dc_biasin_ms01_P_both_full_s{4..10}; END lines in runs.log; 'BLOCK9 DONE'. No same-seed control exists for s4-s10: report each END as the two arms side by side for that seed (stable/err/steady/pos/fails), and after s10 the prereg decision (gate on s4-s10 pooled, <=12/24500; both only if steady better by >0.03° and err not worse by >0.03°; ties -> dc_ms01). This SUPERSEDES the 21:25 'both = base for block 9' wording: block 9 decides the base.
AS OF 13/11/2026 21:25 UTC — BLOCK 8 DONE (docs/ctrl48_block8_result.md, 73274406): `both` (= --yaw-centred-ladder --yaw-integral-leak 0.9995 on dc_biasin_ms01, rule P) PASS, steady −0.10° at equal err/fails: 0.77/1.37/2 per 10500 = new best. Luiz 13/11: `both` is the BASE for block 9 (arms TBD with Luiz; tag prefix C-S2-d_wposx2_a50_rf_c200_dc_biasin_ms01_P_both; argv source = each seed's block-8 _P_both .out; keep rule P).
AS OF 13/11/2026 19:40 UTC — S5p ARMED (Luiz 13/11: run on the 14 block-8 runs that exist; prereg Amendment 3). logs/controller/ctrl48/select_tail_s5p_after_block8.sh (detached PID 91542) waits 'BLOCK8 DONE', then S5p x44 (30 old + 14 block-8) then B x14 (block 8, descriptive) via select_tail_recalc.sh with SKIP_RESULT=1 (the committed P-vs-B readout is never overwritten). Progress: `RECALC k/44` then `RECALC k/14` lines in runs.log; ends 'S5P DONE'. Line 2 during it: 'S5p re-pick k/58 (substitute test: can 5 units + p99 replace P?)'. Readout by the main session per Amendment 2 (S5p vs P; for block 8, P = each run's own headline).
AS OF 13/11/2026 13:40 UTC — IDS56UC QUEUED (Luiz approved prereg docs/ids56u_crossdataset_prereg.md: rescaled thresholds + grouped order). 18 new flows 7549-7566 (cicids/ciciot x {nb02-encon, lattice-encoff, nb02-encoff} x r20419-21) created PAUSED. logs/ids/ids_sequencer.sh (detached PID 53792, log logs/ids/ids_sequencer.log, order logs/ids/ids_sequence_1311.txt) REPLACES ids57_a1_before_carryover.sh + ids56_theta_then_backlog.sh (both stopped): after A1 7546-7548 it releases ONE flow at a time: cicids ON (7531,7549,7533,7552,7535,7555) -> cicids OFF (7550,7551,7553,7554,7556,7557) -> ciciot ON (7537,7558,7539,7561,7541,7564) -> ciciot OFF (7559,7560,7562,7563,7565,7566) -> ms01 (7532..7542 even) -> backlog 59. Paused flows are BY DESIGN. Escalate `!!` on any '!!' line in ids_sequencer.log or if the sequencer dies. IDS BLOCK cohorts add `IDS56C n/12 · IDS56UC n/18`. When a dataset x dedupe cell's 6 flows are terminal, the main session reads it out per prereg §4 (same worker_abi across each seed group). CONTROLLER: ileak s3 SKIPPED (Luiz 13/11; GATE-FAIL 7/7000 after s2) -> block 8 = 14 runs.
AS OF 13/11/2026 09:15 UTC — DEPLOY COMPLETE (worker ABI 29 + controller ABI 50). 7545 ended 08:5x UTC; worker_swap stopped the worker cleanly (nothing interrupted); DB backup db/wnn.db.pre-abi29-20261113 (quick_check ok); merge 03fecd97 pushed; W2 / W2b / W3 ALL BIT-IDENTICAL (docs/ids57_abi29_equivalence.md); worker relaunched AFTER the checks (PID 3161, PPID 1, env RAYON 13 / EVAL_IN_PLACE 1); 7546 (A1 s1) admitted 09:08:54 UTC on ABI 29, max_bits 64. IDS BLOCK ABI line = 29. IDS56U 3/3 DONE -> its TEST readout is due (main session, prereg docs/ids56_unweighted_vote_prereg.md, paired vs 7509/7513/7517). COST STOP: 7546 GA started ~09:09 UTC -> alert Luiz `!!` if its GA is still running at 14/11 05:09 UTC (00:09 EST); one-shot session cron armed for that. select_tail_recalc.sh + ctrl52_bitflip.py asserts now ABI 50 (main tree merged; block 8 keeps running from the worktree = same code).
AS OF 13/11/2026 05:25 UTC — 7544 DONE (4.5 h); 7545 = the LAST flow before A1. worker_swap.py --watch-flow 7545 --no-restart ARMED (detached PID 95516, log logs/ids/worker_swap_abi29.log, marker experiments/staged/swap_abi29.json): when 7545 ends it stops the worker so 7546-7548 cannot start on ABI 28. Worker DOWN after that is BY DESIGN until the main session finishes the deploy (backup, merge, worker wheel ABI 29, relaunch, W2/W2b/W3) — do not escalate 'worker down' while the marker exists and the deploy is in progress; DO escalate if the worker is still down 2 h after the marker. If 7546 got admitted before the stop, it must be restarted FROM THE BEGINNING on ABI 29 (never from an ABI-28 checkpoint).
AS OF 13/11/2026 03:40 UTC — BLOCK 8 FLYING (Luiz 12/11 22:30 EST: start now, controller-only install). ram_controller ABI 50 INSTALLED in the shared venv (swap-free; ram_accelerator md5 unchanged, worker untouched). Driver logs/controller/ctrl48/ab_block8.sh (detached PID 94226, stdout ab_block8.driver.log) runs the branch code from the worktree (PYTHONPATH=.claude/worktrees/agent-a162d4e33a11c36bb/src) until the full deploy merges it; checks ABI 50 + branch facade before EVERY run ('BLOCK8 ABORT' otherwise). 15 runs SEED-MAJOR: tags C-S2-d_wposx2_a50_rf_c200_dc_biasin_ms01_P_{ctl,ileak,ycl,yileak,both}_full_s{1,2,3}, all with P; END lines in runs.log; ends 'BLOCK8 DONE'. Smoke PASS (ABI 50 flags-off reproduced block-7 s2 exactly). Report each arm END PAIRED vs the SAME seed's block-8 _P_ctl (control re-flown on ABI 50), triple + pos + fails, FAILURE GATE per 11/11. Line 2: run k/15 + the arm's hypothesis (ileak: leaky rate integral cuts yaw offset? ycl: yaw-centred ladder? yileak: yaw-only leak? both: ladder+yaw leak?). ⚠ Until the merge, the MAIN-TREE controller facade asserts ABI 49 and will refuse ABI 50: any controller tool run with PYTHONPATH=src/wnn (select_tail_recalc.sh, ctrl52_bitflip.py) must wait for the merge or point at the worktree. Remaining deploy = worker wheel ABI 29 + merge at 7545's boundary (W2/W2b/W3), unchanged.
AS OF 13/11/2026 02:15 UTC — S5p SUBSTITUTE TEST PRE-REGISTERED (Luiz 13/11; docs/ctrl_select_tail_prereg.md Amendment 2): after block 8, re-pick S5p on the 30 old runs + 15 block-8 runs, and B on the 15 block-8 runs (~5.6 h, select_tail_recalc.sh with its ABI assert -> 50). S20 DROPPED. S5p replaces P only if total test fails S5p <= P AND mean err/steady not worse by > 0.05°.
AS OF 13/11/2026 02:00 UTC — Luiz 13/11: NO block-7 P re-pick (block-8 control measures it). S20/S5p secondaries run AFTER block 8 (more data: block-8 checkpoints can be re-picked too); scope (S5p only vs both) + any substitute-rule criteria pending Luiz, to be pre-registered BEFORE they run.
AS OF 13/11/2026 01:25 UTC — SELECT-TAIL DONE, rule P ADOPTED (pre-registered 3/3: test fails 57 vs 76, Δerr +0.001°, Δsteady +0.015°, 19/30 picks differ; docs/ctrl_select_tail_result.md, 7125992c). Luiz 13/11: BLOCK 8 ADDS P = `--val-units 20 --select-tail p99` to ALL 15 runs (control + 4 arms; selection only, the search is unchanged; ~+10 min/run). Deploy gate now = 7544-7545 terminal only (select-tail condition met). S20/S5p secondaries: pending Luiz.
AS OF 12/11/2026 15:45 UTC — IDS-57 A1 QUEUED (Luiz 12/11; prereg docs/ids57_a1_prereg.md, experiment-design GO-WITH-CHANGES): flows 7546-7548 = unswr lattice encoff r20421-23 with max_bits 64 only, paired vs 7509/7513/7517; run right after IDS56U. logs/ids/ids57_a1_before_carryover.sh (detached) keeps the carry-over 7531-7542 paused until 7543-7548 are terminal. IDS BLOCK cohorts add `IDS57 n/3`. DEPLOY GATE gains a 4th condition: W1 on file (experiments/ids57_abi_equivalence/w1_abi28.json + docs/ids57_abi29_equivalence.md, QA agent) BEFORE the worker swap; after the swap the main session runs W2/W3. All three A1 flows must run on ONE worker ABI: if 7545 ends before the deploy gate is ready, the main session pauses 7546-7548 (POST /pause) until the swap, then /resume. COST STOP (prereg): if the FIRST A1 flow's GA is still running 20 h after its start, tell Luiz with `!!` — pausing the still-queued A1 flows needs his order (not pre-authorised); never pause the running one.
AS OF 12/11/2026 14:40 UTC — DEPLOY APPROVED (Luiz 12/11, 'yes to both'): branch unify-write-rules-core (write-rule merge + yaw flags --yaw-centred-ladder / --yaw-integral-leak, both default-off) ships worker ABI 29 + controller ABI 50 together. GATE = all of: 'SELECTTAIL DONE' (the select-tail driver was RESTARTED 14:41 UTC with rules "B P" only = 60 re-picks, PID 72039; progress `RECALC k/60`; it writes + commits docs/ctrl_select_tail_result.md itself; the S20/S5p secondaries run AFTER the deploy on ABI 50 — the driver asserts ABI 49, so the main session relaunches it for "S20 S5p" with that assert updated) AND IDS56U 7543-7545 terminal AND the yaw-flag commit landed + parity green. When the gate holds the MAIN SESSION (not the tick) deploys at the next IDS flow boundary: worker_swap.py --no-restart -> backup DB -> merge -> maturin install worker + controller -> relaunch worker (env RAYON_NUM_THREADS=13 WNN_EVAL_IN_PLACE=1) -> resume/restart any interrupted flow -> verify 29/50 -> ABI-50 smoke. Tick line: say `deploy gate: <which conditions still open>`. After deploy: block 8 on ABI 50 (Luiz 12/11: 5 arms x s1-s3 = 15 runs, SEED-MAJOR) = the base control re-flown + arm1 (+--integral-leak 0.999) + arm2 (+--yaw-centred-ladder) + arm3 (+--yaw-integral-leak 0.9995) + arm4 (+--yaw-centred-ladder --yaw-integral-leak 0.9995; pre-check says arm 3 pays off mainly with arm 2), base = dc_biasin_ms01 (Luiz 12/11; arms paired vs that base re-flown on ABI 50). Block-8 driver must check ram_controller ABI before EVERY run and write 'BLOCK8 ABORT' on a mismatch or import error (hardening, Luiz 12/11).
AS OF 12/11/2026 12:30 UTC — SELECT-TAIL ARMED (Luiz chose option a): prereg amendment 1 (d008dfcd) = 30 runs (refit100 x3 dropped, cannot be re-picked). logs/controller/ctrl48/select_tail_after_block7.sh (detached) waits 'BLOCK7 (DONE|ABORT)' then runs select_tail_recalc.sh on experiments/ctrl_select_tail/runs_blocks45_a49_amended.txt, rules B P S20 S5p rule-major = 120 re-picks (B+P first, ~10 h; secondaries ~10 h more). Report progress from runs.log `RECALC k/120` lines; 'SELECTTAIL DONE' -> docs/ctrl_select_tail_result.md. The older Part-1-HELD text below is superseded.
AS OF 12/11/2026 12:10 UTC — CTRL-48 BLOCK 7 FLYING + SELECT-TAIL PREREG HELD (Luiz approved both 12/11): driver logs/controller/ctrl48/ab_block7.sh (detached PID 76135, stdout ab_block7.driver.log), ONE arm rf_c200_dc_biasin_ms01 (= dc + --obs-att-bias-pred --write-rule vote --vote-share 0.1; tests: does biasin's steady gain + ms01's fewest-fails survive the combination?) x s1-s3, argv = the block-6 dc control's own [argv] + the 2 flags; markers $L/C-S2-d_wposx2_a49_rf_c200_dc_biasin_ms01_full_s{1,2,3}.done, END lines in logs/controller/ctrl48/runs.log, ends 'BLOCK7 DONE'/'BLOCK7 ABORT'. Report each END in the block-6 table format PAIRED vs the SAME seed's block-6 C-S2-d_wposx2_a49_rf_c200_dc_full_sN END row (control NOT re-flown), triple + fails, gate per the 11/11 FAILURE GATE. PART 1 (docs/ctrl_select_tail_prereg.md, P=--val-units 20 --select-tail p99 vs B) is NOT running: the 3 refit100 runs of the 33-run prereg set cannot be recalculated (phased_ga refuses --recalc-headline with --threshold-refit-from-student), so the set needs Luiz's ruling; driver ready = logs/controller/ctrl48/select_tail_recalc.sh <run-list> (list experiments/ctrl_select_tail/runs_blocks45_a49.txt); when it runs, report 'select-tail k/N re-picks' from the latest `RECALC k/N` line in runs.log, end 'SELECTTAIL DONE' -> docs/ctrl_select_tail_result.md.
AS OF 11/11/2026 (cut-over) — VOCABULARY (Luiz 11/11, docs/terminology_train_val_test.md): val = tuning/selection (stage-select val units), test = the published numbers. The controller flags are --test-seeds / --test-seed / --test-episodes and new .out files print `[test-seeds] <STAGE> MULTI-SEED` / `[test-seeds] HEADLINE-<GENOME> MULTI-SEED`; .out files written before the cut-over print `[report-seeds]` — grep `\[(test|report)-seeds\]` to read both. Tables label the two sticks VAL and TEST (was VAL and REPORT). IDS readouts query `test_summaries` (was `validation_summaries`; column `test_point`). Never relabel a val number as a report number.
AS OF 11/11/2026 08:40 EST — FAILURE GATE (Luiz 11/11): every controller readout at n=3 applies, IN ORDER: (1) SAFETY GATE on stable_fail pooled over EVERY fixed-scorer run of the same configuration across blocks (a45 runs re-scored on ABI 47 + native a49 runs; e.g. dres = 6 runs / 21,000 episodes; Luiz 11/11): PASS only if the pooled RATE <= 0.05% (0.05% ceiling; Luiz's goal is MPCOF's 0 — the ceiling may tighten to 0) AND not significantly worse than the same-block control (exact one-sided Poisson/binomial test, p<0.05); (2) arms that pass are RANKED on steady then err; (3) the fails column is always shown. Mark gate failures `GATE-FAIL` in the verdict line. GATE TABLE FORMAT (Luiz 11/11, liked it): one row per configuration, sorted PASS first (by steady) then GATE-FAIL (by rate): `arm | runs | fails/episodes | rate | mean steady | mean err | verdict`, verdict for passers = `PASS, beats/ties/loses on steady (±x.xx°)[, better/worse err]` vs the pooled dres control (±0.03° = tie). Applied to date: block-4 quad 8 / lv32 8 / mlab 44 = GATE-FAIL, ms01 1 / biasin 4 pass; block-5 refit100 19 = GATE-FAIL, others pass; a49 dres control 2 pass. Before n=3, show the running pooled count vs the 5 ceiling.
AS OF 10/11/2026 18:30 EST — IDS56U QUEUED (Luiz 10/11, rec 2, n=3 first; prereg docs/ids56_unweighted_vote_prereg.md, experiment-design GO-WITH-CHANGES): 3 flows 7543-7545 (unswr, vote theta 0.02, balance_classes=false, encoff, r20421-23), controls = lattice 7509/7513/7517 (not re-flown). Hold script (PID see pgrep ids56_theta) now waits 7481-7545 before resuming the 59 held. FUTILITY GATE (main session, NOT the tick): when 7509/7513/7517 each land, run logs/ids/ids56u_gate/probe5.py on its GA genome; withdraw the arm if on >=2/3 VAL dF1<=0 OR VAL dFPR>+0.15pp — Luiz PRE-AUTHORIZED the cancel (10/11 19:00): if the gate fails, cancel 7543-7545 (PATCH status=cancelled) and tell him. IDS BLOCK cohorts add `IDS56U n/3`.
AS OF 10/11/2026 16:00 EST — BLOCK 6 GAINS the block-4 fixes ON dropconst (Luiz 10/11): logs/controller/ctrl48/ab_block6_extra_arms.txt adds rf_c200_dc_ms01, rf_c200_dc_lv32, rf_c200_dc_mlab, rf_c200_dc_biasin (quad stays OUT per the 11:30 entry) -> block 6 = 8 arms x 3 seeds = 24 runs, all paired vs the a49 rf_c200_dc control.
AS OF 10/11/2026 11:30 EST — quad OUT of block 6 unless s3 surprises (Luiz agreed 10/11): n=2 no steady movement (0.90/1.00 vs 0.90/0.99), more fails (6/2 vs 1/0), ~10x memory, ~2.3x run time.
AS OF 10/11/2026 07:55 EST — IDS-56 P1 CARRY-OVER QUEUED n=3 (Luiz 10/11: n=3 FIRST, n=5 only if ambiguous — standing rule): 12 flows 7531-7542 (IDS56C-cicids-* 7531-7536, IDS56C-ciciot-* 7537-7542; lattice vs ms01, both encon, r20419-21, random_3way). Luiz: carry-over runs BEFORE the held backlog — logs/ids/ids56_theta_then_backlog.sh (PID 52759) now waits 7481-7542 terminal, then resumes the 59 held. IDS BLOCK cohorts: `IDS56 n/50 (unswt 20/20, unswr n/20, theta005 n/10) · IDS56C n/12 (cicids n/6, ciciot n/6) · held 59`.
AS OF 10/11/2026 07:10 EST — IDS (Luiz 10/11): 20 duplicate IDS-52 lattice held flows CANCELLED (7390-7399, 7431/32/34/35/37/38/40/41/43/44) -> held backlog is 59. IDS-56 P2 queued: 10 flows 7521-7530 (unswt ms005 = vote theta 0.05 x encoff/encon x 5 seeds, pre-registered: adopt only if F1 paired >=4/5 vs ms01 without FPR loss). logs/ids/ids56_theta_then_backlog.sh (PPID 1) REPLACES ids56_after_round2c.sh: waits 7481-7530 terminal, then POST /resume of the 59 held. IDS BLOCK cohorts: `IDS56 n/50 (unswt 20/20, unswr n/20, theta005 n/10) · held 59`. Carry-over cohort (CICIDS + CIC-IoT, lattice vs ms01 encon) PENDING Luiz (n=3 vs n=5).
AS OF 10/11/2026 07:00 EST — BLOCK 6 ARMED (Luiz 10/11, Plane CTRL-50): logs/controller/ctrl48/ab_block6.sh (PPID 1) waits 'BLOCK5 DONE' (aborts on 'BLOCK5 ABORT'), ABI 49, tags C-S2-d_wposx2_a49_rf_c200_dc*_full_sN, seeds s1..s3 SEED-MAJOR, paired vs the same seed's a49 rf_c200_dc control (dres + --drop-constant-features, re-flown in the block): rf_c200_dc, rf_c200_dc_rateI (+ --obs-rate-i), rf_c200_dc_leak (+ --integral-leak 0.999), rf_c200_dc_rateI_leak (both); block-4 winners appended from ab_block6_extra_arms.txt ('name|flags' lines) before block 6 starts. Ends 'BLOCK6 DONE'. Table: a block-6 section.
AS OF 10/11/2026 00:15 EST — ABI 49 SUPERSEDES ABI 48 (Luiz 09/11 'fix every bug'): blocks 4+5 RELAUNCHED (block 4 PID 72605, block 5 PID 72607). Block 4 merges branch ctrl-refit-fix (dc86efd5 = everything in ABI 48 + the student-refit fix: Rust collector flies this plant, trained student, refit ladder reaches EVERY stage) and asserts controller ABI 49; ALL block-4/5 tags are C-S2-d_wposx2_a49_* (NOT a47/a48). Block 5 gains a 5th arm rf_c200_dres_refit100 (#2, --threshold-refit-from-student --threshold-refit-episodes 100) -> 15 runs. Flags-off is bit-identical to ABI 47/48.
AS OF 09/11/2026 23:30 EST — BLOCK 5 ARMED (Luiz 09/11): logs/controller/ctrl48/ab_block5.sh (PPID 1) waits 'BLOCK4 DONE' (aborts on 'BLOCK4 ABORT'), then 4 arms x s1..s3 SEED-MAJOR on ABI 48, tags C-S2-d_wposx2_a48_*, each paired vs the same seed's a48 rf_c200_dres (block 4): rf_c200_dres_oq02 (#1), rf_c200_dres_cent_oq02 (#1, centred ladder + q 0.02), rf_c200_dres_ct30 (#5, calib tilt 30), rf_c200_dres_tvxy045 (#4, training-only initial sideways velocity 0.45). Ends 'BLOCK5 DONE'. Idea #3 = offline re-rank via --recalc-headline (no GA run); idea #2 (student refit) NOT flown until its bug fix lands. Add a block-5 section to the table.
AS OF 09/11/2026 22:30 EST — BLOCK 4 NOW DEPLOYS ABI 48 (Luiz 09/11): ab_block4.sh (PID 95820) merges branch ctrl-dres-ideas (6dcf8f35 = CTRL-46 + scorer fix + --select-tail / --train-xy-offset / --train-init-vxy, all default-off, flags-off bit-identical to ABI 47) and asserts controller ABI 48; tags are C-S2-d_wposx2_a48_* (NOT a47). Block-4 WNN rows are fixed-scorer natively. The a48 rf_c200_dres control also serves BLOCK 5 (the 5 dres-failure fix ideas, docs/ctrl_dres_failures.md), which will be armed once docs/ctrl_dres_fix_offline_tests.md lands.
AS OF 09/11/2026 20:45 EST — oq02 s1 VOID (Luiz 09/11): --threshold-outer-quantile was dropped by the NEURONS/MEMORY/held-out threshold fits (fixed 8542f4c1), so rf_c200_dres_oq02 s1 flew dres's ladder (identical numbers). Files renamed *_VOID*. oq02 s2/s3 fly FIXED inside block 3; s1 is RE-FLOWN on ABI 45 by ab_block4.sh (PID 57990) right after 'BLOCK3dres DONE', before the ABI 47 deploy. Table: oq02 s1 = `void, re-fly queued` until it lands.
AS OF 09/11/2026 21:00 EST — TABLE NOW ON THE FIXED SCORER (Luiz 09/11; SUPERSEDES the 18:45 'keep old rows + one ABI 47 row' instruction): every block-2rf WNN row comes from docs/ctrl48_fixed_scorer_table.md (all 39 runs re-scored on controller ABI 47, headline genome as flown). Drop the separate 'ABI 47 re-score' row and the scorer footnote. Block-3 runs fly on ABI 45 so their runs.log END rows are PRE-FIX: print them marked `*` (pre-fix) until the main session re-scores them with scripts/ctrl_rescore_abi47.py (tick: do not run it). Block-4 rows (ABI 47) are fixed-scorer natively. Footnote: `all rows estimator-fed (onboard Mahony), 35 CF2.1 units; WNN rows fixed scorer (ABI 47), * = pre-fix; rivals CPU-scored`.
AS OF 09/11/2026 18:45 EST — GPU SCORER BUG + BLOCK 4 (Luiz 09/11): the Metal scorer indexed per-episode translation ICs chunk-local -> every GPU WNN row on ABI <= 46 saw only 25 distinct translation starts (rivals are CPU-scored, UNAFFECTED). Fixed = controller ABI 47 (branch ctrl-scorer-fix 7303ea0a). In the table: keep every runs.log WNN row as is (old scorer) and add ONE row right under rf_c200_dres: `rf_c200_dres (ABI 47 re-score)` s1 100.0 / 1.49 / 0.97 / 0.366 (0) · s2 99.9 / 1.65 / 1.11 / 0.364 (3) · s3 100.0 / 1.47 / 0.99 / 0.373 (0), and print under the table: `WNN rows = old GPU scorer (ABI <= 46) unless marked ABI 47; rivals CPU-scored`. BLOCK 4: logs/controller/ctrl48/ab_block4.sh (PPID 1) waits 'BLOCK3dres DONE', merges ctrl-scorer-fix + installs controller ABI 47 ('BLOCK4 ABORT' = escalate !!), then 6 arms x s1..s3 SEED-MAJOR tagged C-S2-d_wposx2_a47_*: rf_c200_dres (ABI 47 CONTROL) + quad (QUAD_WEIGHTED+antagonist), ms01 (--write-rule vote --vote-share 0.1), lv32 (--target-levels 32), mlab (--dagger-label-attitude estimate), biasin (--obs-att-bias-pred); ends 'BLOCK4 DONE'. Block-4 arms pair ONLY with the a47 dres control, never with a45 rows. Add them to the table as a block-4 section when they land.
AS OF 09/11/2026 14:45 EST — CONTROLLER BLOCK 3 ARMED (Luiz 09/11): logs/controller/ctrl48/ab_block3dres.sh (PPID 1) waits for 'BLOCK2rf DONE', then 3 arms × s1..s3 SEED-MAJOR, each paired vs the same seed's rf_c200_dres: rf_c200_dres_oq02 (+ --threshold-outer-quantile 0.02, GLOBAL ladder change), rf_c200_rateI_dhat (rate-I + raw d-hat, NO residual = mechanism test), rf_c200_dres_dropconst (+ --drop-constant-features). Ends 'BLOCK3dres DONE'. Tick line 1 `lever ctrl48 block 2rf|3dres — seed sN run k/K <tag>`. In the table add the 3 new arms under rf_c200_dres.
AS OF 09/11/2026 13:35 EST — CONTROLLER TABLE FORMAT (Luiz 09/11): on each END print ONE table with EVERY block-2rf arm that has run (all 10 arms + rf base as they land, not just the current seed or winners), columns s1/s2/s3 (`running`/`queued` for unfinished), cells `stable% / err° / steady° / pos m (fails)`, PLUS two teacher rows at the top: `MPCOF cascade (teacher)` (= MPCOF>rate(h10) in the code/JSON; Luiz 09/11: always call it 'MPCOF cascade') 100.0% / 1.35° / 0.68° / 0.341 m (0) and `MPCOF` 100.0% / 1.81° / 1.06° / 0.354 m (0) in every column, and (Luiz 09/11 16:30) four classical-baseline rows at the BOTTOM, same in every column (NO `[est]` suffix on any row — it only means estimator-fed, which EVERY row is; print once under the table: `all rows estimator-fed (onboard Mahony), 35 CF2.1 units, rivals re-scored on ABI 45 09/11`): `PID` 91.1% / 3.33° / 2.76° / 0.352 m (310), `LQI` 79.1% / 3.92° / 2.06° / 0.390 m (731), `LQR` 58.7% / 5.02° / 4.00° / 0.410 m (1447), `MPC` 58.3% / 5.05° / 4.03° / 0.411 m (1459) (35-unit scoring, experiments/ctrl_airframe_tail/rivals_35airframes.json, teachers are seed-independent). Source for WNN rows: grep ' END ' logs/controller/ctrl48/runs.log for C-S2-d_wposx2_a45_rf_*_full_sN and C-S2-d_wposx2_a44_rf_full_sN (base). Never state a mechanism as fact unless investigated.
AS OF 09/11/2026 10:40 EST — IDS-56 CHAIN ARMED (Luiz 09/11; 14:30 EST Luiz chose (a): unswr STAYS inside the hold, backlog resumes only after all 40 IDS56 flows, ~13/11 evening): logs/ids/ids56_after_round2c.sh (PPID 1, log logs/ids/ids56_after_round2c.log) REPLACED hold_for_ids55_round2c.sh. Sequence: round 2c (7476-7480) on ABI 27 -> worker_swap --stop-now to worker ABI 28 (wheel + experiments/staged/ids56_vote_share_abi28.patch in one step; marker experiments/staged/swap_abi28.json) -> queue 40 IDS56 flows (min-share vote θ=0.1 vs lattice × dedupe off/on; 20 unswt ~0.4 h then 20 unswr ~4 h) -> backlog (79, held_for_ids55_round2c.txt) RESUMED in id order only when IDS56 is terminal. The chain fails CLOSED: an [ids56] ABORT line = escalate `!!`, backlog stays paused. ON THE SWAP MARKER: the main session must COMMIT the applied patch (33 files incl. ABI 28 accel.py) — check `git status`. IDS BLOCK cohorts: `IDS55 r2c n/5 · IDS56 n/40 (unswt n/20, unswr n/20) · held 79`. Multiclass arm PARKED until after the paper (n=100).
AS OF 09/11/2026 08:05 EST — IDS: ROUND 2c (Luiz 09/11): unswt family 0.2 on families_v2 (protocol->context), flows 7476-7480, runs FIRST after the running flow; logs/ids/hold_for_ids55_round2c.sh (PPID 1) paused the other 79 queued flows (list logs/ids/held_for_ids55_round2c.txt) and RESUMES them in id order when 2c is terminal — paused flows BY DESIGN. Dashboard fixed + restarted (e4e8376f: PATCH queued clears pause_requested). Cross 0.4 deferred (Luiz: 0.2 first). IDS BLOCK cohorts: `IDS55 r2c n/5 (r run, q q) · held 79`. When 2c completes: per-seed table (absolute) off-500 | family v1 | family v2 | off-262 (F1/FPR/Acc · neurons/cells); harness predicted v2 gap ~-0.45 pp vs off-500.
AS OF 09/11/2026 04:35 EST — IDS: round 2a DONE (equal memory: spread 262n 90.53 F1 beats family 89.92 at 111.9K vs 111.8K cells; docs/ids55_ab_readout.md f53c18eb). Hold RELEASED: all 80 held flows queued again in id order (IDS-52/48c first, then the 10 CIC-IoT round-2b flows 7462/63/65/66/68/69/71/72/74/75). Release bug: PATCH queued left pause_requested=1 -> 7381-7406 self-paused; fixed via /pause+/resume. ESCALATE (`!!`) any flow that goes running->paused within minutes. IDS BLOCK cohorts line: `IDS52 n/N (r run, q q) · IDS48c ... · IDS55 r2b CIC-IoT n/10 (q)`. Pending Luiz: families_v2 follow-ups (cross 0.2 / 0.4 on unswt).
AS OF 08/11/2026 23:30 EST — IDS: IDS-55 unswt A/B DONE (family −0.83 pp F1 5/5, ~48% fewer cells; docs/ids55_ab_readout.md). ROUND 2 queued 7461-7475 (Luiz: "unswt now, CIC-IoT later"): 2a = unswt rf-off EQUAL MEMORY (7461 7464 7467 7470 7473, max_neurons_total 262) runs FIRST; logs/ids/hold_for_ids55_round2a.sh (PPID 1) paused the other 80 queued flows (IDS-52/48c + the 10 CIC-IoT 2b flows; list logs/ids/held_for_ids55_round2a.txt) and re-queues them in id order when 2a is terminal — paused flows are BY DESIGN, do not escalate. IDS BLOCK cohorts line: `IDS55 r2a n/5 (r run, q q) · IDS55 r2b CIC-IoT 0/10 (held) · IDS52/48c held 70`. When 2a completes: readout table per seed (absolute, side by side): round-1 off (213.5K) | round-1 family | 2a off-tot262 — F1/FPR/Acc + neurons/cells; question = family F1 per cell vs off at equal memory. A why-investigation (ids-security agent) writes docs/ids55_why_family_loses.md.
AS OF 08/11/2026 19:30 EST — RESULT FORMAT (Luiz 08/11: "show like this and not with a delta, it messes me up"): on each END print ABSOLUTE values side by side, NEVER delta columns — this OVERRIDES the cron prompt's 'PAIRED deltas'. Table: one row per arm (base rf 0.2 first), one column per seed, each cell `stable% / err° / steady° / pos m (fails)`; unfinished = `running`/`queued`. Prose may name direction ("0.2 best on err/steady"). Stable is NOT 'saturated' as a dismissal: the aim is MPCOF's 100% (PID 91.1%) — always show the fails count. IDS-55 A/B: flows 7452/7454 FAILED (GA seed projection with _rng=None, fixed 9517d9d3) and were RESTARTED from the beginning 00:25Z; IDS55 total 10. After the A/B: apply /tmp/ids55_merge_v2.patch (families_v2: handshake->timing, protocol->context) + commit.

AS OF 08/11/2026 16:45 EST — CTRL-45 RECEPTIVE FIELDS CONFIRMED n=3 (rf vs a44 base: +14.5 pp stable [+6.8,+22.1], −1.66° err, −1.13° steady, −0.07 m pos). RF IS THE NEW BASE; stable is saturated → RANK ON err/steady. Queue (logs/controller/ctrl48/runs.log): block 1b = ab_block1b.sh (rf-cross dose 0 / 0.4 × s1..s3, paired vs C-S2-d_wposx2_a44_rf_full_sN) → block 2rf = ab_block2rf.sh (waits 'BLOCK1b (rf-cross dose) DONE'): rf + ONE change × s1..s3 — dropconst, c200, c200_leak, c200_rateI, c200_dres, dropacc, b32, c200_tmix, c200_centred, c200_dhat (tags C-S2-d_wposx2_a45_rf_<arm>_full_sN), paired vs the same seed's a44 rf. The old spread block 2 (ab_block2.sh) was KILLED (Luiz: re-base on RF). Tick line 1 `lever ctrl48 block 1b|2rf — seed sN run k/K <tag>`; on each END print paired Δ vs that seed's a44 rf (err/steady first).

AS OF 08/11/2026 10:25 EST — ABI 44 DEPLOYED (b48efce8: CTRL-46 bank-segment neurogenesis, CTRL-47, CTRL-45 receptive fields). The CTRL-37/38 replication is DONE (n=3 s2/s3/s4: only leak999 helps, +2.5 pp). NEW LEVER = logs/controller/ctrl48/ab_base_rf.sh (detached): seeds s1..s3 SEED-MAJOR × {C-S2-d_wposx2_a44_base_full_sN, ..._a44_rf_full_sN (--receptive-fields axis --rf-cross 0.2)}, posx2, 35 units; results logs/controller/ctrl48/runs.log; 'BLOCK1 (base, rf) DONE' at the end. The a44 base is the pairing control for ALL new arms (ABI-45 calibration/feature flags off = bit-identical to 44). NEVER pair a44 rows with the ctrl37_38 rows (neurogenesis fix changed the baseline). ABI 45 (CTRL-48: --calib-episodes/--calib-regime/--calib-ladder, --drop-constant-features, --drop-features, --obs-cascade-dhat-residual) is being BUILT, not installed; it gets installed at a run boundary by the main session. Tick line 1 `lever ctrl48 block 1 — seed sN run k/2 <tag>`; on each END print paired Δ vs that seed's a44 base.

AS OF 07/11/2026 20:30 EST — REPLICATION QUEUED (Luiz, option A): logs/controller/ctrl37_38/replicate.sh waits for the s2 triple END, then flies seeds s3 then s4 (SEED-MAJOR) × {base C-S2-d_wposx2_full_sN, leak999, rateI, dhat, leak999_rateI, leak999_rateI_dhat} (posx2, 35 units), ~75 min each, ~15 h; markers 'REPLICATE seed sN DONE' / 'REPLICATE DONE' in logs/controller/ctrl37_38/runs.log. Tick line 1 `lever replicate — seed sN run k/6 <tag>`. When a seed block completes, print the per-arm table for that seed next to s2, and the running n=2/3 mean per arm.

AS OF 07/11/2026 18:45 EST — COMBO queued (Luiz): logs/controller/ctrl37_38/combo.sh waits for 'CTRL-37/38 posx2 DONE' then flies C-S2-d_wposx2_leak999_rateI_full_s2 (--integral-leak 0.999 --obs-rate-i, posx2, 35 units). Per-unit read (experiments/ctrl_airframe_tail/perunit_*.json, scripts/diag/ctrl_perunit_extract.py): leak999 rescues ROLL-heavy units (123/118/121 +14..+21 pp), rateI rescues YAW-heavy units (130 +47, 134 +22) — complementary; extreme-yaw units 115/132 barely move with either. When the combo ENDS: print the per-unit table for every unit <90% in any arm (control / leak999 / rateI / posx2 / posx2 arms / combo) with roll/pitch/yaw imbalance. Tick line 1 after the posx2 chain: `lever CTRL-42 combo (leak999+rateI)`, then `lever CTRL-43 triple (leak999+rateI+dhat)` (logs/controller/ctrl37_38/triple.sh, waits for the combo END; tag C-S2-d_wposx2_leak999_rateI_dhat_full_s2).

AS OF 07/11/2026 18:15 EST — CTRL-30 DECIDED (Luiz): posx2 weights (.2557/.2045/.3580/.1818) for CTRL-37/38. REPORT pos, NOT alt (Luiz 07/11: pos = mean 3-D position error, alt is one of its components) — tables are stable · err · steady · pos; alt only for runs without pos. Lever = logs/controller/ctrl37_38/chain.sh (detached): records the control-weights rateI END (pid 99722) into logs/controller/ctrl38/runs.log, then flies C-S2-d_wposx2_leak999 / _rateI / _dhat_full_s2 (posx2 weights, 35 units) -> logs/controller/ctrl37_38/runs.log. PAIR each posx2 arm vs C-S2-d_wposx2_full_s2 over 35 units: 83.1±26.3% / 3.67° / 2.20° / pos 0.431 (590/3500). Bonus control-weights set vs the 82.2% control: leak999 86.2±21.2% / 3.59° / 2.03° / pos 0.437 (483/3500); rateI pending. Tick line 1 `lever CTRL-37/38 posx2 — run k/3 <tag>`. The ctrl38/ab.sh waiter was stopped on purpose. Supersedes the 14:00 and 13:00 entries.

AS OF 07/11/2026 14:00 EST — CONTROLLER WHEEL ABI 41 INSTALLED (CTRL-38, e4e1005f): flags-off bit-identical (control re-scored over 35 units = 623/3500 MEMORY#2 under 40 and 41). Queue (all detached, each waits for the previous): CTRL-30 round A (ctrl30/chain.sh) -> CTRL-37 leak999 (ctrl30/leak999.sh) -> CTRL-38 A/B (logs/controller/ctrl38/ab.sh: C-S2-d_rateI --obs-rate-i, then C-S2-d_dhat --obs-cascade-dhat; results logs/controller/ctrl38/runs.log). CTRL-37/38 arms report over 35 CF2.1 units natively — compare to the control's 35-unit row 82.2±25.4% / 3.71° / 2.29° / alt 0.188 / pos 0.432 (623/3500). Tick line 1 for them: `lever CTRL-37 leak999` / `lever CTRL-38 A/B — run k/2 <tag>`; line 2 names the hypothesis (does a longer integral / the rate-PID integrator / the teacher's d-hat close the motor-wear tail). CTRL-39 (recorder train≠deploy bug, motor-level obs-pwm/obs-dhat lineages) awaits Luiz. Supersedes nothing; the 13:00 entry still governs round A.

AS OF 07/11/2026 13:00 EST — AIRFRAME TAIL (CTRL-36, paper-critical): each test seed = ONE Crazyflie 2.1 unit with its own ±20% per-motor wear draw (same model, cf21_brushless); the 5 test seeds are lenient units. Over 35 units (99990101-135) the C-S2-d control = 82.2±25.4% / 3.71° / 2.29° / alt 0.188 / pos 0.432 (623/3500 fails); PID[est] 91.1%, MPCOF 100%. CTRL-30 round A (logs/controller/ctrl30/chain.sh) is now READ over 35 airframes: logs/controller/ctrl30/rescore35.sh (detached) re-scores each arm via --recalc-headline as its .done lands -> 'RESCORE35 END <arm>' lines in logs/controller/ctrl30/runs.log. Then CTRL-37 = logs/controller/ctrl30/leak999.sh (detached; waits 'CTRL-30 ROUND A DONE'): C-S2-d + --integral-leak 0.999, reported over 35 airframes. A rescore runs a second phased_ga briefly — 2 controllers during a rescore is EXPECTED, not an escalation. On each round-A END print its 5-seed headline AND (once present) its RESCORE35 row next to the control's 82.2%/3.71°. CTRL-38 (cascade disturbance input) = design pending Luiz. Supersedes the 12:30 entry.

AS OF 07/11/2026 12:30 EST — CTRL-27 CLOSED: Luiz chose the CASCADE. CTRL-31 (tau re-score, logs/controller/ct40/ctrl31_tau.sh) runs first; then CTRL-30 ROUND A = logs/controller/ctrl30/chain.sh (detached, waits for 'CTRL-31 DONE'): 6 weight arms on the C-S2-d cascade recipe, s31337002, n=1, results logs/controller/ctrl30/runs.log (errx2, stabx2, steadyx2, posx2, pos0, equal; ~1.2 h each). Control = C-S2-d_full_s2 97.4%/2.86°/1.64°/alt 0.186/pos 0.409 (weights .28125/.225/.39375/.10), not re-flown. Tick line 1 `lever CTRL-31 tau re-score — k/5 <T>` then `lever CTRL-30 round A — run k/6 <tag>`; on each END print the headline next to the control. n=1 = direction only. Supersedes the 12:00 entry.

AS OF 07/11/2026 12:00 EST — CTRL-27 PAIRED n=1 on the STAGE-2 plant (lag 0.20, ABI 40, s31337002, test seeds 99990101-05). Cascade C-S2-d_full_s2 DONE: HEADLINE 97.4±3.8% / 2.86±0.24° / steady 1.64±0.11° / alt 0.186 m / pos 0.409 m (1 h 13 min). LEVER = logs/controller/ct40/full_M-S2-d.sh (pid 98195, PPID 1) -> phased_ga motor twin M-S2-d_full_s2 (log logs/controller/ct40/full/M-S2-d_full_s2.out), now in MEMORY stage-select/report scoring; END line -> logs/controller/ct40/runs.log. Then CTRL-31 (logs/controller/ct40/ctrl31_tau.sh, pid 71384) auto-starts on 'END M-S2-d_full_s2': re-scores the cascade at motor lag 0.20 (control, must reproduce 97.4%/2.86°), 0.15, 0.26, 0.30, 0.10 -> logs/controller/ct40/full/C-S2-d_tau<T>_s2.out; 'CTRL-31 DONE' in runs.log. Tick line 1 `lever ct40 CTRL-27 motor twin M-S2-d_full_s2 (<stage>)`, then `lever CTRL-31 tau re-score — k/5 <T>`. Tags use `<C|M>-<S1|S2>-<features>_<grid|full>_s<N>`. When the motor-twin HEADLINE lands: print it next to the cascade headline (stable/err/steady/alt/pos/jerk + duration); the architecture decision is Luiz's. Round 1 (CTRL-5) stays PAUSED; multi_axis_chain.sh still frozen at ABI 39.

AS OF 06/11/2026 18:40 EST — ROUND 1 PAUSED AGAIN (Luiz option b) for the ABI-40 grids. Controller wheel ABI 40 sha 154fb2423f9e299f (CTRL-34: cascade mpcof teacher syncs to the flown rate loop + --rg-gate). multi_axis_chain.sh is still frozen at ABI 39 — re-freeze before any relaunch. Anchor archived *.abi39_paused_for_abi40 (killed in population build, no gens). LEVER = logs/controller/ct40/chain.sh (detached), pop-50 GRID-ONLY, s31337002, results logs/controller/ct40/runs.log: C1dg/S1dg (cascade + delta law + gate off) -> M2g/SM2g (motor-level gate off) -> C1/C1g/C1d/S1 ablations. References: motor+law+asym M2 96.0%/2.57°, SM2 81.6%/4.02°; probe C1dg 96.4%, S1dg 79.0%. Tick line 1 `lever ct40 grids — run k/8 <tag>`.

AS OF 06/11/2026 17:15 EST — CTRL-5 ROUND 1 RELAUNCHED on the MOTOR-LEVEL path, ABI 39 (sha cd0e0407f4ac9e4e; provenance train_asym=per_episode:0.2, obs_pwm=delivered, arch=motor:teacher=mpcof) + lag law leak 0.7/dmax 0.6 on every condition. Main-session call under Luiz's never-idle rule (he had not answered). Lever = scripts/multi_axis_chain.sh --round 1 (MA_ANCHOR=arm, MA_AXIS_C_MAX_CELLS=1e9); log /private/tmp/multi_axis_chain.log; runs logs/controller/multi_axis/<tag>.out. Grid evidence: stage-2 motor+law+asym 81.6%/4.02° (passes gate). The ABI-37 symmetric-training anchor was archived as *.abi37_symtrain_paused. Cascade (CTRL-27) PARKED: WNN cascade 53-56% (_op31) / 26-35% (stage-2) at lag 0.20 regardless of 100/250 Hz or BINARY/QUAD (logs/controller/ct39/runs.log). Tick line 1 `lever multi_axis_chain (CTRL-5 round 1, ABI 39, pop 50) — run k/9 <tag> · banked n`. Supersedes the 15:40 entry.

AS OF 06/11/2026 15:40 EST — CASCADE VALIDATION (CTRL-27) on ABI 39 (sha cd0e0407f4ac9e4e; CTRL-32 per-episode training asymmetry + CTRL-33 MPCOF-over-closed-rate-loop teacher, both DONE). Lever = logs/controller/ct39/chain.sh (detached), pop-50 GRID-ONLY runs on s31337002, results in logs/controller/ct39/runs.log. Order: C1 cascade _op31 lag 0.20 -> S1 cascade stage-2 lag 0.20 -> C0 cascade _op31 lag 0 -> M2 motor+law lag 0.20 asym -> M0 motor lag 0 asym -> C1p / S1p PID-teacher ablations. References: motor-level _op31 lag 0 96.6%/1.60°, lag 0.20 0%/33.69°, +law 70.0%/4.55°; stage-2 motor+law 64.6%/5.42°. Rival bars (MPCOF>rate, L4C): _op31 lag 0.20 100%/0.562°; stage-2 lag 0.20 100%/0.895°. Tick line 1 `lever ct39 cascade validation — run k/7 <tag>`. Round 1 stays PAUSED.

AS OF 06/11/2026 10:40 EST — ROUND 1 PAUSED (Luiz 06/11: "understand why is more important than running experiments blindly"). Anchor stopped at NEURONS gen 8 (exit 143, emergency dump in logs/controller/multi_axis/ckpt/ma_anchor_s31337002 — resume with --resume-from-emergency <emergency_stage*.yaml.gz> --resume-mode same); chain killed. Gräfe τ CHECKED (paper-scout): sim τ_eff 49.5 ms vs Gräfe 50 ms = correct. LEVER NOW = logs/controller/op31_lag/run.sh (detached): the _op31 champion recipe on the ABI-31 plant (inclinometer, no drag, level ref, xy 0), ABI 37, grid only: R1 lag 0.20 -> R0 lag 0 (control) -> R2 lag 0.20 + lag law; results in logs/controller/op31_lag/runs.log. Tick line 1 `lever op31 lag isolation — run k/3 <tag>`; reference _op31 s2 ABI 31 grid 96.6%/1.96°/1.20°/0.118 m. Weight re-sweep under the new plant is PENDING the diagnosis (Luiz 06/11).

AS OF 06/11/2026 08:20 EST — IDS: IDS-47 n=3 DONE (7248, 07:06 EST); readout posted to Luiz (margin_val_cal, GA best_fitness), decision trim / n=5 / accept PENDING — the 89 paused IDS47 flows stay paused until he answers. IDS-48 RE-ARMED by the main session under Luiz's never-idle rule (worker was idle 1 h): 20 flows 7348-7367 queued 13:15Z (IDS48-calibfull/-calibsub200k-unswt-QUAD, paired n=10). Un-paused IDS47 flows (lower ids) will still run first (FIFO min(id)). IDS BLOCK cohorts line: `IDS47 31/120 (0 run, 0 q, 89 paused — decision pending) · IDS48 n/20 (...)`; ETA line per IDS48 from its own completed flows (print `ETA IDS48: — (no completed flow yet)` until one finishes). Pre-registered IDS-48 read lives in scripts/queue_ids_calib_paired.py (adopt iff dF1 and dFPR 95% CIs within ±0.10 pp).

AS OF 06/11/2026 05:15 EST — CTRL-5 ROUND 1 RELAUNCHED on ABI 37 (sha 24c868fd052e341d, obs_pwm=delivered) with the LAG LAW --delta-leak 0.7 --delta-max 0.6 on EVERY condition (25ce7f3a). Lever = scripts/multi_axis_chain.sh --round 1 (detached, MA_ANCHOR=arm, MA_AXIS_C_MAX_CELLS=1000000000 = axis C uncapped; sn8 still needs SN8_APPROVED). Log /private/tmp/multi_axis_chain.log; runs logs/controller/multi_axis/<tag>.out. Order: anchor -> L4A -> L4B -> lagoff -> T030 -> pid -> lqr -> cf2x -> sn4. Lag hunt (flight-dynamics agent, logs/controller/abi36_fix/): ABI 36 delivered-actuator obs-pwm; ABI 37 fixed 2 GPU-scorer bugs (MAX_FEATURES 21 < 26 overflow, collective_cmd hover-relative vs absolute) — EVERY earlier GPU-scored --translation marker (incl. CTRL-8) carries those bugs; new lag-0 grid ref 93.2%/2.94°/2.14°/0.233 m. Lag-0.20 anchor GRID 64.6%/5.42° (gate needs 70%) — flying anyway (never-idle rule); the anchor's full-pipeline headline is the real read. Tick line 1 `lever multi_axis_chain (CTRL-5 round 1, ABI 37, pop 50) — run k/9 <tag> · banked n`. Supersedes the 23:45 entry.

AS OF 05/11/2026 23:45 EST — ROUND 1 STOPPED (Luiz 06/11: stop, score mpcof, investigate first). Anchor grid winner at lag 0.20 was 0.0%/82.28°/111.16°/alt 1.714 m. Measured: MPCOF teacher at T=0.20 = 100% stable 1.79°/1.06° (experiments/ctrl22/rivals_abi35_ma_anchor_lag020.json, 6c4e1fdb) — teacher is fine; ABI 35 at --motor-lag-s 0 reproduces ABI 33 arm_kd078's grid bit-exactly (89.4%/3.13°/2.52°/0.159 m) — no regression. => the WNN student collapses under lag. A flight-dynamics agent is diagnosing (observability of the actuator state / label vs lag / lag-path bug). It may run ONE short controller diagnostic at a time (grid-only ~16 min or pop-6 smokes) — report those as `lever lag-collapse diagnosis (flight-dynamics agent)`. RELAUNCH after the fix with axis C UNCAPPED (Luiz 06/11): `MA_ANCHOR=arm MA_AXIS_C_MAX_CELLS=1000000000 ... detach_launch.py ... multi_axis_chain.sh --round 1` (re-freeze the sha first if the wheel changed). The chain will redo ma_anchor_s31337002 (no marker was banked).

AS OF 05/11/2026 22:05 EST — CTRL-5 ROUND 1 FLYING on ABI 35 (wheel sha 7e08dd27843f19a1, post-2a27ce01 canonical export order; chain re-frozen 584984a4). Lever = scripts/multi_axis_chain.sh --round 1 (pid 94866, PPID 1, MA_ANCHOR=arm; log /private/tmp/multi_axis_chain.log; runs logs/controller/multi_axis/<tag>.out; markers experiments/multi_axis_markers/<tag>.json). Order: ma_anchor -> axA_L4A -> axA_L4B -> axF_lagoff -> axF_T030 -> axB_pid -> axB_lqr -> axD_cf2xfw_kd025; axC_sn4/sn8 REFUSED until Luiz sets MA_AXIS_C_MAX_CELLS (decision 4; sn4 smoke peak RSS 1.5 GiB, ~391k cells/genome). Plant: airframe-bound lag (cf21 T=0.20 s Gräfe 2026; cf2x 0.26 s), rotor drag 0.78, trainer device cpu. Tick line 1 `lever multi_axis_chain (CTRL-5 round 1, pop 50) — run k/8 <tag> · banked n`; line 2 `<tag> s31337002  (CTRL-5 axis <X>: <hypothesis> vs the lagged anchor, same seed)`. On each banked marker print ONLY the TEST headline row (stable/err/steady/alt/pos/dx/dy) next to the anchor's s2 headline + that condition's rival bar; n=1 = direction only. No leaderboard commits. Supersedes the 17:40 smokes entry.

AS OF 05/11/2026 17:40 EST — CTRL-8 CLOSED at n=3 (Luiz): ADOPT position inputs; arm recipe = multi-axis anchor (experiments/ctrl8_ab_verdict.json; deviation from the n=3 stop rule disclosed). A/B supervisor + arm_s5 killed. CTRL-5 round-1 SMOKES flying: scripts/ma_smokes_round1.sh (log logs/controller/ma_smoke/smokes.log; 8 pop-6 plumbing runs: anchor, L4A, L4B, T015, pid, lqr, cf2x kd0.25, sn4 — NO T030 (option A), NO sn8). Tick line 1 `lever ma_smokes_round1 (CTRL-5 smokes, pop 6) — k/8 <tag>`; line 2 `<tag> smoke: plumbing only (rc/abi/headline/peak RSS), numbers not read`; print each END line from smokes.log. A flight-dynamics review of a lag-aware teacher (T=0.30) is running. Supersedes the 16:20 entry.

AS OF 05/11/2026 16:20 EST — n=3 INTERIM: CONTINUE (rule_v2 stop needs all three attitude CIs clear; steady CI [-1.63,-0.03] misses -0.10). Supervisor relaunched (scripts/ctrl8_ab_pop50.sh, PPID 1): arm_s5 -> twin_s5 -> arm_s6 -> twin_s6, ETA ~07/11 08:00 EST. Line 1 `lever ctrl8_ab_pop50 (CTRL-8 stage-2 A/B) — run 5/8 arm_s5 · pairs 3/5 (s2-s4)`. n=3 paired means (arm-twin): stable +6.33 pp [+3.99,+8.68] · err -0.53° [-0.84,-0.22] · steady -0.83° [-1.63,-0.03] · alt +0.016 m · pos3d -0.020 m [-0.064,+0.025] · dx -0.026 · dy -0.018. Supersedes the 14:15 supervisor-stopped entry.

AS OF 05/11/2026 16:00 EST — IDS: n=3 FIRST (Luiz 05/11). The 89 IDS-47 flows beyond n=3 (ids > 7248; list logs/ids/ids47_n4plus_paused.txt) are PAUSED via the dashboard API; the IDS-48 waiter (pid 91225) is STOPPED. After 7248 the worker goes IDLE BY DESIGN — do NOT escalate 'worker idle with paused flows'. IDS BLOCK cohorts line: `IDS47 n/120 (r run, q q, 89 paused)`; ETA line: `ETA IDS47 n=3 (flow 7248): ~06/11 04:00 EST -> readout + decision (trim / n=5 / accept), then IDS-48`. When 7248 completes: post the n=3 readout per dataset x arm (margin_val_cal F1/FPR/Acc mean±SD + h/flow) and ASK Luiz; un-pause/cancel only on his word; re-arm IDS-48 with `nohup bash logs/ids/queue_ids48_after_ids47_n3.sh >> logs/ids/queue_ids48_after_ids47_n3.log 2>&1 &` (Plane IDS-48 created, blocked by IDS-47). Controller: CTRL-5 spec draft 4 being re-based by a controller agent (docs/multi_axis_programme_spec.md).

AS OF 05/11/2026 14:15 EST — A/B SUPERVISOR STOPPED BY HAND (pid 5601 killed; twin_s4 child pid 24311 re-parented to 1 and still flying). No ab.log END line will be written for twin_s4: read logs/controller/ctrl8_ab_pop50/twin_s4.out for `[stage-select] HEADLINE held-out`. When it appears: n=3 interim check per rule_v2. Arm wins clearly -> verdict, s5/s6 CANCELLED, commit, tell Luiz, propose CTRL-5. Otherwise -> relaunch `nohup scripts/ctrl8_ab_pop50.sh` detached (skips banked winners, starts arm_s5). Line 1 while twin_s4 flies is unchanged (run 4/8); if the controller is idle with no supervisor, say `lever IDLE — n=3 interim check pending`.

AS OF 05/11/2026 08:15 EST — A/B RULE v2 (Luiz 05/11, experiments/ctrl8_ab_rule.json rule_v2): holistic — attitude block (stable/err/steady, paired 95% t-CI vs margins 0.5 pp/0.10°/0.10°) decides; pos3d only tie-breaks. When twin_s4 ENDS (n=3): print the pair table + paired mean/CI per metric; if all three attitude CIs clear their margins in the arm's favour -> STOP the A/B (kill scripts/ctrl8_ab_pop50.sh + its phased_ga child only if it is arm_s5, else let nothing new start: touch experiments/HOLD_CONTROLLER is NOT used — kill the supervisor before it launches arm_s5), commit the verdict, tell Luiz, then propose CTRL-5. Otherwise continue to n=5.

AS OF 04/11/2026 05:55 EST — CTRL-8 STAGE-2 A/B FLYING (Luiz 04/11: "yes, s3-s6 ... just do it"). scripts/ctrl8_ab_pop50.sh (PPID 1; log logs/controller/ctrl8_ab_pop50/ab.log; runs <tag>.out) flies arm_s3, twin_s3, arm_s4, twin_s4, arm_s5, twin_s5, arm_s6, twin_s6 (~9 h each, ~3 days); s2 = arm_kd078/twin_kd078. Rule PRE-REGISTERED experiments/ctrl8_ab_rule.json (n=5, adopt iff mean paired pos3d < 0 AND err <= +0.10 deg AND stable >= -0.5 pp; n=3 interim = direction only, no early stop). Tick line 1 `lever ctrl8_ab_pop50 (CTRL-8 stage-2 A/B) — run k/8 <tag> · pairs n/5`; line 2 `<tag> sN  (CTRL-8: do position inputs beat the position-blind twin, same seed, k_d 0.78)`. When each TWIN ends: one PAIR table (TEST headline arm vs twin per finished seed, stable/err/steady/alt/pos/dx/dy + Δ) + running-mean Δ line. At 5/5: verdict under the rule, tell Luiz. Supersedes the 04:15 idle lines.

AS OF 04/11/2026 04:15 EST — twin_kd078 DONE (rc 0, 04:00 EST); CONTROLLER IDLE. Same seed s31337002, k_d 0.78, TEST headline: arm_kd078 97.0±0.9/2.55±0.19/2.02±0.20/alt 0.163/pos 0.411 vs twin_kd078 (NEURONS#1) 91.4±2.2/3.04±0.14/2.64±0.17/alt 0.179/pos 0.451 — arm better on every column, n=1. Next = stage-2 A/B arm vs twin s2-s6 at pop 50, k_d 0.78 — awaiting Luiz's OK; nothing queued. Tick controller lines while idle: line 1 `lever IDLE — CTRL-8 twin done; stage-2 A/B awaiting Luiz`; line 2 `next: arm vs twin s2-s6 (pop 50, k_d 0.78) after Luiz OKs`; stage/elite/offspring `—`.

AS OF 03/11/2026 18:00 EST — DRAG SWEEP COMPLETE; DEFAULT_ROTOR_DRAG 0.3 -> 0.78 (Folk 2026, Luiz 31/10 'use 0.78 if supported'). Headlines (test seeds): kd0.78 97.0/2.55/2.02/0.163/0.411 · kd0.5 93.2/2.66/2.05/0.170/0.406 · kd0.25 83.6/3.64/3.58/0.209/0.453 (GRID#0) · kd0 86.2/3.72/4.17/0.180/0.420. twin_kd078 flying since 17:53 EST (run 5/5): line 1 `lever ctrl8_twin_kd078_pop50 (CTRL-8 position-blind twin, pop 50) — run 5/5 twin_kd078`; line 2 `twin_kd078  (CTRL-8: does arm_kd078 hold position/attitude better than the same recipe without position inputs, k_d 0.78)`. Readouts show ONLY the headline (report) row + comparators (Luiz 03/11: no VAL/candidate tables).

AS OF 02/11/2026 16:25 EST — TWIN QUEUED + RIVALS ON ABI 33 (Luiz 02/11: "yes"). scripts/ctrl8_twin_kd078_pop50.sh (pid 23883, PPID 1) waits for the sweep AND ctrl8_drag_off_pop50.sh, then flies twin_kd078 = arm_kd078's recipe at k_d 0.78 MINUS --obs-pos-err-xy --obs-vel-xy (w_pos 0.10 kept), s31337002, pop 50, ABI 33. Controller queue: arm_kd078 DONE (97.0/2.55/2.02/0.163/pos 0.411) -> arm_kd050 -> arm_kd025 -> arm_kd000 -> twin_kd078; line 1 then `run k/5`. Rivals re-scored on ABI 33 with the arm's argv: experiments/ctrl22/rivals_abi33_tilt_kd{0.78,0.5,0.25,0.0}.json (37dca57c) — quote THESE (not the abi32 kd0.8 files) next to each arm. When twin_kd078 ends: PAIR table arm_kd078 vs twin_kd078 (TEST headline stable/err/steady/alt/pos/dx/dy) + rivals at 0.78, n=1 direction caveat.

AS OF 02/11/2026 06:50 EST — SWAP CHAIN + IDS-48 ARMED. (1) ABI 23 (dup-aware scoring) swap pid 24354 fires after flow 7239. (2) logs/ids/swap_abi24_after_abi23.sh (pid 91208, log .log) waits for swap_abi23.json, COMMITS src/wnn/accel.py (ABI 23), then arms the ABI-24 swap (ids_calib_sample param, 6012c6f8; default off = bit-identical; marker experiments/staged/swap_abi24.json) for the next idle point. After swap_abi24.json appears: verify next flow not cancelled, worker ABI 24, commit src/wnn/accel.py 'worker ABI 24 deployed'. (3) IDS-48 waiter logs/ids/queue_ids48_after_ids47_n3.sh (pid 91225) queues 20 flows (IDS48-calibfull/-calibsub200k-unswt-QUAD-r<seed>, paired n=10, scripts/queue_ids_calib_paired.py) once flow 7248 is terminal AND ABI 24 is live; pre-registered read in the script header (adopt iff dF1 and dFPR 95% CIs within ±0.10 pp). cohorts line adds `IDS48 n/20` once queued. Controller: ABI 33 deployed 02/11 06:25 EST (exact MPC, 9dd6d762); drag sweep RESTARTED on it 06:25 EST (run 1 arm_kd078; old ABI-32 attempt kept as *.abi32_oldmpc_aborted). flow_runner controller-path EpisodeConfig fix 411bb38d.

AS OF 02/11/2026 06:40 EST — WORKER ABI 23 (duplicate-aware scoring, b107331a, bit-identical to ABI 22, ~2.2x per genome-fold at rate 1.0) SWAP ARMED: worker_swap pid 24354 (log /tmp/worker_swap_abi23.log, marker experiments/staged/swap_abi23.json) waits for flow 7239, installs the ABI-23 wheel + applies experiments/staged/abi23_dupscore_accel_python.patch, RAYON 13. On the first tick after the marker: check the next flow is running/queued (not cancelled), worker ABI = 23, then commit src/wnn/accel.py 'worker ABI 23 deployed (dup-aware scoring)'. ABI 22 deployed 01/11 20:36 EST (c46aaa4b). Controller: staged ABI-33 controller wheel (exact MPC, 195563e9) predates the ram_core change in b107331a — REBUILD the controller wheel before installing it (awaiting Luiz on the sweep restart).

AS OF 01/11/2026 19:45 EST — IDS-47 n=3 ETA RE-ESTIMATED: ~06/11 01:00 EST ±10 h (7237 cicids QUAD = 500n x 34b genomes, ~29.5 h; ciciot QUAD ~20 h; ~100 h after 7237). IDS BLOCK ETA line: `ETA IDS47 n=3 (flow 7248): ~06/11 01:00 EST ±10 h -> readout + rethink`. Rate probe (ids-security agent, /tmp/ids_rate_probe): QUAD rate 0.25 is NOT 4x faster on 7237's genomes (0.83-0.98x of rate 1.0 per fold); scoring dominates (83%), multiplicity collapses only TRAINING. Proposed bit-exact duplicate-aware scoring (~2x at rate 1.0, ram_core -> both wheels) awaits Luiz.

AS OF 01/11/2026 11:05 EST — IDS-34 FIX (15baa638, worker ABI 22) SWAP ARMED (Luiz 01/11: "swap as soon as possible"). worker_swap pid 71622 (log /tmp/worker_swap_abi22.log, marker experiments/staged/swap_abi22.json) waits for flow 7237 to finish, installs the ABI-22 wheel + applies experiments/staged/abi22_ids34_accel_python.patch, restarts the worker (RAYON 13). On the first tick after the marker appears: (1) check the swapped-out flow and the next flow are running/queued, NOT cancelled (the 26/09 requeue race); (2) confirm `python -c 'import ram_accelerator as a; print(a.ABI_VERSION)'` = 22; (3) `git add src/wnn/accel.py` + commit 'worker ABI 22 deployed (IDS-34)' + push. Caveat for the IDS-47 readout: flows up to 7237 ran on ABI 21 (lossy low-bit search scoring), flows from 7238 on ABI 22 — seed r20421 is split across the two; reported held-out numbers are unaffected (no validated genome at b<=12). Controller: pop-50 drag sweep run 1 restarted 07:09 EST with --eval-mem-budget auto (now the phased_ga default, c5fa11e8); no-drag control (arm_kd000) waiter pid 26229 queued after the sweep.

AS OF 31/10/2026 15:00 EDT — QUEUE SWAPPED TO POP 50 (Luiz 31/10: smoke runs check PLUMBING only; any decision — drag on/off, k_d 0.25-0.78 — is made at the full pop 50). experiments/HOLD_CONTROLLER is touched ON PURPOSE: ctrl8_resmoke_abi32.sh stops after twin_drag (arm_nodrag/twin_nodrag dropped). The pop-6 drag sweep waiter was killed. scripts/ctrl8_drag_sweep_pop50.sh (pid 52936, PPID 1; log logs/controller/ctrl8_drag_sweep_pop50/sweep.log) waits for the re-smoke to exit, REMOVES HOLD, then flies s31337002 pop 50 arm at k_d 0.78 -> 0.5 -> 0.25 (stage-2 bundle, w_pos 0.10, --att-err-ref tilt, NEURONS 15 gens / patience 3 — Luiz yes 31/10; MEMORY unchanged). ~20-25 h per run on ABI 32 (estimate). Do NOT remove HOLD by hand. Tick line 1 after the twin: `lever ctrl8_drag_sweep_pop50 (CTRL-8 rotor-drag sweep, pop 50) — run k/3 <tag>`; line 2 `CTRL-8 drag sweep (pop 50): WNN held-out attitude/position vs k_d (0.78 Folk 2026 / 0.5 / 0.25 Förster 2015)`. Supersedes the 14:20 pop-6 sweep entry.

AS OF 31/10/2026 14:20 EDT — ROTOR-DRAG WNN SWEEP ARMED (Luiz 31/10: "sweep 0.25, 0.5, 0.78 and use 0.78 if supported"). scripts/ctrl8_drag_sweep_abi32.sh (pid 19344, PPID 1; log logs/controller/ctrl8_drag_sweep_abi32/sweep.log) waits for the re-smoke, then flies arm_kd078 -> twin_kd078 -> arm_kd050 -> arm_kd025 (same re-smoke recipe; ~4.7 h each). Sources: Folk 2026 CF2.1-Brushless free flight -> k_d ~0.78 at 39.3 g; Förster 2015 rotor-only ~0.25 (docs/papers). Default stays 0.3 until the sweep reads out; switch the phased_ga default to 0.78 only if supported, and tell Luiz. Tick: once the re-smoke ends, line 1 `lever ctrl8_drag_sweep_abi32 (CTRL-8 rotor-drag sweep) — run k/4 <tag>`, line 2 `CTRL-8 drag sweep: how the WNN's held-out attitude/position change with k_d (0.78 from Folk 2026 vs 0.5/0.25)`.

AS OF 31/10/2026 08:05 EDT — ABI 32 LANDED (f99611bf; controller wheel ABI 32): real-life plant defaults under --translation (specific-force IMU, rotor drag 0.3 1/s [PLACEHOLDER coefficient, no cf21 source], WNN roll/pitch from the rivals' Mahony estimator), --att-err-ref tilt|level, pos/dx/dy on gen lines; --imu-inclinometer --no-rotor-drag reproduces ABI 31. NEVER pair ABI-31 and ABI-32 markers. CTRL-22 rivals re-scored on ABI 32 (experiments/ctrl22/stage2_rivals_op31_xy05_abi32_{tilt,level}.json). CTRL-8 RE-SMOKE FLYING: scripts/ctrl8_resmoke_abi32.sh (log logs/controller/ctrl8_resmoke_abi32/sweep.log, run logs <tag>.out): arm_drag -> twin_drag -> arm_nodrag -> twin_nodrag; s31337002, pop 6, all stages, xy 0.5, 2 s, w_pos 0.10, --att-err-ref tilt. Tick controller lines: line 1 `lever ctrl8_resmoke_abi32 (CTRL-8 re-smoke, ABI 32) — run k/4 <tag>`; line 2 `CTRL-8: on the real-life plant, does the WNN hold position better than its position-blind twin, drag on vs off`; stage line from the .out (gen lines now carry pos/dx/dy); on each END print the HEADLINE held-out stable/err/steady/alt/pos/dx/dy and the PID rival pos. Table when each arm/twin pair is done. No leaderboard commits for smoke runs.

AS OF 31/10/2026 06:10 EDT — CTRL-8 SMOKE SWEEP STOPPED after run 2 (Luiz 31/10: fix, then restart). Results kept: arm_wpos010 97.0%/1.65°/0.99°/alt 0.187/pos3d 0.425 m vs twin_wpos010 99.2%/1.30°/0.57°/alt 0.168/pos3d 0.459 m (n=1). Fix list before the re-smoke (Luiz 31/10): (1) G12 accelerometer = real specific force under translation (CPU+Metal, parity) — lineage break, re-baseline the classics (CTRL-22); (2) G5 stage-2 attitude error measured against the cascade's reference tilt, not level; (3) --skip-stages memory must SKIP MEMORY; (4) gen line + reports print position, plus per-axis dx/dy/dz (fitness keeps 3-D, Luiz); (5) desirability half-anchor for pos. Controller IDLE until the re-smoke. Tick controller lines: line 1 `lever IDLE — CTRL-8 fixes in progress (G12, G5, skip-memory, pos logging)`; line 2 `next: CTRL-8 re-smoke after the fixes land`.

AS OF 30/10/2026 23:00 EDT — CTRL-8 SMOKE + w_pos SWEEP FLYING (Luiz 30/10: "let's add [the position term] and do a sweep"; "let's do this smoke"). Lever = scripts/ctrl8_smoke_sweep.sh (log logs/controller/ctrl8_smoke/sweep.log; run logs logs/controller/ctrl8_smoke/<tag>.out). One seed s31337002, _op31 argv, pop 6, grid->neurons, MEMORY skipped, --xy-offset 0.5, 2 s episodes, 3-D position metric (D2 horizontal metric NOT approved yet). Order: arm_wpos010 -> twin_wpos010 (no position features) -> arm_wpos000 -> arm_wpos005 -> arm_wpos020 (weights x(1-w_pos)). Tick controller lines: line 1 `lever ctrl8_smoke_sweep (CTRL-8 smoke) — run k/5 <tag>`; line 2 `CTRL-8 smoke: does the WNN hold position from a 0.5 m start better than its position-blind twin (and which w_pos)`; stage line from the .out; on each END line print the NEURONS MULTI-SEED held-out stable/err/steady/alt/pos. Smoke criteria: (b) fitter spans non-degenerate for the 4 xy features; (d) arm pos < 0.385 m start mean AND < twin. Results table when the twin is done; full sweep readout at the end. No leaderboard commits for smoke runs. Design doc: docs/ctrl8_stage2_design.md (D1-D6 await Luiz).

AS OF 30/10/2026 20:45 EDT — CTRL-20 CLOSED: NOT ADOPTED (Luiz 30/10). n=5 non-inferiority: mean dhd +0.0086 FAIL, stable -0.36 pp pass, err +0.068 pass; genome differed 3/5 (s3,s4,s6), worse on all 3 (d06a493e; Plane CTRL-20 Done). Recipe stays `_op31`. CONTROLLER IS IDLE (chain exited 23:58Z); NEXT = CTRL-8 stage 2 on the decided fitness (S16noJM zscore, alt 0.0, no MAD floor) — Luiz 30/10 "start the ctrl8 now". Prep in progress (no box-heavy work until the design is approved): CTRL-17 gaps re-checked (G1-G4, G10a, G11, G13 fixed; open G5 tilt-referenced attitude error, G6 label content, G7 horizon (CTRL-22 measured 2 s/6 s), G10b pos metric is 3-D, G10d pos_* forwarding, G12 accel = ideal inclinometer). Tick controller lines while idle: line 1 `lever IDLE — CTRL-20 closed (not adopted); CTRL-8 prep` · line 2 `next: CTRL-8 stage-2 smoke after Luiz approves the pre-registered design` · stage/grid lines `—` · box + IDS lines as usual. No PAIR tables until a CTRL-8 marker exists.

AS OF 30/10/2026 20:30 EDT — IDS-47 PLAN = n=3, THEN RETHINK (Luiz 30/10: "we are doing n=3 for now and rethink if we need anything more later"). No n=5 / n=10 is assumed; the queue still holds all 120 flows (nothing cancelled) but readouts and ETAs target n=3 only. IDS BLOCK ETA line is now exactly: `ETA IDS47 n=3 (flow 7248): ~04/11 03:00 EST (range 03/11 pm - 04/11 pm) -> readout + rethink` (drop the n=5 line). At n=3: per dataset x crossover readout (incl. QUAD r20420/r20421) and ASK Luiz what, if anything, runs after.

AS OF 29/10/2026 09:40 EDT — IDS-47 TRIM DECISION DEFERRED TO n=3 (Luiz 29/10: "let's wait n=3 ... then we decide"). Nothing cancelled, nothing reordered; the queue runs as-is. n=3 = seed r20421 complete on all 3 datasets = flow 7248 (unswr blend_cluster r20421) done; ETA ~04/11 03:00 EST, range 03/11 afternoon - 04/11 afternoon (re-estimated 30/10 18:10 EDT; US clocks fall back 01/11; cicids binary has run 3-12 h, ciciot ~13-16.5 h). Luiz's leaning (NOT final): cicids -> blend_neuron only; unswr -> blend_neuron + blend_cluster up to n=5; ciciot -> torn between inherit and blend_cluster. When 7248 completes: post the n=3 readout per dataset x crossover (best_f1, GA final, margin_val_cal F1/FPR/Acc mean±SD + hours, plus the QUAD r20421 row and the old tandem QUAD refs flagged pre-ABI-20) and ASK Luiz which queued crossover flows to cancel — do not cancel without his OK. IDS BLOCK: add `IDS47 trim decision at n=3 (7248), ETA ~04/11 EST` to the ETA line.

AS OF 29/10/2026 06:20 EDT — CTRL-20 RULE AMENDED TO NON-INFERIORITY (Luiz 29/10: judge it "never worse, sometimes better" — yes). Amended after 1/5 banked (s2 = exact zero, same published genome as _op31; commit 14b032d3), before s3-s6; logged on Plane CTRL-20. RULE NOW: adopt iff mean paired hd NOT WORSE (Δhd <= 0) AND mean err not worse than +0.10° AND mean stable not worse than -0.5 pp (TEST headline, paired vs _op31, n=5). Every PAIR table adds a `same genome?` column and the running-mean line adds `published genome differs on k/n seeds`. At 5/5: verdict under THIS rule + era caveat, tell Luiz, do NOT flip the recipe default without his OK. Everything else in the 28/10 17:25 entry stands (s3 started 04:56 EDT 29/10; ~11.5 h/seed). ALSO 29/10: controller random immigrants are CLOSED — already flown 07/2026 (E2 arm IMM, --immigrants 0.15: 81.6±4.7 vs anchor 84.3±4.4, a −2.7 pp tax; docs/controller_horizon_findings.md); Luiz: tried on the controller and did not improve → not re-flown.

AS OF 28/10/2026 17:25 EDT — CTRL-20 A/B FLYING (Luiz 28/10: "A/B for CTRL-20 after the probe"). CTRL-21 DONE (both probes banked; floors = median of six robust estimates: stable 1.93 pp, steady 0.330°, err² column 1.88 reward). CTRL-22 rival bar DONE (411abc44; G6 label-content folded into CTRL-8 prep). Lever = scripts/ctrl20_mad_floor_chain.sh (log /private/tmp/ctrl20_mad_floor.log) -> seed_arm_chain `_mf31` x5 (s2-s6; _op31 recipe + --zrank-mad-floor; header must show madfloor=on), chain log /private/tmp/seed_arm_mf31.log, paired vs `_op31`. s2 started 17:22 EDT 28/10; ~10.3 h/seed -> ETA all 5 ~31/10 evening EDT. Ticks track `_mf31` n/5: line 1 `lever seed_arm_chain (CTRL-20 A/B)` + markers `_mf31 n/5`; line 2 = `run n/5  _mf31 sN  (CTRL-20: does the measured MAD floor pick better published genomes than _op31 without selling attitude)`. On each `_mf31` marker: the single PAIR table (TEST headline: mf31 vs op31 per banked seed, stable/err/steady/alt/hd/rank) + running mean delta line, commit "Leaderboard: <tag> banked (CTRL-20 n/5)", push. PRE-REGISTERED RULE (Plane CTRL-20): adopt iff mean paired hd better (lower) AND err not worse than +0.10° AND stable not worse than -0.5 pp. At 5/5: print the verdict + chain era caveat, tell Luiz, do NOT change the recipe default without his OK. Next after: CTRL-8 (stage 2) on the decided fitness — its prep (flight-dynamics observability check, smoke-plan items 1-3, G6 Rust trace export, pre-registered design) may proceed during the A/B but nothing heavy flies beside it.

AS OF 28/10/2026 16:55 EDT — CTRL-19 CLOSED, CTRL-21 PROBE RUNNING (Luiz 28/10: "Keep 0.0, close CTRL-19, and launch CTRL-21"). Alt weight STAYS 0.0 (rung 2 _alt10x31 5/5 rule did not fire; 0.0 vs 0.05 a tie inside noise; Luiz's reservation: rank fitness is blind to altitude, attitude terms are the indirect proxy). CTRL-21 probe: scripts/crn_noise_probe.py on the _op31 s31337002 MEMORY population (57 genomes, --frames 3, 5 pools x 200 ep, frame A MATCH), launched 16:53 EDT (20:53Z) detached (pid 58097 under /usr/bin/time 58095), out /private/tmp/ctrl21_probe_op31.out, JSON experiments/crn_noise_probe/PROBE_SL_C_b24n256_cf21_brushless_L4C_g10_s31337002_op31.json. NOTE it ALREADY RAN 30/09 on _op30 (PROBE_..._op30.json, never read out) — the _op31 run is the current-recipe replication. Controller lines while it runs: line 1 `lever crn_noise_probe (CTRL-21)`, line 2 `run CTRL-21 probe on _op31 s2 MEMORY pop (measures within-frame comparison noise per fitness metric = CTRL-20 MAD floors)`, then frame progress from the .out tail. No markers bank (no leaderboard commit). When the JSON lands: print SD_g(D) per metric for A-B/A-C/B-C next to the _op30 values (scratchpad probe_sum.py prints them), git add -f the JSON, commit "CTRL-21: _op31 probe banked", push, comment on Plane CTRL-21, then PROPOSE the CTRL-20 floors to Luiz — do not deploy mad-floor without his OK. Agreed order after: CTRL-20 decision -> CTRL-22/CTRL-8 stage 2 -> CTRL-5 multi-axis.

AS OF 26/10/2026 10:30 EDT — CTRL-19 RUNG 2 ARMED + IDS-47 n=5 (Luiz 26/10). Controller: after _alt31 s6 banks, scripts/ctrl19_alt10_chain.sh (pid 36620, PPID 1, log /private/tmp/ctrl19_alt10.log) launches `_alt10x31` x5 (s2-s6, alt weight 0.10, S16noJM x0.90; chain log /private/tmp/seed_arm_alt10x31.log) paired vs `_op31`, same pre-registered rule. Luiz: "0.05 is a toss up... instead of giving more seeds to 0.05, try out 0.10". When the 5th _alt31 marker banks: commit "(CTRL-19 5/5)" as usual, tell Luiz rung 2 started (do NOT propose CTRL-21 yet — it now follows rung 2). Ticks then track `_alt10x31` n/5: line 2 = `run n/5  _alt10x31 sN  (CTRL-19 rung 2: does alt weight 0.10 buy altitude without selling attitude vs _op31)`; on its markers the same single PAIR table (alt10x31 vs op31 per seed, plus the alt31 row for that seed) and commit "Leaderboard: <tag> banked (CTRL-19b n/5)". From now on every controller run prints an `[argv]` line + stores meta.argv (f4e30b5b). IDS-47: Luiz keeps the full design to the n=5 interim (no trimming, no reorder). Measured first-seed durations: cicids BINARY ~5.6-6.6 h, ciciot BINARY 16.47 h (7221, 130 gens, 92.43/7.80/96.18 vs QUAD ref ~93.0/6.9/96.5 in ~5.4 h). ETA line: `ETA IDS47 n=5: ~10-12 days (cicids ~6h, ciciot ~16.5h per BINARY flow; unswr unmeasured)`.

AS OF 25/10/2026 20:10 EDT — NEW-MARKER FORMAT SIMPLIFIED (Luiz 25/10: "I now see enough to trust the report headline, so let's just show the report headline winner in the end and when comparing against others as well"). SUPERSEDES the two-table NEW-MARKER FORMAT (05/09 + 09/10 'BOTH STICKS'): on a new marker print the `>>> NEW MARKER n/T` line, then ONE fenced PAIR table with TEST-headline columns only — run | headline genome | stable % · err ° · steady ° · alt m · hd · rank — one row per comparable run (this marker, its same-seed control, the earlier seeds of the arm + their controls), then the running-mean delta line. NO STAGE-SELECT table, NO VAL columns, NO per-stage rows (the six fixed controller lines are unchanged). At most two sentences of reading + the commit hash. Also 25/10: Luiz KEEPS QUAD neuron_sample_rate 1.0 for IDS-47 and the next round (SR1 tie, cheaper with the multiplicity layer) — no re-clone.

AS OF 25/10/2026 18:00 EDT — IDS-47 QUAD RE-CLONE (Luiz 25/10: "yes, this is the right thing to do... recloning to run k-fold=5 on them"). The 5 REUSED pre-ABI-20 tandem QUAD flows (6431 cicids r20419, 6432 ciciot r20419, 6434 unswr r20419, 6436 cicids r20420, 6437 ciciot r20420 — single-fold offspring scoring; 6431/6432 also rate 0.25) are REPLACED for the IDS-47 readout by 7343-7347 (IDS47-<cohort>-QUAD-1m-r20419/r20420), cloned from each cohort's r20421 QUAD clone with only seed changed + ids_offspring_folds="all" (logs/ids/reclone_ids47_quad5.py). Appended at the queue TAIL (FIFO, nothing reordered), so the r20419/r20420 QUAD pairs land last. IDS-47 is now 120 flows: cohorts line `IDS47 n/120`. Every IDS-47 readout pairs QUAD by the IDS47-*-QUAD-1m-r<seed> NAME, never the old tandem ids. 7219 duration in the DB (3.08h) is the post-ENOSPC resume only.

AS OF 25/10/2026 09:05 EDT — DISK-FULL INCIDENT + CTRL-19 RELAUNCH. Internal disk hit 100% at 08:14 EDT (ENOSPC): CTRL-19 s4 died in MEMORY gen 3 (no marker; dead run kept as ckpt/<tag>.enospc + <tag>.out.enospc), IDS 7219 died rc=120 and was re-queued by the stale-reaper (resumes after 7220). Fix: logs/ UNTRACKED (f46e1951) and every entry moved to /Volumes/20260401-WDBlack-SN850X-2TB/wnn/logs with per-entry symlinks (334 GB free on internal). Bugs fixed 2d2c4d99 (ladder now exits 1 + logs INCOMPLETE on a failed point; checkpoint .tmp orphans unlinked on error). CTRL-19 chain RELAUNCHED by hand 13:04Z, pid 77487 (PPID 1), same env as scripts/ctrl19_alt_weight_chain.sh, log /private/tmp/seed_arm_alt31.log: skipped s2/s3 (banked), s4 re-flying FROM SCRATCH, then s5, s6. Every tick also prints disk free: `df -h /System/Volumes/Data` on the box: line (warn under 50 GB).

AS OF 25/10/2026 00:35 EDT (supersedes the 16:05 entry) — IDS-45 COMPLETE 20/20; CAP RULE FIRED 04:03Z: DECISION max250 (rule 3: tot250 dF1 -0.30±0.13 fails rule 1; tot500 dF1 -0.04±0.16 CI does not exclude 0, fails rule 2). Readout + json: logs/ids/ids47_after_ids45.log, logs/ids/ids45_decision.json. Watcher 8801 un-paused all 115 IDS-47 flows (failed=0) and exited. AWAITS Luiz's morning validation of max250. cohorts line now: `IDS47 n/115 · tandem 396 PAUSED · IDS-6 11 PAUSED`. IDS-47 tasks from the 09:30 entry still apply: report the first BINARY flow duration per dataset (cicids 7218 first), and post the paired interim readout when seed r20423 completes on all 3 datasets (n=5).

AS OF 24/10/2026 16:05 EDT (supersedes the 09:05 entry's ASK) — IDS-47 CAP SELF-DECIDED (Luiz 24/10: "choose for me and in the morning I will validate"). Watcher 49554 KILLED, replaced by pid 8801 logs/ids/ids47_after_ids45.sh (.log): when IDS-45 is terminal it runs the PRE-REGISTERED rule logs/ids/ids45_decide.py (paired n=10 vs max250 blend_neuron, best_f1/GA final/margin_val_cal): 1) tot250 if dF1 >= -0.10 pp AND dFPR <= +0.20 pp; 2) tot500 if dF1 CI excludes 0 (>0) AND dFPR <= +0.20; 3) else max250; fewer than 10 pairs = FAIL-SAFE max250. max250 -> un-pauses all 115 IDS-47 flows; tot250/tot500 -> cancels the paused 115 and re-clones them at the cap (logs/ids/queue_ids47_xds.py --cap X --cancel-paused, same seed-major interleave). On the first tick after it fires: print the readout (`python logs/ids/ids45_decide.py`), the decision + reason, and verify IDS-47 = 115 queued (no paused/pending left); tell Luiz it awaits his morning validation. cohorts line: `IDS45 n/20 · IDS47 115 PAUSED (cap rule fires after IDS-45, watcher 8801)`. FIRST IDS-45 flow (7208 tot500): grid shows `EXCLUDED neurons` for n*2 > 500; GA genome totals <= cap but may be UNEVEN (e.g. 300/200) — the grid only tests even splits.

AS OF 24/10/2026 09:05 EDT (supersedes the IDS-47 run order below) — IDS-47 PAUSED (115); IDS-45 now 20 flows (tot500 7208-7217 + tot250 7333-7342) and runs right after IDS-46. Watcher pid 49554 (logs/ids/unpause_ids47_quad_after_ids45.sh/.log) un-pauses the 25 IDS-47 QUAD flows when IDS-45 is terminal; the 90 BINARY wait for Luiz. When IDS-45 completes: post the paired budget readout (max250/cluster vs tot250 vs tot500, blend_neuron, n=10: F1/FPR/Acc, neurons, cells, hours) and ASK Luiz which cap IDS-47's BINARY arms use (if it changes, cancel+re-clone the 90 at the new cap). cohorts line: `IDS45 n/20 · IDS47 paused (QUAD after IDS-45)`.

AS OF 24/10/2026 09:30 EDT — IDS-47 QUEUED (flows 7218-7332, 115): cross-dataset A/B BINARY lattice 2m max250 x {inherit,blend_neuron,blend_cluster} vs QUAD 1m on cicids / ciciot-subsample / unswr, seeds r20419-28 seed-major. Runs after IDS-45. The config of the 08:00 entry is UNSW-temporal only until IDS-47 reads out. IDS BLOCK `cohorts:` line: `IDS46 n/60 · IDS45 n/10 · IDS47 n/115 · …`. When IDS-47 seed r20423 completes for all 3 datasets (n=5) post a paired interim readout so Luiz can choose stop-at-5/7/10. On the first IDS-47 BINARY flow per dataset report its duration (untimed off unswt). 396 tandem + 11 IDS-6 stay PAUSED (Luiz: cancel only after IDS-47).

AS OF 24/10/2026 08:00 EDT — IDS: config FIXED BINARY-lattice-2m max250 + blend_neuron (Luiz). IDS-43 cancelled. IDS-45 queued 7208-7217 (10 flows, tot500 free split) — runs after IDS-46, before the tandem. IDS BLOCK `cohorts:` line now reads `IDS46 n/60 live · IDS45 n/10 · …`. On the FIRST IDS-45 flow start: smoke-check its log for the grid's max_neurons_total exclusion line and that GA genomes total <= 500 (first production use). When IDS-46 completes: post the final readout (same tables as ids_results.md IDS-46 CONFIG DECISION, n=10). When IDS-45 completes: paired readout vs max250 blend_neuron, then show Luiz the IDS-47 dry run.

AS OF 24/10/2026 05:35 EDT — LEVELS ENDED, CTRL-19 FLYING (Luiz 23/10 option A). LEVELS stopped at 9 markers (n512 s2-s5; s6 dropped): n256 STAYS (n512 flat vs n256, n384 worse). queue_2009c, its seed_arm_chain and the ctrl19 waiter were killed after s5 banked; CTRL-19 seed_arm_chain launched BY HAND 09:35Z (pid 48009, log /private/tmp/seed_arm_alt31.log, tag [arm_alt31]). No more `_Lop31` markers will bank — ticks now track `_alt31` n/5 (line 2 + commit format from the 21/10 entry). The _tw15-at-winner step is moot: n256 won and `_tw15` at n256 is banked. After CTRL-19 the controller queue is EMPTY — next work is AGREED (Luiz 24/10): CTRL-21 probe → CTRL-20 decision → CTRL-22/CTRL-8 stage 2 → CTRL-5 multi-axis. Nothing is queued; CTRL-21 starts when CTRL-19's 5th marker banks (box at 2 heavy runners until then) — tell Luiz then, do not auto-launch.

AS OF 21/10/2026 09:25 EDT — CTRL-19 ARMED BEHIND LEVELS (Luiz 21/10: "start with 0.05 only after LEVELS"). scripts/ctrl19_alt_weight_chain.sh (PPID 1, log /private/tmp/ctrl19_alt_weight.log, tag [ctrl19]) polls queue_2009c every 5 min; on "QUEUE COMPLETE" it runs seed_arm_chain `_alt31` x5 (s2-s6, n256, `_op31` recipe + S16noJM x0.95 + --fit-weight-alt 0.05), paired vs `_op31`; fails closed if LEVELS aborts. Markers glob `*_alt31.json` n/5. Line 2 for it: "`_alt31` sN  (CTRL-19: does alt weight 0.05 buy altitude without selling attitude vs _op31)". Read (pre-registered, Plane CTRL-19): alt better AND err not worse > +0.10° AND stable not worse > -0.5 pp. The `_tw15`-at-LEVELS-winner proposal still needs Luiz's OK and goes AFTER CTRL-19 (if n256 wins LEVELS, `_tw15` at n256 is already banked). On each `_alt31` marker: NEW-MARKER block + PAIR table vs `_op31` (4 columns + new hd) and commit "Leaderboard: <tag> banked (CTRL-19 n/5)". The IDS BLOCK rules of the 20/10 entry still apply.

AS OF 20/10/2026 06:30 EDT — LEVELS FLYING (CTRL-18, `_Lop31`, curriculum 8->30 stays). Lever = scripts/queue_2009c_obs_pwm_recipe.sh (pid 47639, PPID 1) -> seed_arm_chain. n384 s2-s6 then n512 s2-s6 = 10 markers, glob `*_Lop31.json`; banked 3/10 (s2, s3, s4). Line 2: "`_Lop31` nNNN sN  (LEVELS: does nNNN beat the n256 anchor at 8->30)". AFTER LEVELS: queue ONE `_tw15` arm at the LEVELS-winning size, same seeds (Luiz's tilt plan #2); seeds s6-s9 at n256 only if still unresolved (#3).
IDS (worker ABI 21 since 19/10, PID 48705): IDS-40 cohort (60 flows, IDS40-*) running FIFO, then IDS-44 ga_crossover_bits A/B flows 7082-7090 (IDS44-*, 3 rules x 3 seeds). When the last IDS40 flow completes: the IDS-40 readout goes to docs/ids_results.md (Rule 7) + Plane IDS-40 comment — say so on the IDS block, do not write it inside a tick.

IDS BLOCK (Luiz 20/10: "status of the controller AND ids runs"). After the six controller lines (and after any NEW-MARKER tables), print a blank line then EXACTLY these lines:
  [ids] worker <up PID|DOWN> · ABI <n> · completed <c> · running <r> · queued <q>
  running: <id> <name> · <phase> gen G · elapsed <h>h  (one line per running flow; phase/gen from the latest iterations row of its running experiment)
  cohorts: <PFX> <done>/<total> (<run> run, <queued> q) · ...   (every prefix with queued or running flows; total = all non-cancelled flows of that prefix)
  last done: <id> <name> at DD/MM HH:MM EDT · <dur>h   (most recent completed flow)
  ETA <PFX>: DD/MM HH:MM EDT   (latest_done + remaining x avg duration of that prefix's completed flows; per active prefix)
Sources: sqlite3 on the read-only db URI; ABI via `wnn/bin/python -c "import ram_accelerator as a;print(a.ABI_VERSION)"` is too slow per tick — read experiments/staged/swap_abi21.json or print the last known ABI (21). Escalate (one extra line starting `!!`) if the worker is DOWN while flows are queued, or any flow failed since the last tick.
⚠️ SINCE 05/12/2026 16:55 EST (CTRL-124 deploy) the flows table ALSO holds imported CONTROLLER flows (ids 7704+, read-only mirror). EVERY IDS count/query MUST add `config_json not like '%architecture_type: controller%'` (WNN-13: config_json is YAML text since deploy-1212, `architecture_type: controller` under `params:`; the old JSON-text clause was dropped at deploy-1212, verify_yaml_migration PASS = 0 JSON rows; json_extract no longer reads the column — use `python -m wnn.dashboard_api.yaml_sql` with `yaml_extract` for any param) — otherwise completed is inflated and a controller flow's 'failed' (e.g. 7718 CTRL-123, the voided first launch) trips a false `!!`. The controller block keeps reading runs.log, not the DB.

AS OF 07/10/2026 14:30 EDT — CTRL-24 (b20) CLOSED: NOT ADOPTED, b24 stays (experiments/ctrl_b20_verdict.json; n=4 mean headline delta stable −1.45 pp [CI −2.55,−0.35] · err +0.17° · steady +0.23° · alt +0.16 m [CI +0.01,+0.30], fails every margin; keys clause moot). queue_b20 exited ('b20 DONE 4/4'). TILT-WIDTH LADDER FLYING since 13:47 EDT (_tw7 s2 first). Line 2 for a `_tw` run per the 05/10 block. LEVELS flies at b24.

AS OF 05/10/2026 10:05 EDT — TILT-WIDTH LADDER ARMED (Luiz 05/10). scripts/queue_tilt_width_sweep.sh (pid 87148, PPID 1, log /private/tmp/queue_tilt_width.log, tag [qtw]) waits for "b20 DONE 4/4" in /private/tmp/queue_b20.log, then flies `_tw7` (3->7), `_tw10` (5->10), `_tw15` (8->15) SEED-MAJOR interleaved (s2 all three, then s3, s4, s5; 12 runs ~6 days), each paired vs `_op31` (8->30) same seed; `_tc31` (5->5) is the other baseline. Rule PRE-REGISTERED experiments/ctrl_tilt_width_rule.json. Order now: `_tc31` s5 -> queue_2009c PARK -> b20 x4 -> tilt-width x12 -> tilt decision -> LEVELS. DO NOT write experiments/tilt_decision until the [qtw] log says "TILT-WIDTH DONE 12/12" (supersedes the b20-only gate below). tilt_decision accepts only coherent|wide: if a `_tw` arm wins, LEVELS needs a relaunch with its flags (Luiz's call). Line 2 for a `_tw` run: "`_twN` sN  (tilt-width ladder: curriculum E->F vs _op31 8->30)"; markers `_tw(7|10|15)\.json` n/12. On each `_tw` marker print the per-seed LADDER table (5->5, 3->7, 5->10, 8->15, 8->30 rows, same seed). If the supervisor dies after a reboot, relaunch it detached (idempotent, marker-gated).

AS OF 03/10/2026 14:30 EDT — CTRL-17 CLOSED (s6 banked 13:43 EDT; _op31 n=5 anchor 99.16/1.42°/0.79°/0.185 m). Queue on STEP 6b `_tc31` s2-s5 (CTRL-23, tilt 5->5) paired vs `_op31`; line 2 names `_tc31` sN and "tilt-coherence vs _op31". CTRL-18 stays open.

AS OF 01/10/2026 11:30 EDT — CTRL-24 (b20 + obs-pwm, Luiz 01/10) SLOTTED BEFORE LEVELS: scripts/queue_b20_before_levels.sh waits for queue_2009c's tilt PARK, then flies SL_C_b20n256_..._s2-5_op31 (ARM_BITS=20, ARM_NO_CONTROL=1), paired by hand vs b24 _op31 per experiments/ctrl_b20_rule.json (non-inferiority every column + keys <= 0.6x). At the tilt PARK: do the stress re-score, but DO NOT write experiments/tilt_decision until /private/tmp/queue_b20.log says "b20 DONE 4/4" — LEVELS starts the moment that file exists. If b20 is adopted, LEVELS needs the b20 recipe (Luiz). Supervisor must be (re)launched detached after any reboot, alongside queue_2009c.

AS OF 30/09/2026 17:55 EDT — CTRL-16 VERDICT KEEP (gate 3/4 passed, size fails: headline keys 1,886,009 vs 799,654; _pipeN30 s2 GRID#2 re-count reproduced log line 981 exactly, 580,994 keys). ABI-31 LANDED (merge 981ecbb8, smokes PASS, ABI31_LANDED touched). queue_2009c now in STEP 6a: `_op31` s2-s5 (anchor recipe --obs-pwm + PIPE_FLAGS on the ABI-31 trainer, paired vs `_op30` = the TRAINER read, NEVER pair across ABI 30/31 otherwise), then s6 (5th seed of the 64-level rung, CTRL-18), then STEP 6b `_tc31` x4 (CTRL-23), then PARK for the tilt decision. Line 2 names `_op31` sN and "trainer read vs _op30". The 13:45 block's gap task is DONE. Leaderboard h743 now = headline genome (`~` = not yet counted); 178 headlines counted 30/09.

AS OF 30/09/2026 13:45 EDT — CTRL-16 SIZE CLAUSE AMENDED (Luiz 30/09): it now counts the stage-select HEADLINE genome's TRUE keys (<tag>@headline, count_true_keys.py --headline), not the saved MEMORY best_genome. ctrl16_verdict.py prints PENDING + replace_anchor null while any headline is uncounted; the queue treats null as not-replace and proceeds to 5b/PARK (nothing irreversible before the PARK). ONE count is pending by design: _pipeN30 s2 headline GRID#2 is arch-only. DO IN THE CONTROLLER GAP (after STEP 5b's probe finishes, while PARKED, before landing ABI-31):
  PYTHONPATH=src/wnn nice -n 10 /Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python scripts/count_true_keys.py --headline experiments/sweepladder_markers/SL_C_b24n256_cf21_brushless_L4C_g10_s31337002_pipeN30.json --retrain-args experiments/ctrl16_args/ARGS_SL_C_b24n256_cf21_brushless_L4C_g10_s31337002_pipeN30.txt
  VERIFY its RESULT row on 99990101 == 98.0% / 1.75° / 1.00° / 0.301 m (log line 981); if not, the argv reconstruction is wrong — do NOT cache-trust it. Then re-run scripts/ctrl16_verdict.py and report the final CTRL-16 verdict (if REPLACE: do not touch ABI31_LANDED, escalate to Luiz).
Headline keys so far: _full30 s2 1,701,212 · s3 772,185 · s4 4,401,674 | _pipeN30 s3 772,185 · s4 1,169,649 · s5 675,789.

AS OF 26/09/2026 16:45 EDT — LEVER HANDED OVER (Luiz: adopt --obs-pwm). queue_2009b supervisor 67249 TERMed alone;
the _full30 chain (seed_arm_chain 14691, now PPID 1) keeps flying s3-s5. NEW LEVER = scripts/queue_2009c_obs_pwm_recipe.sh
(pid 10056, PPID 1, same log /private/tmp/queue_2009.log, tag [q2009c]): waits for the chain -> CTRL-16 verdict (STOPs if
_full30 replaces the anchor) -> STEP 5b CTRL-21 probe (~47 min, controller gap) -> STEP 5c PARK until experiments/ABI31_LANDED (OPTION B, Luiz 26/09: the CTRL-17 stage-2 trainer fixes, ABI 31, altitude side incl., land HERE by hand + smoke ONE) -> _op31 x5 anchor re-fly -> `_tc31` x4 tilt-coherence arm (5°/5°, vs _op31) -> STEP 6c PARK for the tilt decision (experiments/tilt_decision = coherent|wide; apply experiments/ctrl_tilt_rule.json incl. the 15°/30° stress re-score via scripts/rescore_winners.py --tilt) -> LEVELS on the chosen curriculum (_Ltc31 or _Lop31). When parked, lines 2-3 say "PARKED BY DESIGN — ABI-31 landing" and the session LANDS per docs/ctrl17_abi31_landing_runbook.md (branch stage2-trainer-fixes 9aaaef1e, wheel staged, sha in the runbook) — nothing pending on Luiz for it.
Roadmap after STOP: CTRL-17 audit -> CTRL-8 stage 2 -> multi-axis round 1 (stage 2 BEFORE multi-axis, Luiz 26/09).
IDS: 94 QSR -abi13 reruns PAUSED. IDS IS HIGHEST PRIORITY — never stop/pause/hold IDS for controller work. Open checks all DONE: ga_state PASSED (WNN-1 closed), s3 marker REPAIRED 28/09 06:20 (backup in experiments/marker_backups/). s3 banked 05:51 EDT 28/09 (headline NEURONS#0 = the _pipeN30 s3 genome, bit-identical: the counter-RNG did NOT change the GRID/NEURONS prefix, so the old 'bit-identical for s2 only' era note below is WRONG). s4 flying.

AS OF 26/09/2026 15:10 EDT — WNN-1 LANDED, HOLD RELEASED, s3 FLYING. Merge 68f408c2 (ga-template-unify: WNN-1 +
eval-batch-pack) + worker wheel ABI 14 installed in one step; smoke rc 0 (5 stages, 15-candidate stage-select). s2
_full30 banked 14:40 (marker 1/4; writer bug fixed 64059ede — markers now carry held_stage_multiseed, all 5 stages;
s2 repaired from its .out). s3 _full30 launched 15:08 on git=68f408c2 (counter-RNG; packed eval sub-batches — watch
BITS widths: expect >> 2, the "[ControllerEvaluator] N genomes -> K sub-batches (widths [...])" line). OPEN CHECKS for
the ticks: (1) once s3 NEURONS writes an in-stage checkpoint (gen >= 2), read its header
(load_checkpoint(..., skip_population=True)) and confirm extra["ga_state"] = {stopper, scaler, incumbent} — the
smoke's 2-gen stages could not exercise the cadence path; (2) IDS: worker_swap pid 45016 watches flow 6253 and
restarts the worker when it ends (log /private/tmp/worker_swap_wnn1.log) — confirm the relaunch and that new IDS
flows run on ABI 14; (3) when s3 banks, REPAIR its marker the same way as s2 (its ladder sourced the pre-fix lib).
Era note: s2 = old RNG scheme, s3-s5 = counter-RNG (pairing vs _pipeN30 unaffected; the bit-identical NEURONS prefix
holds for s2 only).

AS OF 26/09/2026 09:30 EDT — LANDING AT THE s2->s3 HOLD CHANGED (Luiz): merge branch `ga-template-unify`
(b4392f95, WNN-1, CONTAINS eval-batch-pack) — NOT eval-batch-pack alone. It needs worker wheel ABI 14 installed in
the SAME step (wnn/accel.py asserts 14; controller runs import it too). Follow the LANDING RUNBOOK in
.claude/plans/ga_template_unification.md — it includes pausing queued IDS flows first. DECIDED (Luiz 26/09 ~13:15): deploy as soon as the CONTROLLER
allows (no waiting on IDS); the in-flight IDS flow finishes on its imported code, then worker_swap.py RESTARTS the
IDS worker clean (runbook steps 6-7), and the paused IDS flows are requeued after the relaunch. Wheel 14 is PRE-STAGED at /Volumes/20260401-WDBlack-SN850X-2TB/cargo-target/wheels/abi14_wnn1_b4392f95/;
merge-tree dry run is clean. When s2 banks and the box idles, say "idle BY REQUEST — WNN-1 landing" and DO the
runbook (nothing is pending on Luiz for it).

AS OF 25/09/2026 10:16 EDT — HOLD ARMED BY REQUEST (Luiz). experiments/HOLD_CONTROLLER exists. `_full30` s31337002
(CTRL-16) flies on untouched and banks normally; the chain then PARKS before s3 (wait_while_held logs `HOLD —` to the
arm log every 10 min). When the box goes idle with the sentinel present, lines 2-3 say "idle BY REQUEST — HOLD for the
eval-batch-pack merge", NOT a failure. At that idle: (1) print the s2 NEW-MARKER block (FIVE stage rows), (2) merge branch
`eval-batch-pack` (34d71ad4: eval sub-batches packed by the SUM of cells, not N x the largest genome; parity-tested),
(3) smoke one short run and confirm a `[ControllerEvaluator] N genomes -> K sub-batches (widths [...])` line with widths
well above 2, (4) rm the sentinel. WHY: s2 ran BITS at width 2 = 199% CPU of 1600% (~4.2 h/gen) because one 3.26M-cell
genome sized the whole population. CTRL-16 verdict rule PRE-REGISTERED (325e11ec, experiments/ctrl16_rule.json): gate bar
+ mean TRUE keys <= the anchor's 808,168; apply with `python scripts/ctrl16_verdict.py` once 4/4 bank. Stage line: print
BITS/CONNECTIONS widths when visible (`dagger-batch: w/w`).

AS OF 22/09/2026 05:00 EDT — GATE FIRED: PROMOTED (04:53 EDT). experiments/promotion_gate_2009.json: mean delta
_pipeN30 − _hd30 (n=4 headline) stable −1.0 pp · err −0.08° · steady −0.15° · alt −0.04 m → 3/4 favourable, err ≤ +0.10°.
Every 95% CI straddles 0 (a pre-registered MEAN rule fired; carry the caveat: sign 3/4 fires by chance 31%; s4 was
a 1/4 loser with alt the only win). ANCHOR = `_pipeN30` and RECIPE = `--skip-stages connections,bits
--max-output-neurons 512 --max-cells 1000000000` from here: STEP 3 `_op30` ×4 (CTRL-15, --obs-pwm ONLY, vs `_pipeN30`)
flying since 04:53 EDT → STEP 4 `_pon30` s2 → STEP 5 `_full30` ×4 → STEP 6 LEVELS n=5 → STOP → CTRL-19 `_alt30`
(now pairs vs `_pipeN30` with the promoted recipe) → multi-axis round 1 (MA_ANCHOR_SUFFIX=_pipeN30 + MA_RECIPE_EXTRA,
--patience-track-pool0 ON there). Line 2 names `_pipeN30` as the control. `_pipeN30` 4/4: hd 0.1165/0.1021/0.1906/0.1224
(ranks 19/7/>40/40), all QSPI-tier (676-1170k TRUE keys), 8.6-11.6 h each vs the anchor's 4.7-6.1 h.

AS OF 20/09/2026 19:10 EDT (addendum to the 15:40 19/09 block below; queue_2009b unchanged, STEP 2 flying).
`_hd30` 4/4 CLOSED 12:46 EDT: era A/B `_hd30 − _hd29` every CI straddles 0 (MEMORY row: stable −1.05 pp
[−5.5,+3.4] · err −0.25° [−0.79,+0.29] · steady −0.30° [−1.03,+0.44] · alt −0.05 m); the systematic change
is SIZE — 573-776k TRUE keys, every `_hd30` winner is QSPI tier (none fits the 2 MB internal flash).
GEN-LINE FORMAT CHANGED (723c1ed0): runs launched after ~19:00 EDT 20/09 print `best=… (new|=)` = pool[0]
and `| offspring:` — see the GEN-LINE SEMANTICS block above; s2 `_pipeN30` keeps the old `| gen:` form.
`--patience-track-pool0` landed DEFAULT OFF (551fe127) — NOT in any recipe; adopt at the multi-axis
round-1 boundary. CTRL-19 (Todo): `_alt30` ×4 = anchor recipe + `--fit-weight-alt 0.05` vs the anchor of
the day, patience flag OFF both sides, slot AFTER queue_2009b STOP and BEFORE multi_axis_chain --round 1.
Line 2 keeps naming the queue_2009b step; when the queue STOPs, name CTRL-19 as the next lever (Luiz to arm).

AS OF 19/09/2026 15:40 EDT (supersedes the 12:10 block below — ABI-30 LINEAGE RESTART FLYING).
WHAT HAPPENED 19/09 afternoon: the DAgger trainer never received the airframe (spec §5.1.3a, memory
project_trainer_airframe_gap — every cf21 run trained on the SYNTHETIC plant, hover 0.20 vs cf21's 0.694).
Luiz: fix + re-fly everything on the fixed trainer. `_hd29` s6 was allowed to bank (15:19 EDT, 98.8/1.73/1.19/
0.258 — the ABI-29 lineage is 5/5 and CLOSED); queue_1909 was then killed at HOLD (logged in its log), the
ABI-30 controller wheel installed (airframe-in-trainer fix + axis-F actuator lag `--motor-lag-s`, settling
time T; τ=T/4), pin held (60/60 legacy-plant lines bit-identical ABI 29→30), Rust 213/213, cf21 smoke rc 0.
LEVER = scripts/queue_2009b_promote_gate.sh (pid 67249, PPID 1; log /private/tmp/queue_2009.log; the 2009
supervisor was swapped out at 16:04 EDT, its `_hd30` chain 39966 untouched). PROMOTION GATE after step 2 (Luiz
16:0x): if `_pipeN30 − _hd30` favours `_pipeN30` on >=3/4 HEADLINE columns and err is not worse by >0.10°, the
neurons-GA pipeline becomes the RECIPE and `_pipeN30` the ANCHOR for `_op30`, `_pon30`, the levels rungs and the
multi-axis round 1 (experiments/promotion_gate_2009.json records the verdict; the tick reads it and names the
anchor on line 2 from then on). Order:
STEP 1 `_hd30` ×4 (anchor, ARM_NO_CONTROL; era A/B vs `_hd29` printed after) → STEP 2 `_pipeN30` ×4 vs `_hd30`
(CTRL-7) → STEP 3 `_op30` ×4 (CTRL-15) → STEP 4 `_pon30` s2 (CTRL-10) → STEP 5 `_full30` ×4 (CTRL-16) →
STEP 6 LEVELS n=5 (CTRL-18: `_hd30` s6, then 96 levels n384 `_L30` ×5, 128 levels n512 `_L30` ×5; off-chip
QSPI tier allowed) → STOP. ~78 h + ~48 h. Then multi_axis_chain.sh --round 1 with MA_ANCHOR_SUFFIX=_hd30.
SUFFIX RULE: the lineage suffix carries the ABI (`_hd30`) — same-suffix re-flies are SKIPPED as banked and
paired_power pairs by suffix. Line 2 names the current step's tag + what it tests. Any `_L30` marker has
levels_per_motor 96 or 128 — print it. The 4 worktree branches (actuator-lag, stats-tools, multi-axis-chain,
trainer-airframe) are MERGED (e43ae0a0); scripts/multi_axis_chain.sh --dry-run is the round-1 plan.
IDS (line 6 only): worker ABI 13, 6072 ~gen 85, 150 queued incl. 94 `-abi13` QSR reruns.

AS OF 19/09/2026 12:10 EDT (superseded 15:40 — queue_1909 killed after step 1; steps 2-5 re-flown as ABI-30 lineage).
LEVER = scripts/queue_1909_close_then_full.sh (pid 180, PPID 1; log /private/tmp/queue_1909.log). Order
(Luiz: "close what is in the middle before a new chapter"): STEP 1 `_hd29` s31337006 (control for the
5th seed; ARM_NO_CONTROL, log /private/tmp/hd29_s6.log) → STEP 2 `_pipeN` s31337006 vs `_hd29` + n=5
paired verdict (CTRL-7) → STEP 3 `_op` ×4 (CTRL-15, --obs-pwm only, vs `_hd29`; secondary vs `_bd`) →
STEP 4 `_pon` s2 (CTRL-10: plant ON, vertical features OFF, vs `_hd29`) → STEP 5 `_full` ×4 (CTRL-16:
GRID→NEURONS→BITS→CONNECTIONS→MEMORY, --skip-stages "," --bits-gens 5 --bits-patience 3, vs `_hd29`,
second read vs `_pipeN`) → STOP. ~60 h total; each arm's .out is logs/controller/sweep_ladder/<tag>.out.
Line 2 names the CURRENT step's tag + what it tests; markers count = the step's own seeds. Stage order
for `_full` has FIVE stage rows (GRID/NEURONS/BITS/CONNECTIONS/MEMORY) — print all of them on its marker.
Smoke of the 5-stage path passed 12:03 EDT (scratchpad/full_smoke, rc 0). IDS: ABI-13 swap COMPLETE 12:22 EDT —
6072 finished gen 67 on the new wheel clean, the watcher un-paused all 56 (queue 1 running / 150 queued incl. the
94 `-abi13` QSR reruns / 297 older paused untouched). 6073 (ablqsr) is the first QSR flow on the fixed trainer:
expect ~1.5-2 h, not 10 h — if it runs >4 h, say so on line 6.

AS OF 19/09/2026 12:00 EDT (superseded 12:10; BOX IDLE BY DESIGN — no longer true).
EVERYTHING THE 15/09 BLOCK QUEUED HAS FLOWN AND BANKED — the repair sequence (recalc passes)
finished, the offline-connectivity probe CLOSED (rho 0.33/0.29), stage D `_pipeN` 4/4 (5d81bb44),
arm B label-only `_dl` 4/4 (035e06b2), clean control `_hd29` 4/4 (b8068f05, 08:03 EDT 19/09).
NO chain, NO supervisor, NO phased_ga, NO repair job, NO probe is running or queued. Tick lines 2/3:
"no run — box idle BY DESIGN; pending on Luiz: pick the next lever (CTRL-15 `_op`, full pipeline arm,
5th seed)". Do NOT call the IDS worker a controller job.
VERDICTS (era-clean, arm − `_hd29`, n=4, mean [95% t-CI]):
  `_pipeN` (GRID→NEURONS→MEMORY): stable +2.05 pp [−1.6,+5.7] · err −0.21° [−0.50,+0.09] · steady −0.16°
  [−0.20,−0.12] EXCLUDES 0 · alt −0.07 m [−0.10,−0.05] EXCLUDES 0 · hd −0.041; all 4 winners FIT the H743
  (325k/351k/399,425 EXACT/325k TRUE keys). CTRL-7 → DONE 19/09 ("err unresolved at n=4").
  `_dl` (label only): null on attitude (err +0.13°, steady +0.17° 0/4), alt −0.17 m, 2-3x jerk. Not adopted.
  `_hd29 − _hd` era A/B: NO systematic trainer-era shift (every CI straddles 0) — STRADDLE caveat RETIRED.
EXPORTER FIXED 19/09: export_controller_c.py / count_true_keys.py read the GENOME's neuron count
(spec_from_arch: levels = output_neurons // motors) — `_pipeN` s4 on=248 = 4×62 levels, 1176 KB packed.
PLANE: CTRL-7 Done · CTRL-9 (`_dl`) banked, still In Progress (Luiz to close) · CTRL-15 `_op` ×4 in Todo
(NOT launched) · candidate not yet a story: FULL pipeline GRID→NEURONS→BITS→CONNECTIONS→MEMORY
(--skip-stages "" — phased_ga's native order; Luiz 19/09) ×4 ≈ 32 h.
IDS SIDE (for line 6 only): worker on ABI 13 since 11:40 EDT 19/09 (QSR OI-trainer fix); flow 6072
resumed from gen 66 as the smoke; 94 QSR `-abi13` reruns queued (ids 6264-6357) behind the 56 earlier
flows. IDS is FIFO — never reorder.
SERVICES: dashboard/worker/sampler/watchdog/vite all relaunched via detach_launch.py (PPID=1) after the
11:13 EDT CLI restart reaped the nohup-launched set; post_reboot_bringup.sh now uses the helper.

AS OF 15/09/2026 16:00 EDT (supersedes the 10:15 block below).
TICK RULE (Luiz 15:5x EDT): NEVER print "box idle" while a controller-side job runs. The marker-repair
sequence (recalc_headlines.py passes, pid 66162) and the offline-connectivity validity probe
(offline_connectivity_probe.py, worktree /Users/lacg/wnn-offline, isolated wheel) take the GPU/CPU —
line 2 names them with progress + ETA, line 3 carries the current pass's changed/unchanged/refused
tally and the probe's latest milestone. "box idle" is reserved for nothing controller-side at all.
FLYING: (1) repair sequence — rescore 3rd pass done → arch-only done (14 unch / 1 changed / 1 refused)
→ MEMORY pass 53 (since ~14:55 EDT, ~10 min/marker) → CONNECTIONS 75; ETA ~14:00-18:00 EDT 16/09;
then leaderboard precedence recalc > aligned > holdout (step 5). (2) offline probe — launched 15:35
EDT (scratchpad/probe_run.sh|.log): population = _bd s2 CONNECTIONS ckpt (57), dataset A = 200 DAgger
episodes over the 8→30° curriculum (400k records, 5 folds), proxy = mean held-out H(y|a) (elite 0.7357,
pop 0.7321-0.7389, H(y) 0.905), truth = evaluate_batch ZRank fitness; then dataset B at the scorer's
5°. Verdict = Spearman: rho >= 0.7 build · <= 0.4 CLOSED · between report. Output
experiments/offline_probe/PROBE_*.json.
QUEUED: scripts/post_repair_queue.sh (pid 28596, PPID 1) → stage D `_pipeN` ×4 → arm B label-only
`_dl` ×4 → STOP (both via scripts/seed_arm_chain.sh; CTRL-7 / CTRL-9 on the Plane board).

QUEUE AS OF 15/09/2026 10:15 EDT (POST-REBOOT, macOS 27; BOX IDLE BY DESIGN — the queue DRAINED;
supersedes the 13/09 15:50 block).
Everything the 13/09 block queued has FLOWN and BANKED: no-steal window 2/2 (b24n384 s2 _win2 + k=1
twin, 14/09), arm B re-fly 4/4 (`_bd` s2-s5, ABI 29, last banked 23:20 EDT 14/09, commit 1661bf55),
mut1tap 4/4 earlier. NOTHING IS QUEUED and NO chain/supervisor exists — that is the 13/09 STEP 4
"STOP". Tick lines 2/3: "no run — box idle BY DESIGN, queue drained; pending on Luiz: pick the next
lever". Candidate levers, all UNQUEUED (Luiz's call): window-k seeds 3-5 (declined 13/09), Stage D
pipeline A/B, stage-2 horizontal translation (needs trainer audit), 3rd translation arm (plant ON,
features OFF), sn>0 x altitude (low priority), offline connectivity (design first), leak multi-seed
ladder (conditional), the paper-rows stale-altitude rerun (declined 12/09).
ARM B 4/4 HEADLINE paired verdict (n=4, t-CI, arm − _hd control): err −0.39° [−0.68,−0.10] EXCLUDES 0
(4/4); steady −0.16° [−0.43,+0.12]; alt −0.10 m [−0.44,+0.23]; stable +0.25 pp [−1.7,+2.2] — steady/
stable/alt INDETERMINATE at n=4. Two-flag bundle. Arm winners 2.6-4.0x the H743 flash — NOT deployable.
REBOOT 15/09 ~09:36 EDT (macOS 27): scripts/post_reboot_bringup.sh relaunched dashboard (CARGO_TARGET_DIR
binary), IDS worker (rayon 13, requeued flow 5938), mem sampler + watchdog, vite (https://localhost:5173);
all PPID 1. The MARKER-REPAIR SEQUENCE WAS DELIBERATELY NOT RELAUNCHED (SKIP_REPAIR=1): both recalc
passes were refusing ~all rows — DIAGNOSED 15/09 09:3x EDT: GRID#2 is the only arch-only candidate in the
GRID top-3 (checkpoint cells-carrying idx [0,1,10,11,23,24,26,34] = the 8-genome holdout sample), so it is
RE-TRAINED by the recalc, and `build_run_args` rebuilds NO training-side flag (teacher-hover guessed
'legacy' when the marker lacks the field — every derived-hover run before ABI 29 refuses; and every run
flown before ABI 28 trained under the pre-stale-altitude-fix replay, so today's wheel can never reproduce
its cells). Gate 3 is CORRECT; its inputs are wrong. The 7 gate-1 "identity None" refusals are old .out
files with no `fit =` line (alt-weight sweep). Fix = Luiz's call: (a) rebuild the training flags from the
.out/marker (hover, leak, dmax, gamma, label scale) AND accept that pre-ABI-28 rows cannot pass gate 3 on
this wheel — score GRID#2 with cells trained TODAY and label the row, or (b) drop GRID#2 from the recalc
candidate set (select over the cells-carrying 8), or (c) abandon the recalc. Do NOT relaunch the sequence
as-is (each refused marker costs 12-36 GPU-min). Recalc so far: 1 accepted-unchanged (s2_bd), 0 changed.
XCODE 27 (auto-installed 00:13 EDT 15/09) BROKE /usr/bin/git: "You have not agreed to the Xcode license".
Workaround in any shell: `export DEVELOPER_DIR=/Library/Developer/CommandLineTools` before git. Permanent
fix needs Luiz: `sudo xcodebuild -license accept`. Every commit/push in a tick must set DEVELOPER_DIR.
Tick cron re-armed 15/09 after the reboot (session-only; CLI restarts kill it).

QUEUE AS OF 13/09/2026 15:50 EDT (WINDOW-K STOPPED at s2_win4; NO-STEAL WINDOW ARMS then ARM B;
supersedes the 12:05 block's queue).
Luiz: window-k n=1 per k on seed 2 already reads as a direction (win2 79.8%/3.96° → win3 16.0%/8.26°
→ win4 flying); framed1 at k=2 takes ~85 of the anchor's 256 current-frame neurons (2:1 recency
split). Window-k supervisor 61549 + refly queue 51294 KILLED (queued runs only); the ladder child
94138 keeps flying s2_win4 (banks ~19:20 EDT). Seeds 3-5 of window-k are NOT flown.
scripts/post_wink_queue.sh (pid 65814, PPID 1, log /private/tmp/post_wink_queue.log) waits for the
win4 marker, then: STEP 1 `SL_C_b24n384_..._s31337002_win2` — k=2 framed1 at n=384 = exactly 256
current + 128 previous (Luiz's "no-steal" arm; NOTE n=384 ⇒ 96 levels/motor vs the anchor's 64);
STEP 2 `SL_C_b24n384_..._s31337002` — k=1 n=384 twin (separates neuron count from the timeline);
STEP 3 arm B re-fly ×4 via armb_refly_queue.sh (~20 h); STEP 4 STOP — box IDLE, say so.
Lever lines: STEP 1/2 "no-steal window: does adding a previous frame (256+128) match the 256n
k=1 anchor?"; STEP 3 "arm B true-delta label (--dagger-label-delta --obs-pwm) vs the _hd controls —
RE-FLY on the obs_pwm-fixed wheel". Markers: STEP 1/2 n/2 (`b24n384.*s31337002(_win2)?\.json`),
STEP 3 `_bd\.json` n/4.

DEPLOYED 13/09/2026 14:34-14:37 EDT (armb_deploy.sh, exited): ram_controller ABI 29 INSTALLED
(wheel sha 026e02aa…) + EXPECTED_ABI=29 committed (0707c70a); smoke of the arm B bundle on the
installed wheel 100%/2.53° → HOLD lifted; window-k resumed with s2_win4 on ABI 29 at 14:37 EDT
(provenance line abi=29; obs_pwm-off runs bit-identical). win3 banked 14:33 EDT: HEADLINE
16.0%/8.26°/9.00°/0.539m (MEMORY#2) vs win2 79.8%/3.96° vs _crn 99.6%/1.41° — k=3 worse at n=1.
Remaining supervisors: window-k chain 61549 (10 runs to go) and armb_refly_queue 51294 (waits for
12/12 then re-flies arm B ×4 on the fixed wheel). Wheel-swap question CLOSED for the controller
wheel (the worker wheel is untouched, still ABI 12).

UPDATE 13/09/2026 13:00 EDT — obs_pwm needed a THIRD fix (05fe0f68): fixes 1+2 alone still left the
smoke dead (CPU miss diagnostic: 1-6 hits/256 per step vs 14-25 for the control). Cause: the raw
accumulator encodes the per-episode COLLECTIVE JITTER (anchor 0.66-0.76 at t=0) and splits the memory
by episode; the feature is now pwm − bank_anchor, the replay stream carries the feature value
(ReplayObs.pwm_dev). Smoke on the v2 wheel (logs/controller/armb_smoke_fixed2/): ctrl 100%/2.48° ·
+label-delta 90%/3.18° · +obs-pwm 100%/2.57° · both 100%/2.53° — all fly. The deploy script installs
whatever wheel sits at the fixed path: now the v2 build (sha 9739f144…, ABI 29, 208 tests). Nothing
else in the 12:05 block changes.

QUEUE AS OF 13/09/2026 12:05 EDT (obs_pwm FIXED e554661b, ABI 29 wheel BUILT; deploy + arm B re-fly
ARMED; window-k flying; supersedes the 10:45 block for what is queued).
Luiz 11:3x EDT: "Fix both!" — DONE in source (207 controller tests incl. a new CPU/GPU record parity
sweep with obs_pwm ON): ReplayObs.pwm_acc stream (rollout records the accumulator; CPU bptt/split +
Metal train/record buffers 25/22 restore it; fail-loud guards) + WnnController.set_pwm_accumulator
for the fitter (teacher's previous action ⇒ real ladder). obs_pwm-off runs bit-identical.
WHEEL: built, NOT yet installed — /Volumes/…/cargo-target/wheels/ram_controller-2026.212.37-cp311-
abi3-macosx_11_0_arm64.whl (sha 40b67d8c…). It also carries today's ram_core delta (the deferred
swap): additive + the never-flown QUAD_BINARY read. Provenance line records wheel sha per run.
THREE SUPERVISORS, all PPID 1, all fail closed:
  1. window-k chain (queue_after_ab_chain.sh 61549) — run 2/12 s2_win3 flying, ETA ~15:20 EDT.
  2. armb_deploy.sh (50153, scratchpad, log /private/tmp/armb_deploy.log): HOLD is SET (12:02);
     when win3 banks the ladder parks; the deploy installs the wheel + sets EXPECTED_ABI=29 in ONE
     step, smokes the arm B bundle (logs/controller/armb_smoke/both_fixed.out), and rm's the HOLD
     ONLY if the smoke flies (stable>=50%, err<=10°). If it fails, HOLD STAYS and the box idles —
     escalate; wheel and Python stay consistent either way. Expect ~10 min idle around 15:20-15:35.
     While it runs the controller count reads 1 (the smoke) — expected. src/wnn/control/_accel.py
     will show as modified (EXPECTED_ABI 28→29) — commit it after the deploy log says installed.
  3. armb_refly_queue.sh (51294, scripts/, log /private/tmp/armb_refly_queue.log): waits for
     12/12 _win markers AND the window-k chain to exit, checks the installed ABI >= 29, archives
     the void `_bd` s2 marker/out/winner to experiments/sweepladder_markers_void_abi28/ (README),
     then runs arm_b_delta_label_chain.sh (4 seeds, ~20 h). Lever line then: "arm B true-delta
     label (--dagger-label-delta --obs-pwm) vs the _hd controls — RE-FLY on the obs_pwm-fixed wheel".
Tick: lever = window-k until its 12/12; box line counts 1 controller. Any "ABORT" in the two
armb logs is an escalation.

ARM B DIAGNOSED (13/09 11:05 EDT, smoke DONE — box back to ONE controller = window-k).
Smoke logs/controller/armb_smoke/{ctrl,obspwm,labeldelta,both}.out (same shape/recipe, tiny budget):
ctrl 100%/2.48° · +label-delta 90%/3.18° (flies) · +obs-pwm 0.0%/70.1° (DEAD) · both DEAD.
`--obs-pwm` is the killer, `--dagger-label-delta` is innocent. TWO defects on the pwm feature:
 (1) THRESHOLD FITTER (evaluator.py fit_thresholds_from_pid_rollouts): the feature controller it
     drives is untrained → its accumulator never leaves the anchor → the 4 pwm features are
     CONSTANT during calibration → quantile ladder DEGENERATE (all 8 thresholds = 0.5, span 0,
     verified). Any deploy deviation flips all 32 pwm bits → every RAM lookup misses → student
     does nothing (effort 0.9, mono_viol 2).
 (2) REPLAY (Rust, documented KNOWN GAP, test replay_parity_for_policy_state_features
     OBS_PWM_FIXED=false): training replays the recorded trajectory without restoring the
     accumulator, so pwm features are frozen at hover in TRAIN and evolve in DEPLOY. Fix = the
     same student_pwms plumbing as Fix A (obs_dhat).
Both must be fixed before --obs-pwm means anything; arm B (true-delta label) NEEDS obs_pwm by
design ("or the student is taught a function it cannot see"). Every earlier --obs-pwm driver
(c2k, bit_sweep, e5 x3, frame_fix x3, low_edge) carried at least defect (2). DECISION IS LUIZ'S:
fix (1)+(2) → controller wheel rebuild (swap-free) + Python fitter → smoke → re-fly arm B ×4
(~20 h) — or drop arm B. NOTHING queued for arm B until he rules.

QUEUE AS OF 13/09/2026 10:45 EDT (HOLD LIFTED; post-D0 queue KILLED; WINDOW-K FLYING directly;
supersedes the 03:30 block).
Luiz (10:3x EDT): "we have lots of things on queue... why is it on hold?" — the HOLD idled the whole
sequential queue behind one broken arm. FIX: killed the parked supervisors (post_d0_queue 6225,
arm_b_delta_label_chain 85345, sweep_ladder_gamma 15369 — all sleeping in wait_while_held, NO run
was computing), rm'd experiments/HOLD_CONTROLLER, launched STEP 4 directly:
  scripts/queue_after_ab_chain.sh  pid 61549 (PPID 1), log /private/tmp/queue_after_ab.log,
  nohup /private/tmp/queue_after_ab.nohup. Idempotent: probe markers + leak090 4/4 + s2_win2 SKIPPED;
  flies the remaining 11 window-k FRAMED runs, seed-major: s2 win3, win4; s3 win2,3,4; s4 win2,3,4;
  s5 win2,3,4 (~4.7 h each, ~50 h). Controls = the banked b24 n256 CRN runs (s2 = _crn).
  Lever line: "window-k FRAMED (input-window-k 2/3/4, conn-policy framed1, stride 10) vs the
  b24 n256 anchors — does a longer framed input window buy attitude without an altitude cost?"
  Markers count: `_win[234]\.json$` → n/12 (s2_win2 already banked 09/09).
ARM B (STEP 3) is OUT of the queue: s2 `_bd` VOID (trainer dead at every stage, 0.0%/57°), runs
2-4 NOT flown. Pending on Luiz/me: diagnose the --dagger-label-delta --obs-pwm trainer under a
tiny smoke (levels 6) BEFORE any re-fly; then a fresh arm B chain (arm_b_delta_label_chain.sh is
idempotent — it would skip s2 unless the void marker is moved aside). Do NOT relaunch
post_d0_queue.sh as-is (it re-enters arm B at 1/4).
Wheel-swap question (22:45 block) still open; no swap unasked.

QUEUE AS OF 13/09/2026 03:30 EDT (arm B run 1/4 BANKED VOID 03:01 EDT; box HELD before run 2/4;
supersedes the 01:05 block — which follows and still holds for the 2x2 verdict + arm B diagnosis).
`_bd` s31337002 marker: rc 0, 8424 s, HEADLINE 0.0% / 57.15° / 57.15° / 0.238 m (CONNECTIONS#0);
GRID 0.0±0.0% / 62.05±1.96°; CONNECTIONS = MEMORY 0.0±0.0% / 57.15±2.62°; effort 0.916. VOID row —
NOT banked into git/leaderboard by the tick (a dead trainer is not a result); leave it on disk for
the diagnosis. The ladder (sweep_ladder_gamma.sh, child of arm_b_delta_label_chain.sh 85345, of
post_d0_queue.sh 6225) is parked in wait_while_held before s31337003_bd — /private/tmp/
sweep_ladder_gamma.log prints "HOLD — still held" every 10 min. NOTHING FLIES until
experiments/HOLD_CONTROLLER is removed. Tick lines 2/3 while held: "no run — HOLD set after arm B
run 1/4 banked void (grid dead 0.0%/62°); pending: Luiz's arm B diagnosis, then rm the HOLD (resumes
at arm B run 2/4) or kill the queue supervisor + relaunch with arm B fixed/bypassed".

QUEUE AS OF 13/09/2026 01:05 EDT (2x2 COMPLETE 4/4 + VERDICT; arm B run 1/4 flying DEAD-ON-ARRIVAL;
HOLD SENTINEL SET by the tick; supersedes the 22:45 block).
2x2 leak×label-scale COMPLETE 4/4, banked (s2/s3/s4/s5 `_l090_ls2`, ABI 28). VERDICT on the HEADLINE
(paired, n=4, t-CI): interaction (leak cost at s=2 − at s=1) err +0.16° [−0.88,+1.19] · steady +0.23°
[−0.66,+1.11] · alt −0.24 m [−1.16,+0.68] · stable −0.8 pp [−4.6,+3.0] — ALL straddle 0; the leak's
altitude cost at s=1 +0.35 m [−0.54,+1.25] (s3's 1.545 m drives it), at s=2 +0.12 m [−0.12,+0.35];
NO evidence s=2 removes the leak's altitude cost; the two levers are independent at n=4 (a direction).
s2's control is `_crn` (the bare s2 is rotation-era) — the chain's own ctrl_tag does the same.
STEP 3 arm B (`--dagger-label-delta --obs-pwm --teacher-hover derived`, controls `_hd`) run 1/4
`SL_C_..._s31337002_bd` started 00:40 EDT under scripts/arm_b_delta_label_chain.sh (pid 85345) →
phased_ga 85433. ITS GRID IS DEAD: winner 0.0% stable / 60.19° err; GRID multi-seed held-out
0.0±0.0% / 62.05±1.96° / mono_viol 2 / effort 1.19; ALL 55 grid+expand points ~70°/0.0% (control
`_hd` s2 grid: 98.4% / 1.93°). Structural, not a draw — the two-flag bundle had NEVER flown end-to-end
(d0_smoke flew hover only; no .out carries the flag). ESCALATED at the 01:00 tick; Luiz asleep.
ACTION TAKEN: `experiments/HOLD_CONTROLLER` touched 01:02 EDT (reversible: rm) — the chain's
wait_while_held holds BEFORE run 2/4 launches, after run 1/4 banks (~05:30 EDT). Run 1/4 was NOT
killed (never kill a running run unasked). Lever line for arm B while it flies: "arm B true-delta
label (--dagger-label-delta --obs-pwm) vs the derived-hover anchors — GRID DEAD, escalated, HOLD set".
FOR LUIZ (morning): (1) decide arm B — diagnose the delta-label trainer under a smoke
(scripts/…smoke with --dagger-label-delta --obs-pwm, levels 6, tiny budget) before any re-fly; the
`_bd` s2 marker, if it banks, is a VOID row (label it); (2) rm the HOLD to resume the queue (it
would resume at arm B run 2/4 — kill the queue supervisor first if arm B is to be skipped, then
relaunch post_d0_queue.sh only once arm B is fixed or its step is bypassed); (3) the wheel-swap
decision from the 22:45 block still stands (no swap unasked).
Tick lines while HOLD is set and the box is idle: "no run — HOLD set after arm B run 1/4 (grid dead);
pending: arm B diagnosis, then rm experiments/HOLD_CONTROLLER".

QUEUE AS OF 12/09/2026 22:45 EDT (2x2 run 4/4 flying; public package + wgpu landed; WHEEL
SWAP DECISION DEFERRED to Luiz tomorrow morning; supersedes the 12:50 block).
2x2 leak×label-scale (post-D0 step 2): runs 1-3/4 banked (s2/s3/s4 _l090_ls2), run 4/4 = seed
31337005 flying since 21:42 EDT (ETA ~00:40 EDT 13/09). Interaction so far (HEADLINE, difference of
differences): s2 alt −0.13 m / err +0.26°; s3 alt −1.06 m / err −0.66°; s4 alt +0.28 m / err +0.92°
— three seeds, three signs; verdict = paired CI at n=4 (leak_x_labelscale_chain.sh prints it).
Then the queue continues on its own: STEP 3 arm B (4 runs `_bd`, controls = _hd), STEP 4
window-k 2..12 (11 runs), STEP 5 stop. Lever line for arm B: "arm B true-delta label
(--dagger-label-delta --obs-pwm) vs the derived-hover anchors".
SOURCE/WHEEL NOTE: ram_core source (public package work, 12/09) is ahead of BOTH installed research
wheels; the delta is additive + the QUAD_BINARY read (mode never flown); controller 206 + worker 116
tests pass on today's source; ABI unchanged. NO swap unless Luiz says so (decision deferred to 13/09
morning); provenance line already records git sha per run. Options if he wants one: controller =
touch experiments/HOLD_CONTROLLER → holds after the current run banks → smoke → install → rm;
worker = scripts/worker_swap.py --auto-detect-running --install-wheel … at the flow boundary.

QUEUE AS OF 12/09/2026 12:50 EDT (RERUN DECLINED — option (a); POST-D0 QUEUE RELAUNCHED;
supersedes the 10:15 block).
`_fix` banked 12:26 EDT (5d423ef2): HEADLINE 97.6%/1.75°/1.33°/0.335m; one-flag pair vs void
`_hd` s2 (same recipe, bug only): −0.6pp/−0.32°/−0.19°/−0.351m — the fixed wheel is BETTER. Luiz (12:4x EDT): the fix is good but the shift is NOT worth 150 h —
NO rerun; void rows STAND with a caveat; revisit (b) step-2-only or (c) full if later data
says so. scripts/stale_altitude_refly_chain.sh stays on disk, go-gated (SAR_GO=1), unused.
HEADLINE ONLY (Luiz, 12/09): every pair is read on the HEADLINE held-out; never lead with a
stage row. Seed-2 headline: _fix 97.6%/1.75°/1.33°/0.335m · _hd (bug only) 98.2%/2.07°/1.52°/
0.686m · _crn (bug + legacy hover) 99.6%/1.41°/0.85°/0.300m — the fix beats _hd, _crn beats
both; n=1. No straddle caveat is to be printed (Luiz removed it).
RELAUNCHED 12:49 EDT: scripts/post_d0_queue.sh (pid 6225, PPID 1, log
/private/tmp/post_d0_queue.log, nohup /private/tmp/post_d0_queue.nohup). Step 1 skipped
(4/4 _hd). Live steps, ONE controller at a time, marker-gated, HOLD sentinel honoured:
  STEP 2  2x2 leak x label-scale, LS_STAR=2 forced, derived hover, 4 runs `_l090_ls2`
          (~20 h) — leak_x_labelscale_chain.sh, log /private/tmp/leak_x_labelscale.log.
          Lever line: "2x2 leak×label-scale — does s=2 remove leak 0.90's altitude cost?"
  STEP 3  arm B true-delta label (--dagger-label-delta --obs-pwm), derived hover,
          controls = _hd, 4 runs `_bd` (~20 h) — sentinel LABEL_REBASE_LANDED present.
  STEP 4  window-k FRAMED runs 2..12 (~50 h) — queue_after_ab_chain.sh.
  STEP 5  STOP — multi-axis programme is spec only. Box IDLE; say so.
Idle window: touch experiments/HOLD_CONTROLLER (never kill the queue).

QUEUE AS OF 12/09/2026 10:15 EDT (RE-FLY `_fix` FLYING; rerun chain WRITTEN, go-gated;
supersedes the 10:xx block).
FLYING: SL_C_b24n256_cf21_brushless_L4C_g10_s31337002_fix (seed-2 anchor on the fixed
wheel, derived hover, CRN) under /private/tmp/…/scratchpad/stale_refly.sh → sweep_ladder_gamma
→ phased_ga; started 09:33 EDT, ETA ~18:40 EDT. Lever line: "stale-altitude fix re-fly —
first read of how bad the void data was". On its marker: bank (count_true_keys →
gate_distance_leaderboard → git add -f → commit/push) and report the PAIR per stage
(GRID/CONNECTIONS/MEMORY/HEADLINE, four columns): the ONE-FLAG pair is `_fix` vs `_hd`
s31337002 (both derived hover; only the fix differs); `_crn` also differs by hover.
Luiz's DECISION (12/09 09:5x EDT): IF the pair shows a material shift → rerun the PAPER
ROWS ONLY, 33 runs / ~150 h: scripts/stale_altitude_refly_chain.sh (written, dry-tested on
a scratch copy, refuses without SAR_GO=1). Rankings whose arms were all equally affected
(gatedwsweep, fitnessab, altweight, specialist1, stage1lambda, bits round 1, the round-2
grid) are NOT re-flown. The chain archives the void markers to *_markers_void_abi27/
(README in each), re-flies under the same tags, and pairs only against abi-28 markers.
LAUNCH (only after Luiz's go, box idle, `_fix` banked):
  SAR_GO=1 nohup bash scripts/stale_altitude_refly_chain.sh \
    > /private/tmp/stale_altitude_refly.nohup 2>&1 &   (start_new_session; verify PPID=1)
  then git add -f the *_void_abi27 dirs + commit. Log /private/tmp/stale_altitude_refly.log.
IF the pair shows NO material shift → nothing reruns; the void rows stand with a caveat.
The post-D0 queue must NOT be relaunched as-is. HOLD sentinel live.

QUEUE AS OF 12/09/2026 10:xx EDT (STALE-ALTITUDE-FEATURES BUG FIXED; box IDLE awaiting
Luiz's rerun-scope decision; supersedes the 02:30 block).
Controller wheel ABI 28 INSTALLED (marker-provenance merged 50a9bdba + the fix): every
replay trainer (CPU BPTT, CPU split, Metal train/record, Python fallback refuses) now
re-applies the per-step vertical/horizontal observation the rollout recorded; 206 Rust
tests pass incl. 5 new pins; smoke rc 0 (logs/controller/stale_altitude_fix/smoke.out,
provenance line abi=28 wheel_sha256=f8aafb70e1dcd641). The 148 banked altitude-regimen
runs (594 h, 14/08→12/09, incl. the 4 anchors, arm A, D0 A/B) are VOID —
docs/controller_stale_altitude_rerun_inventory.md. NOTHING FLIES until Luiz sets the
rerun scope/order; the post-D0 queue must NOT be relaunched as-is (its steps compare
against void markers). Tick lines 2/3: "no run — box idle; stale-altitude fix landed,
awaiting rerun order (inventory doc)". HOLD sentinel is now live in controller_arm_lib.

QUEUE AS OF 12/09/2026 02:30 EDT (A/B COMPLETE; box IDLE BY DESIGN; supersedes 21:26).
D0 A/B 4/4 banked 02:10 EDT: EQUIVALENT — err −0.008° CI [−0.30,+0.29], alt +0.004 m
CI [−0.23,+0.23], both straddle; derived hover CONFIRMED as default (spec §0.10,
docs/controller_d0_ab_verdict.txt, commit 62084929). The d0 chain exited; the queue was
killed 21:26 by request. NOTHING IS FLYING AND NOTHING WILL LAUNCH — that is the
requested idle window. Tick lines 2/3: "no run — box held idle for the
marker-provenance merge (spec §5); A/B complete 4/4". NOT an escalation. Do NOT relaunch.
NEXT (needs Luiz or an explicit order): merge branch marker-provenance (worktree
/Users/lacg/wnn-provenance: R9 provenance line + marker field, R11 stable_fail export +
scripts/stable_failure_ci.py, HOLD sentinel, harness fix) into
controller-grid-orchestrator-unification; smoke ONE 4-minute phased_ga; then relaunch
`bash scripts/post_d0_queue.sh` detached — idempotent, skips step 1, goes to the 2x2
(s=2 forced, derived) → arm B → window-k. ALSO pending at this window: training.py:513
rate=None refusal. OPEN DECISION: D8 (spec §0b) — the CPU replay trainer feeds stale
vertical features to EVERY altitude-regimen run; the probe is not built; Luiz may want
it before the 2x2 flies.

QUEUE AS OF 11/09/2026 21:26 EDT (queue KILLED by request; supersedes the 14:36 block).
post_d0_queue.sh (pid 38411) was killed at 21:26 EDT ON LUIZ'S ORDER to make an idle
window. The D0 A/B chain (d0_hover_ab_chain.sh, pid 40354, now PPID 1) and its runs
were NOT touched: run 3/4 s31337004_hd was flying at the kill and the chain launches
4/4 s31337005_hd by itself. After 4/4 banks (~05:00 EDT 12/09) the chain exits and
NOTHING launches — THE BOX IS IDLE BY DESIGN. Tick lines 2/3 then read:
"no run — box held idle for the marker-provenance merge (spec §5)". Do NOT relaunch.
PENDING AT THAT WINDOW (branch marker-provenance, worktree /Users/lacg/wnn-provenance,
commits 401e5a85 f6b0e512 + the HOLD sentinel): merge into
controller-grid-orchestrator-unification, smoke ONE 4-minute phased_ga, relaunch
`bash scripts/post_d0_queue.sh` detached (idempotent: step 1 complete → straight to
step 2). Also at that window: the training.py:513 rate=None refusal (Python-only).
From that merge on, an idle window is REQUESTED, never made by a kill:
`touch experiments/HOLD_CONTROLLER` → every chain banks its current run and waits
(logs "HOLD —"); `rm` it to resume. A tick that sees the box idle must check for
that file and say "idle by request (HOLD present)" if it is there.
A/B so far 2/4: s2 _hd 3 fails/500 vs _crn 2; s3 _hd 3 vs plain 5; err deltas
+0.24°/−0.01° — all CIs straddle, n=2 MDE ~2° err; nothing resolved (expected).


QUEUE AS OF 11/09/2026 14:36 EDT (D0 LANDED; supersedes the 09:50 block below).
D0 FIX DEPLOYED: merge c6adf6f9, controller wheel ram_controller-2026.212.37 ABI 27
installed at the idle window; --teacher-hover {legacy,derived} (default legacy, proven
BIT-IDENTICAL to arm A's banked smoke on the old wheel); derived smoke rc 0. Sentinel
experiments/labelscale_markers/LABEL_REBASE_LANDED.json created by the deploy (arm B
unblocked). Every chain now appends --teacher-hover ${TEACHER_HOVER:-derived}.
THE QUEUE — scripts/post_d0_queue.sh (pid 35306, PPID 1, log /private/tmp/post_d0_queue.log),
idle-gated, marker-gated, fails closed, IN ORDER:
  1. D0 A/B: scripts/d0_hover_ab_chain.sh, 4 runs tagged _hd (--teacher-hover derived) vs
     the banked legacy anchors (CRN for seed 2), ~20 h. Lever name: "D0 A/B (derived
     teacher hover vs legacy 0.5; equivalence check)". EXPECTED EFFECT ≈ 0 (probe ratio
     1.01). Read: ERR primary (MDE ~0.6°), ALT = no-regression check (a CI excluding 0 on
     alt is a BUG), steady secondary, stable descriptive. CI not tally. If both straddle
     zero → derived becomes the DEFAULT. Log /private/tmp/d0_hover_ab.log.
  2. 2x2 leak x label-scale FORCED on s=2 (LS_STAR=2), derived hover, 4 runs _l090_ls2,
     ~20 h. Lever name: "2x2 leak x label-scale (s=2 forced, derived hover)". Inputs (s=2
     arm, leak-0.90 control) were LEGACY-trained — state it; the A/B bounds that gap.
  3. ARM B true-delta label, derived hover, controls = the _hd A/B runs, 4 runs _bd, ~20 h.
     Lever name: "arm B true-delta label (2-flag bundle, derived hover)". Gated on the
     sentinel (present). Log /private/tmp/arm_b_delta_label.log.
  4. WINDOW-K FRAMED runs 2..12, derived hover, via queue_after_ab_chain.sh, ~50 h.
  5. STOP — multi-axis programme has a spec (docs/multi_axis_programme_spec.md draft 3 +
     §0 D0), no chains yet.
ARM A COMPLETE 12/12; CI read: s=8 costs +0.21 m alt / +1.2° err (CIs exclude 0), s=4
costs 0.8 pp stable, s=2 unresolved. No rung adopted.

QUEUE AS OF 11/09/2026 09:50 EDT (Luiz's order; supersedes the 08/09 22:20 block below).
MEASUREMENT FIX LANDED FIRST (commit 4b2bb46a, scripts/paired_power.py, output in
docs/controller_paired_power.txt). Three things every tick must now respect:
  · VERDICTS come from the mean paired delta and its 95% CI on the MEMORY row, NOT from
    a win/loss tally. "k of n wins" is a sign test: 3/4 fires 31% of the time on a DEAD
    lever, 67% across three rungs. Quote a tally only as a descriptive aside.
  · SIZE BEFORE FLYING. Observed paired SD at b24 n256: steady ~0.33-0.48 deg, err ~0.3,
    stable ~0.4-0.9 pp, ALTITUDE ~0.04-0.08 m. n=4 resolves ~0.6 deg on steady and
    ~0.1 m on altitude. A steady null at n=4 is INDETERMINATE, never a refutation.
  · ARM A's real result: the label scale measurably COSTS altitude at s=8 (+0.22 m, CI
    excludes 0) and stability at s=4 (+0.8 pp, CI excludes 0); steady unresolved.
    s=2 2/4, s=4 1/4, s=8 0/4 on the old tally — no rung "qualified", and that is not a
    refutation either.
THE QUEUE — scripts/post_arma_queue.sh (pid 93298, PPID 1, log
/private/tmp/post_arma_queue.log) replaced the bare 2x2 launcher (91240, killed 09:50).
It waits for arm A 12/12 + idle box, then runs IN ORDER, marker-gated, fails closed:
  1. 2x2 leak x label-scale FORCED ON s=2 (LS_STAR=2): 4 runs _l090_ls2, ~20 h. s=2 was
     FORCED, not selected — say so in every report. Lever name: "2x2 leak x label-scale
     (s=2 forced): does s=2 remove the leak's altitude cost". Read = the altitude
     INTERACTION on the MEMORY row, four columns, CI not tally. Chain log
     /private/tmp/leak_x_labelscale.log.
  2. ARM B true-delta label — HELD (11/09 10:30 EDT, D0 investigation): under
     --translation the delta label = pid_pwms − leaked_baseline (~0.694) while the mpcof
     teacher emits ~0.5 at level → every level step labelled "max descend". The queue
     SKIPS step 2 with a loud "HOLD" line unless
     experiments/labelscale_markers/LABEL_REBASE_LANDED.json exists (touched only by the
     label re-base deploy). The chain's own preflight refuses the same way. Queue was
     killed in its pure-wait phase and relaunched (new pid in the log). Do NOT create the
     sentinel by hand. Spec docs/multi_axis_programme_spec.md §0.9.
  3. WINDOW-K FRAMED runs 2..12 via scripts/queue_after_ab_chain.sh (skips its done
     steps), 11 runs ~50 h. Run 1 collapsed (72%/4.43 deg). Lever name: "window-k
     FRAMED ladder". Log /private/tmp/queue_after_ab.log.
  4. MULTI-AXIS programme: NO SCRIPT, NO SPEC. The queue STOPS after step 3 and says
     so; the box goes idle awaiting a written design.
ARM A COMPLETE 12/12 (12:26 EDT 11/09, all banked, chain exited). THE BOX IS IDLE BY
DESIGN (Luiz, Priority 0): the post-arm-A queue was STOPPED so nothing launches until
the D0 fix lands. D0 = DAgger training teachers hard-code hover 0.5 while the plant
hovers at √(m·g/4k)=0.694; probe says the label effect is immaterial (ratio 1.01) but
the fix is required (PID trainer saturates, arm B's delta label is void). Rust fix in
progress on branch hover-anchor-derived (worktree). NEXT: deploy controller wheel at
this idle window, smoke ONE, A/B 4 anchor seeds (--teacher-hover derived vs banked),
then re-arm the queue with derived ON. Tick line 2/3 while idle: "no run — box held
idle for the D0 fix (spec §0)".


QUEUE AS OF 08/09/2026 22:20 EDT (Luiz chose option b; supersedes the 20:30 block below).
1. IN FLIGHT: SL_C_b24n256_..._s31337002_win2 (window-k FRAMED k=2, run 1 of 12) under
   its ladder (pid 18075, PPID 1) — the queue SEQUENCER (queue_after_ab_chain.sh, 99439)
   was KILLED 21:58 EDT by request; the run + ladder continue and will bank the marker.
   Its GRID winner was 14.8% / 8.42 deg / 11.69 deg (below the gate) — the framed repair
   did not repair GRID; CONNECTIONS/MEMORY may recover. Window-k runs 2..12 are DEFERRED:
   relaunch = re-run scripts/queue_after_ab_chain.sh (marker-gated, skips done steps).
2. ARMED: scripts/launch_label_scale_when_idle.sh (pid 27801, PPID 1) waits for the box to
   go idle, then execs scripts/label_scale_arm_chain.sh — LABEL-SCALE ARM A, s in {2,4,8}
   with --delta-max 0.1/s (G held at 4), tags _ls2/_ls4/_ls8, seed-major rounds, 12 runs
   ~55 h, controls = the banked b24 n256 CRN runs. Lever name for ticks: "label-scale
   arm A (dead zone s x narrower, same gain)". Markers n/12 in sweepladder_markers; log
   /private/tmp/label_scale_arm.log. Step 0 smoke (pins + tiny phased_ga) runs first.
   DEPLOYED 08/09 22:05-22:20 EDT: wheel ram_controller-2026.212.37 installed (ABI 26),
   branch label-scale-and-legacy-fix MERGED (ca946474) + helper fix (970cd4d9). The
   in-flight run keeps its old .so and its already-imported modules — unaffected.
3. QUEUED behind arm A (Luiz 09/09 06:50 EDT): the 2x2 leak x label-scale — the ONE missing
   cell (leak 0.90, s=s*), 4 runs tagged _l090_ls{s*}, s* = arm A's best rung by paired
   steady wins (>=3/4 required, else the chain aborts; LS_STAR overrides). Launcher
   scripts/launch_leak_x_labelscale_when_ready.sh (pid 91240, PPID 1) waits for 12 _ls
   markers + idle box, then execs scripts/leak_x_labelscale_chain.sh. Lever name: "2x2
   leak x label-scale (does s* remove the leak's altitude cost)". Log
   /private/tmp/leak_x_labelscale.log. Read = the altitude INTERACTION, four columns.
4. THEN arm B --dagger-label-delta --obs-pwm (true-delta label), same controls.
LEAK-0.90 LADDER: COMPLETE, a TRADE (attitude 3-1 arm, altitude 0-4), NOT adopted — see the
20:30 block. Read every actuation arm in gain terms G = 2*dmax/(1-leak).

QUEUE AS OF 08/09/2026 20:30 EDT (supersedes the 06/09 block below, kept for provenance).
LEAK-0.90 LADDER COMPLETE 4/4 (banked 20:18 EDT 08/09). Paired MEMORY same-rule row, all
four columns (arm = --delta-leak 0.90, control = banked CRN b24 n256 at 0.95):
  seed      arm  stable/err/steady/alt          control                        d(hd)    d(alt)
  31337002  99.6 / 1.27 / 0.80 / 0.361 (.0932)  99.6 / 1.41 / 0.85 / 0.300 (.1029) -.0097  +.061
  31337003  99.0 / 1.67 / 1.08 / 0.531 (.1285)  99.0 / 1.65 / 1.35 / 0.351 (.1271) +.0014  +.180
  31337004  99.2 / 1.43 / 0.99 / 0.436 (.1093)  97.6 / 1.89 / 1.38 / 0.386 (.1615) -.0522  +.050
  31337005  99.6 / 1.51 / 0.95 / 0.463 (.1099)  99.6 / 1.58 / 1.11 / 0.349 (.1147) -.0048  +.114
  TALLY attitude (same-rule): arm 3 - 1 control. ALTITUDE: control 4 - 0 arm (+0.10 m mean,
  0.35 -> 0.45 m). VERDICT: a TRADE, not a promotion — the arm buys ~0.1 deg err / ~0.2 deg
  steady with ~0.1 m of altitude hold. Read in GAIN terms: G = 2*dmax/(1-leak) = 2 vs 4,
  tau 10 vs 20 ms — the accumulator bleeds the collective correction twice as fast. Also
  4/4: the arm's MEMORY row == its CONNECTIONS row (MEMORY improved nothing under 0.90).
  NOT adopted. Leak stays 0.95 in the recipe.
NOW RUNNING (queue_after_ab_chain.sh pid 99439, STEP 3): WINDOW-K FRAMED @ b24 n256, k in
{2,3,4} x seeds {2,3,4,5} = 12 runs (~55 h), tags _win2/_win3/_win4, flags --conn-policy
framed1 --output-full-window --input-window-k K --frame-stride 10 --conn-mutation-scope
window; k=1 control = the banked b24 n256 runs. Lever name: "window-k FRAMED ladder".
Markers n/12 in experiments/sweepladder_markers. Log /private/tmp/queue_after_ab.log.
STAGED, NOT DEPLOYED (memory project_live_dagger_label_dead_zone): the DAgger label fix
branch `label-scale-and-legacy-fix` (262574a7; wheel built in /Users/lacg/wnn-labelfix/
wheels, ABI 26 additive, 196/196 tests). The live label is the teacher's ABSOLUTE pwm
floored to the 1/64 grid (dead zone +-0.0156 pwm; motors 1/3 labelled neutral ~2/3 of the
hold window). ARM A chain WRITTEN, not launched: scripts/label_scale_arm_chain.sh (s=2/4/8
with dmax 0.1/s, G held at 4). DEPLOY ORDER that needs no idle window: install the WHEEL
first (old Python + new wheel is safe and bit-identical; new Python + old wheel is NOT),
then merge the Python. Whether to interrupt window-k for arm A is LUIZ'S CALL — pending.
ALTITUDE COLUMN RULE stands: four columns on every controller surface.

QUEUE AS OF 06/09/2026 08:40 EDT (supersedes the 04/09 block below, kept for
provenance). THE 04/09 QUEUE DRAINED at 08:10 EDT 06/09: translation A/B 6/6 (ON-only),
CRN re-fly of b24 (0.1029 — best altitude-regimen row on BOTH scales), leak revisit 2/2.
BANKED READS: b32 n256 replicates at 5 CRN seeds (gate-dist 0.1325±0.0191, same-rule
0.1220±0.0149, err 1.62±0.15° on both scales). CRN at b24 s2 is worth -0.094 gate-dist /
-0.133 same-rule vs rotation, both scales AGREE (not a selection draw). The LEAK SCREEN IS
UNINTERPRETABLE: both arms CRN, control rotation, scorer effect >= the gap — the chain's
own "BETTER — promote" verdict must NOT be acted on. Within-era: 0.90 beats 0.80 by 0.077.
⚠️ NEW QUESTION (06/09, verified): the bits round-2 ordering may be a SCORER-ERA
ARTIFACT. Round 2 averaged seeds 2 (rotation) and 3 (CRN) per width. CRN-era-only
MEMORY-row (same-rule) means at n=256 — CURVE COMPLETE 07/09 01:55 EDT (3/3 markers):
  b24 98.95% / 1.63° / 1.17° / 0.346 m  same-rule 0.1266  (n=4, SD 0.0253, s2 .1029 s3 .1271 s4 .1615 s5 .1147)
  b28 99.00% / 1.69° / 1.27° / 0.314 m  same-rule 0.1295  (n=2, SD 0.0090)
  b32 99.24% / 1.62° / 1.09° / 0.317 m  same-rule 0.1220  (n=5, SD 0.0149, s2 .1122 s3 .1278 s4 .1241 s5 .1036 s6 .1424)
VERDICT: NO WIDTH SEPARATES. The PAIRED same-seed b24-vs-b32 tally over the 4 shared seeds
is 2-2 (b24 wins s2/s3, b32 wins s4/s5) — a dead tie by the paired-majority standard, which
is the standard here. Mean gap 0.0046 = under a third of b32's SD and a fifth of b24's.
The ordering flipped TWICE in one day as seeds landed (b24 led at n=2, b32 at n=3, tie at
n=4) — that is what an n<=5 read of a 0.005 effect does. Round 2's "b32 interior optimum"
is DEAD; nothing replaces it on attitude. DECIDE ON DEPLOYABILITY, not on hd.
NEVER write an ordering as a bare inequality; write it in words with 'lower hd = better'.
DEPLOYABILITY IS A HARD CONSTRAINT (Luiz, 06/09 18:10 EDT): a published winner must
fit the H743's 2 MB internal flash as TRUE-only keys (docs/chip_selection.md, 'Recipe
constraint'). Measured: b24 n256 fits (1.2-1.5 MB), b32 n256 does NOT (4.0-5.1 MB, off-chip
2-2.5x). So on the bits curve b24 is the deployable width unless seeds 4+5 sink it.
  1. RUNNING scripts/crn_refly_chain.sh (pid 77643, launched 08:30 EDT) — the 0.95 LEAK
     CONTROL re-fly under CRN: SL_C_b32n64_..._g10_s31337002_crn, same ladder invocation
     as b24, ~2 h. It is the missing comparator that makes the leak screen readable.
     Lever: "leak control re-fly (CRN)". Log /private/tmp/crn_refly.log.
  2. ARMED scripts/crn_bits_curve_chain.sh (pid 86645, launched 08:38 EDT; waits for #1's
     box) — Luiz's "#1, #2": (a) b28 n256 s31337002 under CRN via crn_refly_chain.sh
     (SL_C_b28n256_..._s31337002_crn, ~5 h) — the missing cell of a 3-width x 2-seed CRN
     curve; then (b) b24 n256 seeds 31337004 and 31337005 via the ladder directly
     (SL_C_b24n256_..._s3133700{4,5}, no rotation control exists, ~4.7 h each) — balances
     b24 against b32's five seeds. Sequential, marker-gated, fails closed. Verdict prints
     CRN-era per-width means. Lever: "CRN bits curve". Log /private/tmp/crn_bits_curve.log.
     ETA: #1 ~10:30 EDT 06/09 → 2a ~15:30 → 2b ~20:15 → ~01:00 EDT 07/09; then the racing probe (~1.7 h).
  3. CONDITIONAL (Luiz: "#5 if leak survives"): when #1 lands, PAIR leak 0.90/0.80 (CRN)
     against the 0.95 CRN control on BOTH scales with all FOUR columns. If 0.90 still
     wins by more than the pool noise (~0.4°/2.5pp), a leak multi-seed ladder earns a
     slot; if not, L3's refutation is UPGRADED to "at both alphabets". NOT auto-queued —
     report and wait for the call.
  4. RACING — PROBE COMPLETE 07/09 03:42 EDT, 3/3 markers. RECOMMENDATION: DO NOT
     IMPLEMENT. The design was RIGHT about the rung and WRONG about the premise.
     EXACTNESS PASSED: identical=True, max|dreward|=0.000000 — cutting at a fold
     boundary and resuming from exported cells reproduces straight-through bit-for-bit,
     no Rust change needed, exactly as derived.
     PREDICTIVITY FAILED at BOTH stages. Spearman(rank after fold f, rank after fold 5),
     60 candidates, keep top third:
       CONNECTIONS  f1 +0.236 (10/20)  f2 +0.248 (11/20)  f3 +0.215 (9/20)  f4 -0.006 (5/20)
       GRID         f1 -0.082 ( 5/20)  f2 +0.187 ( 9/20)  f3 +0.089 (6/20)  f4 +0.124 (7/20)
     rho ~0.2 means an early fold explains ~4% of the final ordering; GRID's fold-1 rho is
     NEGATIVE. Keeping the top third retains 5-11 of the true top-20 (chance is ~6.7).
     regret 0 at cuts 1-3 is NOT reassurance — the survivors happen to include the winner
     at a rank correlation that cannot be relied on — and at cut 4, the MOST-informed cut,
     the true best is LOST at both stages (regret 0.0945 / 0.1341). Racing this rung would
     discard candidates on noise to save ~40-50% of training. CLOSED unless a different
     rung is proposed (the DAgger ROUND inside a fold is the only untested one).
     Markers experiments/racing_markers/PROBE_{smoke,stage3_s31337002,stage0_s31337002}.json.
  5. THEN: mutation-step A/B, rate 1/32 (one tap per neuron) vs the current 0.1 per tap
     x 32 taps (P(untouched)=3%: every child rewires every neuron). Unblocked now that
     the scorer effect is measured.
  ALTITUDE COLUMN RULE re-affirmed 06/09 (see ALTITUDE IS NOT OPTIONAL above).

QUEUE AS OF 04/09/2026 21:30 EDT (item 1 rewritten 21:30 — OFF arms dropped; supersedes the FOUR-chain block below, kept for
provenance). POWER OUTAGE ~07:14 EDT 04/09 killed every process; everything was
relaunched 08:50 EDT with PPID=1 (dashboard from CARGO_TARGET_DIR → worker rayon 13
→ mem sampler + watchdog → translation_ab_chain.sh + leak_revisit_chain.sh; cron
re-armed as da2eb7c7). /private/tmp logs were wiped by the reboot, so chain logs
start at 12:50Z. BITS ROUND 2 IS DONE (sentinel BITS_ROUND2_DONE.json, 11:03Z,
eleven minutes before the outage): winner b=32 n=256 γ=1, mean hd 0.1191; the
seed-3 curve is FLAT (0.125-0.135 across b24-b32) and b32's seed-3 point is the
only rotation-era one, so "b32 interior optimum" rests on seed 2 — say so.
  1. scripts/translation_ab_chain.sh — ON-ONLY since 04/09 21:25 EDT (Luiz: "bank
     run 2, drop the OFF arms, keep ON"). THE OFF ARMS WERE DROPPED after ONE
     reference point: knowing what the altitude regimen costs attitude changes no
     lever (the axis is mandatory), the A/B is a 4-flag bundle that cannot split
     plant cost from feature cost anyway, and the recoverable gap (~0.3°) is the
     smaller part of the ~0.9° to MPCOF. The remaining budget flies the ON seeds
     31337003..31337006, which ARE the paired replication the b32 n256 record
     (hd 0.1129, n=1) needs. Chain relaunched via scripts/translation_ab_on_handoff.sh
     (killed the old loop in the marker window, patched a TAB_ARMS hook in, relaunched
     — the ~2-min race-window ON s3 launch was preempted and re-flown from scratch).
     TOTAL = 6 markers (ON×5 + OFF s31337002), 2/6 banked. ~5.9 h/run → 4 × 5.9 h
     → A/B ~05/09 21:00 EDT; then the b24 CRN re-fly (~5.9 h → ~06/09 03:00); then
     the leak revisit (2 × ~2.5 h → ~06/09 08:00). A run crossing 5 h is EXPECTED.
     THE SEED-31337002 PAIR (banked 04/09, n=1, 4-flag bundle: OFF = 5 features, no z
     plant — an OFF win reads "the plant AND/OR the 3 vertical features cost attitude"):
        stage            ON (8 feat, z plant)          OFF (5 feat, no z)        gap ON−OFF
        GRID  multiseed  97.0±2.3 / 1.73±0.37 / 1.27  99.0±0.9 / 1.66±0.26 / 0.97   +0.07° err
        CONN  multiseed  97.6±1.2 / 1.65±0.25 / 0.98  99.8±0.4 / 1.29±0.08 / 0.64   +0.36° err, +0.34° steady
        MEM   multiseed  99.8±0.4 / 1.58±0.16 / 1.14  99.4±0.5 / 1.31±0.12 / 0.66   +0.27° err, +0.48° steady
        HEADLINE (val)   97.6 / 1.64 / 0.98  hd 0.1442 (7th)   99.8 / 1.33 / 0.91  hd 0.0949 (1st)
     alt: ON 0.371 m (WNN emits collective); OFF — (no z axis, NOT 0.000). The
     regimen costs ~0.3° err and ~0.5° steady at this seed — inside the ~0.4° pool
     noise on err, n=1, a DIRECTION. OFF at hd 0.0949 is an ATTITUDE-ONLY number:
     it beats PID (0.1241) and edges MPC (0.0958) on the attitude-only scale, but it
     is NOT comparable to the altitude-regimen rows and is NOT a record claim.
     Lever name for ticks: "translation A/B (ON replication, CRN, b32 n256 γ1)";
     markers n/6. Log /private/tmp/translation_ab.log · handoff log
     /private/tmp/translation_ab_handoff.log · markers experiments/translationab_markers/.
     OPEN (Luiz's call, NOT queued): a third arm — translation ON, vertical features
     OFF (legal: phased_ga refuses features without the plant, not the reverse) —
     would split plant cost from feature cost at seed 31337002 (~6 h). Skipped
     unless the gap is judged worth a lever.
  1b. scripts/crn_refly_chain.sh (QUEUED 04/09, Luiz; re-gated 21:24 EDT on the
     5 ON TAB markers, TAB_ARMS=on) — waits on them, then flies b24 n256 γ1 seed 31337002 under CRN via the ladder
     script (SL_TAG_SUFFIX=_crn → marker SL_C_b24n256_..._s31337002_crn.json),
     ~5 h. CRN IS THE FIX, NOT AN ARM (Luiz: "we are not going back") — this is
     the paired MEASUREMENT of what it changed: same shape, same seed, only the
     scorer differs; control = the rotation-era marker (hd 0.1972). b32 was
     DROPPED 14:30 EDT: the A/B's ON arm at seed 31337002 is BYTE-IDENTICAL to
     SL_C_b32n256_..._g10_s31337002 (same FEAT/weights/gate/γ and the same
     train/test/val seeds 3072558954/2504449327/1029590071), so
     TAB_on_b32n256_..._s31337002 (CRN) IS the b32 re-fly — pair it against
     hd 0.1129 (99.8/1.59/1.13). READ (04/09): its MEMORY winner came in at
     99.8±0.4% / 1.58±0.16° / 1.14±0.09° — bit-for-bit the rotation number (the
     winner was already at the ceiling); headline differs only via stage-select
     (CONNECTIONS#2, hd 0.1442). But the final POPULATION (8 genomes × 5 report
     seeds) held out at 98.8%/1.65° under CRN vs 95.9%/1.96° under rotation —
     the search converged on a genuinely better pool, n=1. That is the CRN
     effect to look for at b24 (where the rotation winner was NOT at the
     ceiling). Verdict = the leaderboard rows + the population lines. Log
     /private/tmp/crn_refly.log. Lever: "CRN re-fly".
  2. scripts/leak_revisit_chain.sh — waits on the 5 ON TAB markers AND the b24 re-fly
     marker (re-gated 04/09 so the waiters cannot race), then delta_leak
     {0.90, 0.80} × 1 seed at b32 n64 vs the BANKED rotation-era SL_C_b32n64
     control (needs a CRN re-fly of the 0.95 control before it is read, +1 run).
  bits_round2_chain.sh and sweep_ladder_gamma.sh are FINISHED — not relaunched.
  Un-queued, Luiz's call: b24 s31337002 under CRN (the clean CRN-vs-rotation read,
  ~5 h) · the leak control re-fly · mutation-step A/B (rate 1/32).
THE QUEUE — FOUR chains (five processes), ONE controller at a time, ~90h to
drain (~06/09). Every gate below waits on MARKERS, never on a process, and every
wait is PURE: nothing here can preempt a live run. A marker is a CLAIM THE RUN
FINISHED, withheld on a watchdog kill (rc 143/137), on a crash, and on a clean
exit with no MEMORY triple — so "chain gone, markers missing" means a run needs
a human, and each gate FAILS CLOSED there, leaving the box idle to be inspected
rather than stacking work on a crash.
  1. PID 3384  scripts/sweep_ladder_gamma.sh — STAGE C, the levels ladder at
     gamma=1. Phase 1 (the gamma A/B) is DONE and its gate fired. Phase 2 is
     b in {36,32} x n in {64,96,256}, NEURON-MAJOR. Log /private/tmp/sweep_ladder_gamma.log
  2. PID 50191 scripts/sweep_ladder_gamma2_supervisor.sh — waits for all six
     gamma=1 markers, then PATCHES an SL_FORCE_PHASE2_GAMMA hook into
     sweep_ladder_gamma.sh (safe only once nothing is executing that file — bash
     resumes at a byte offset) and relaunches it at gamma=2 for n in {64,96}.
     n=256 is deliberately out: the alphabet probe refuted it on footprint and
     gamma's whole claim is resolution at ZERO extra footprint.
     Log /private/tmp/sweep_ladder_gamma2.log
  3. PID 54524 scripts/bits_round2_chain.sh — BITS ROUND 2 AT THE WINNING
     ALPHABET (inserted 02/09 01:03Z; Luiz: option A). Gated on the four gamma=2
     markers. Then: picks (n*, gamma*) = the lowest-hd point among the ten
     stage-C ladder markers (SL_R2_NEURONS / SL_R2_GAMMA override; the table is
     logged); patches SL_SKIP_PHASE1 + SL_SWEEP_LABEL hooks into
     sweep_ladder_gamma.sh in the same exit window the gamma=2 supervisor uses;
     relaunches THAT script per seed so the recipe is never copied: b in
     {24,28,32,36,40} x seed 31337002 (the banked b32/b36 points at (n*,gamma*)
     are reused, never re-flown), cull top-3 / within 1.25x on hd, then seed
     31337003 on the survivors. ~6 new runs, ~23h at n*<=96. Writes
     experiments/sweepladder_markers/BITS_ROUND2_DONE.json {bits,neurons,gamma,
     means,survivors} ONLY if every survivor carries every seed. Tags are SL_C_*
     like the ladder's; the marker's "sweep":"bits-round2" is the provenance.
     ⚠️ A running sweep_ladder_gamma.sh whose .out tag has s31337003 or b in
     {24,28,40} IS round 2 — name the lever "bits round 2", not "levels ladder".
     ⚠️ If n*=256 the chain logs a warning: gamma=2 was never flown there and each
     run is ~4.5x the cost (~100h total) — SL_R2_NEURONS=96 is the override.
     Log /private/tmp/bits_round2.log
  4. PID 54525 scripts/translation_ab_chain.sh — the TRANSLATION A/B, RE-GATED
     02/09: waits on the gamma=2 markers AND the round-2 sentinel, then flies at
     the SENTINEL'S (b*, n*, gamma*) — no longer the hardcoded b32 n64 gamma=1 —
     2 arms x 5 seeds, seed-major, after PREFLIGHTING the OFF flag set against
     phased_ga's guards on the idle box. TAB_BITS/TAB_NEURONS/TAB_GAMMA override.
     Log /private/tmp/translation_ab.log
  5. PID 54526 scripts/leak_revisit_chain.sh — gated on the 10 TAB markers at
     ANY shape (glob; the old gate hardcoded b32n64 and would have waited
     forever), then delta_leak {0.90,0.80} x 1 seed at b32 n64 vs the banked
     SL_C_b32n64 control (leak 0.95). Log /private/tmp/leak_revisit.log
ETA: gamma=1 ladder ~02/09 07:00 EDT -> gamma=2 ~02/09 22:00 -> round 2 ~04/09
-> A/B ~05/09 late -> leak ~06/09.

⚠️ THE TRANSLATION A/B IS NOT A ONE-FLAG A/B AND CANNOT BE. phased_ga.py:3049
refuses --obs-collective-cmd/--obs-alt-err/--obs-vz without --translation, because
with no z axis those three channels are constant zeros — three wasted features and
a silently different address space. The arms therefore differ by a FOUR-FLAG
BUNDLE and the OFF arm is a 5-feature controller against the ON arm's 8. An OFF
win reads as "the plant AND/OR those three features cost attitude". Quote that
caveat with the numbers, always.
⚠️ ALTITUDE HAS NEVER BEEN IN THE OBJECTIVE. Every ladder and sweep run uses
--reward-lambda-alt 0 and alt RANK weight 0.0. "Altitude regimen" means the PLANT
integrates vertical translation and the OBSERVATION carries 3 vertical features —
never that anything optimized for altitude.

THE LEADERBOARD IS THE BAR — docs/controller_gate_distance_leaderboard.md,
regenerated by scripts/gate_distance_leaderboard.py (do NOT hand-edit). It ranks
ALL 174 markers with a headline held-out on one scale. USE IT BEFORE CALLING
ANYTHING A RECORD: on 01/09 the ladder's hd 0.4034 was called a programme best
and is 38th, because the chain's own STATE table lists only that chain's runs.
Gate-distance, the scale sweep_ladder_gamma.sh ranks on:
    hd = 0.5556*(err/8.0) + 0.4444*min(K*-log2(stable), 20.0),  K = log0.5/log0.70
    ALTITUDE ROWS SINCE 21/10/2026 (Luiz): the leaderboard adds an alt term —
    hd = 0.4445*(err/8.0) + 0.3555*min(K*-log2(stable), 20.0) + 0.20*(alt/1.0 m)
    (ALT_W/ALT_BAR_M in gate_distance_leaderboard.py; attitude-only rows keep the line
    above). Quote the LEADERBOARD's hd in PAIR tables. A chain's own log still prints
    the old two-term hd: don't mix the two. The GA fitness still has alt=0.0 (CTRL-19 open).
hd 1.0 is ON the gate (stable>=0.70 AND err<=8.0°). It is the GATE's geometry, not
a neutral summary — stable enters through a log, so points near 70% are worth far
more than the same pp down at 30%. RANK on hd; TEST the triple.

⚠️ EVERY CLASSICAL CONTROLLER STILL BEATS EVERY WNN RUN. Same 5 test seeds,
disturbance L4C, airframe cf21_brushless, from experiments/l4teach_markers/
baselines_L4C_cf21bl.json (scripts/compute_baselines.py, n=5 seeds each):
    ctrl    stable         err      steady    alt m      hd
    MPCOF   100.0%   0.70±0.01°     0.01°     0.076   0.0483
    LQI     100.0%   0.89±0.06°     0.44°     0.076   0.0621
    LQR     100.0%   1.05±0.08°     0.59°     0.076   0.0726
    MPC     100.0%   1.38±0.17°     1.04°     0.076   0.0958
    PID     100.0%   1.79±0.36°     1.03°     0.076   0.1241
All five hold 100% stable. The BEST WNN anywhere in the altitude regimen is
GWS_C10noJM_s31337005 at hd 0.1578 (97.4%/1.80/1.25); the ladder's best is b=32
n=64 at 0.2240. So the ranking is MPCOF < LQI < LQR < MPC < PID < every WNN —
the weakest classical is still ahead of the strongest weightless run, and PID is
the one to quote because it is the WEAKEST classical, not a hard bar.
⚠️ hd IS NOT AN ALTITUDE METRIC, AND NOT A STEADY ONE. It is stable and err
ONLY — two of the four reported columns. Ranking the altitude regimen on hd
ignores the column the regimen is named after. RANK on hd; TEST all four.
⚠️ TRANSLATION DOES NOT COST EVERY CONTROLLER EQUALLY, so never extrapolate one
to the others. Measured 01/09 by re-deriving the table with --translation:
    MPCOF +1%   PID +0%   LQI +10%   LQR +12%   MPC +27%
PID and MPCOF barely move; MPC loses more than a quarter of its accuracy. An
earlier note here reasoned "PID transfers exactly, so the rest probably do" —
that was wrong for three of the five, which is why the flag exists now.
⚠️ ALT DOES NOT SEPARATE THE CLASSICALS: all five sit at 0.076±0.041 m, identical
to 3dp, because the attitude controller never touches collective — the outer loop
flies it, so that number is the outer loop's, not the controller's. The WNN DOES
emit collective (--obs-collective-cmd, 4 motor channels), so its alt (best ladder
point 0.515 m) is a harder task than the classicals' 0.076 m. Do NOT read
"6.8x worse on altitude" as like-for-like.
Always compare ESTIMATOR-FED (teacher + Mahony on the same noisy IMU);
PID[oracle] is informational only. Both tables are banked:
experiments/l4teach_markers/baselines_L4C_cf21bl.json (attitude-only) and
..._translation.json (the altitude regimen, the one that matches every WNN run
since 17/08). A baselines file with no `translation` key predates 01/09 and is
attitude-only.

TOP OF THE ALTITUDE RECORD (from the leaderboard, regenerated 02/09):
  0.1129  99.8%/1.59/1.13  SL_C_b32n256  (1st) ← the levels ladder's 64 lvl/motor point
  0.1578  97.4%/1.80/1.25  GWS_C10noJM_s31337005     · 0.1717  98.0%/2.11/1.59  GWS_S16noJM_s31337005
  0.1736  97.2%/1.99/1.68  GWS_E50S50_s31337005      · 0.1921  97.0%/2.22/2.06  GWS_C10noJM_s31337002
  0.2078  94.2%/1.92/1.48  SL_C_b36n256              · 0.2240  95.4%/2.38/1.89  SL_C_b32n64
⚠️ SL_C_b32n256 IS THE FIRST WNN RUN TO BEAT A CLASSICAL — hd 0.1129 vs PID's
0.1241 (99.8%/1.59°/1.13° vs PID 100.0%/1.79°/1.03°): it wins err by 0.20° and
concedes 0.2pp stable and 0.10° steady, so it is a GATE-DISTANCE win, not a sweep.
It is n=1, inside the 90.8-98.0% seed band, and NEEDS ITS PAIRED REPLICATE before
it is a claim. MPCOF/LQI/LQR/MPC all remain ahead.
The gated weight sweep put NINE runs inside the gate five weeks before the ladder
did; the ladder is RECOVERING the historical alphabet, not passing it.

100% STABLE IS AN ATTITUDE-ONLY RESULT. 32 markers reach it, every one
attitude-only; the altitude ceiling over 86 markers is 98.0%. It is NOT the state
layer — 27 of the 32 are sn=0 — and NOT the teacher: lqi, lqr, mpc and mpcof all
reach it. The regime is the only clean separator, and no run has ever toggled only
that flag, which is exactly what chain 3 is for. State neurons and altitude have
NEVER been flown together (sn>0 & altitude = 0 markers): what a state layer would
do UNDER altitude is untested, not refuted — LOW PRIORITY (Luiz, 01/09).

THE LEVELS RESULT — output_neurons = num_motors x levels_per_motor, so n=32 on
this quad is 8 levels/motor, HALF the historical config every pre-sweep cohort
used. Doubling the alphabet is the first lever in this programme to move the
triple the same direction twice:
  b=36   8 lvl (n=32) 66.6%/5.94/6.53 hd 0.9190 · 16 lvl 87.0%/3.31/3.08 hd 0.4034
       · 24 lvl (n=96) 93.8%/2.38/1.63 hd 0.2450                      monotone, no knee
  b=32   8 lvl (n=32) 57.2%/6.45/5.99 hd 1.1440 · 16 lvl 95.4%/2.38/1.89 hd 0.2240
THE WIDTH ORDERING INVERTED. b=36 beat b=32 across the whole b-sweep; at 16
levels/motor b=32 wins by nearly as much the other way. The b=36 knee was measured
at 8 levels/motor and does NOT survive the alphabet change — as the mechanism note
predicted, steady is set by the OUTPUT alphabet, not the input lens.
WATCH: at b=36 n=96 the GRID ALONE reached 88.0±1.7%, better than the b=36 n=64
run's fully-searched 87.0% headline. If the grid keeps closing on the searched
result as the alphabet widens, the connectivity search is buying less each step.

THE GAMMA ARM IS REFUTED — 4 of 4 measured pairs, verdict 02/09/2026.
gamma=1.0 is --delta-gamma's default (identity, NO shaping); gamma=2.0 concentrates
resolution near zero at ZERO extra footprint, which is why it was worth a full arm.
Paired against its own gamma=1 control at the same shape and seed (31337002),
on the ladder's gate-distance scale:
    shape              gamma=1   gamma=2    delta      winner
    b=36 n= 32  ( 8lvl)  0.9190   1.5147   +0.5958    gamma=1
    b=32 n= 32  ( 8lvl)  1.1440   0.9976   -0.1463    gamma=2
    b=36 n= 64  (16lvl)  0.4034   0.9792   +0.5758    gamma=1
    b=32 n= 64  (16lvl)  0.2240   0.6067   +0.3828    gamma=1
    PAIRED MAJORITY: gamma=1 3 - 1 gamma=2.
THE MECHANISM IS DEAD, NOT MERELY BEHIND. The arm's whole claim was that finer
resolution near zero SUBSTITUTES for spending neurons. b=32 is the one width that
preferred gamma=2 — and it is the width that REVERSES hardest once the alphabet
doubles (-0.1463 at 8 lvl becomes +0.3828 at 16 lvl). So gamma=2's single win was
an artifact of the alphabet-starved regime, where nothing was inside the gate and
any change looked like progress. Phase 1's tiebreak picked gamma=1 for the right
answer by the wrong route; it is now the right answer for a measured reason.
⚠️ n=1 PER PAIR, inside the 90.8-98.0% seed band: this is a DIRECTION, not a
significance claim. It is enough to stop spending on the axis, NOT enough to write
"gamma shaping does not work" in a paper without replication.
⚠️ gamma < 1 has NO motivation — it coarsens exactly where the limit cycle lives.
The mechanism note argued gamma > 1; that is what lost. Do not "try the other side".
STOPPING RULE (Luiz's call, 02/09): the two n=96 pairs FINISH so the factorial is
complete — stopping a pre-registered 2x3 at 3-1 because the interim looks decided
is optional stopping, and a hole at the widest alphabet is exactly what a reviewer
asks about. ~5h of a ~90h queue. NOTHING FURTHER on gamma after that: a new gamma
experiment needs a NEW mechanism argument, not a re-run.
  b=36 n=96 must beat gamma=1's 0.2450 · b=32 n=96 must beat 0.3899.
⚠️ `_g20_` means 20 GENERATIONS in an SL_A tag and GAMMA 2.0 in an SL_C tag.

SEED SPREAD IS WIDER THAN ANY EFFECT MEASURED. One fixed recipe (GWS_S16noJM)
spans 90.8-98.0% stable across five base seeds. An n=1 point sits inside that band,
so a "new best" needs the PAIRED SAME-SEED comparator, never the leaderboard top.

DURING-SEARCH IS ANTI-PREDICTIVE. b=36 was WORST at gen 1 (43.0%) and best held out
(66.6%); b=36 gamma=2 led from the grid and finished 11.4pp of stable behind. The
HELD-OUT GRID is noise too. Fitness VALUES are NOT comparable across arms (zscore
vs desirability are different scales) — compare the held-out triple, never `best=`.
MEMORY USUALLY BUYS NOTHING — rejected by stage-select at 7 of 8 ladder widths, and
at b=36 n=32 its multiseed line is BIT-IDENTICAL to CONNECTIONS.
BUDGET CAPS IN THE HEADER LIE. `400c` is a CAP the run never approaches, and
--skip-stages can prune the stage entirely — the gated wsweep's "400c" never ran a
connections generation. Only the `STAGE n (...) done: gen G/T` lines say what ran.
TWO RUNS CARRY A CONTAMINATED WALL CLOCK: b=40 GATE and b=40 DESIR span a SIGSTOP
pause (~1h17m, 30/08). Exclude both from any cost-vs-width analysis.
BANKED (do NOT re-derive): gated wsweep COMPLETE — S16noJM won (94.1/2.35/2.01,
n=5, paired majority, NOT significance); no PID win. The b=48 budget confound is
DEAD (4x the generations returned a bit-identical headline).
PREEMPT IS HARD (memory feedback_sigterm_does_not_preempt_phased_ga): phased_ga
HANDLES SIGTERM and does not exit. Supervisors match `-m wnn.control.phased_ga`
(catching the /usr/bin/time wrapper, which re-parents to PID 1) and escalate
SIGTERM -> 60s -> SIGKILL, failing closed. wait_no_controller is a PURE WAIT and
never escalates. A supervisor silent for many minutes is usually a blocked WAIT,
not a dead one: check `ps` for it AND for what it waits on.
CRN FITNESS LANDED 03/09 21:05 EDT (commit 5c3e7e61, Luiz: option c — land now,
stop nothing). DIAGNOSIS: since the 30/05 K-fold ROTATION each generation's
offspring were scored on the NEXT pool while elites kept the score of the pool
they were born on (the 23/02 fix re-evaluates only at STAGE boundaries). One
100-episode score carries ~0.4°/~2.5pp of pool-to-pool noise for the SAME genome
— the size of the between-genome spread — so `best=` sat at (=) for whole stages
(178 stages measured: CONNECTIONS improved 30% of gens, MEMORY 23%) while the
population's HELD-OUT moved 50pp (grid winner 100%/1.55° in-search → 43% held-out).
FIX: `--score-crn` DEFAULT ON — every genome scored on ALL 5 pools every
generation (mean, `combine_pool_scores`), no rotation, SAME training seeds for
everyone. Fitness is now deterministic per genome, so cached elite scores are
honest. SEARCH ONLY: the held-out TEST evaluators are untouched (fold 0, same
protocol as every marker + the baselines file). Cost: ~10% on training stages,
~5x on the score-only MEMORY stage (15 min → ~75 min).
⚠️ CODE-ERA BOUNDARY: every run LAUNCHED after 03/09 21:05 EDT is CRN; b32 seed
31337003 (launched 16:49) and ALL seed-31337002 points are ROTATION-era. The
.out's startup line prints `fitness_pools=CRN(...)` or `rotation(...)` — read it,
never assume. Round 2's seed-3 b28/b24 are CRN; the paired b32-vs-b28 comparison
therefore mixes scorers on the SEARCH (the held-out protocol is identical, so the
triples remain comparable — it is the search quality that differs, which is the
intervention). The translation A/B is self-contained (both arms CRN). The LEAK
REVISIT compares to the BANKED SL_C_b32n64 control (rotation-era): its 0.95
control must be RE-FLOWN under CRN for a like-for-like (+1 run, ~2h) — not yet
queued. Test: tests/controller_score_crn.py. Memory: project_crn_fitness_landed.
CRN READOUTS SO FAR (seed 31337003 CRN vs seed 31337002 rotation — confounded by
SEED, not a clean A/B): b24 hd 0.1972 → 0.1271 (10th → 3rd of the archive),
b28 0.1378 → 0.1349; the CRN grid winner held out at 97.6% (b28) / 94.6% (b24)
vs 84.8% / 90.6% rotation-era. Direction is right, size unknown until one shape is
re-flown at the SAME seed under CRN.
NEXT LEVER (parked until CRN is measured): CONNECTIONS mutation is a JUMP, not a
step — rate 0.1 per tap × 32 taps ⇒ P(neuron untouched)=0.9^32=3%, every child
rewires every neuron. A/B rate 1/32 (one tap per neuron) once CRN has a paired read.
OPEN — THE BITS AXIS HAS NO REPLICATION (found 01/09, Luiz). Round 1 of the bits
sweep (34 SL_A markers) is ONE seed, 31337002, at n=32 = 8 levels/motor — an
alphabet-starved regime: every width but b=36 sits OUTSIDE the gate (hd 0.92 at
b36, 1.14 at b32, 1.51 at b34 — the b34 dip between its neighbours IS the n=1
noise). Round 2 (cull top-6 + seed 31337003) NEVER RAN; the levels ladder took
the top-2 widths informally but ALSO at one seed. The pre-registered relaunch
(scripts/ladder_relaunch_supervisor.sh) is DEAD — a second seed at 8 lvl would
replicate a ranking the levels result already inverted. RETHOUGHT round 2 =
a bits re-sweep AT THE WINNING ALPHABET: b in {24,28,32,36,40} at (n*, gamma*)
once the gamma=1 ladder names n* and the gamma=2 arm names gamma*, TWO seeds
from the start (31337002 reuses the banked b32/b36 points; 31337003 new),
widths-major so a stall leaves the whole curve at low res, cull top-3 / 1.25x
after the first seed. SCHEDULED as queue item 3 (Luiz, 01/09: option A — after
gamma=2, before the translation A/B, which now flies at round 2's winner). The b32-vs-b36 ordering is claimed ONLY if the paired
same-seed comparison agrees 2/2.
OPEN, NEVER FLOWN (0 markers each), behind the queue:
  · STAGE 2 = HORIZONTAL translation (--xy-offset, --obs-pos-err-xy, --obs-vel-xy,
    --fit-weight-pos RADIAL). A 4-flag bundle (phased_ga.py:3070 refuses the
    features without --translation AND --xy-offset>0). PREREQUISITE: audit the
    trainer — stage 1 hard-asserted on DAgger lacking a translation/collective
    teacher (memory project_stage1_trainer_gap); whether the teacher can command
    LATERAL is unverified.
  · WINDOW k-LADDER (stage C of sweep_ladder_chain.sh:42-45): k=1 min1 control,
    k>=2 framed1, gated on mean headline steady, 2 seeds. --input-window-k already
    DEFAULTS to 4 and no ladder run passes it — the pool is 4 frames everywhere;
    what is unswept is the SAMPLING policy (spread vs framed1). k=1 -> k>=2 moves
    pool AND policy together: pre-register it as a bundle.
  · STAGE D pipeline A/B: grid->GA-NEURONS->MEMORY vs grid->GA-CONNECTIVITY->
    MEMORY at (b*, n*, k*), 4 runs. Distinct from the translation A/B.
  · stages B-D under the winning aggregation; re-score 9 alt arms; rerun banked
    sweeps; make --fit-aggregation REQUIRED.
  · RACING / SUCCESSIVE HALVING (Luiz 03/09: add): train once, score every
    offspring on a few episodes, keep the top third, spend the full 100 only on
    contenders. Attacks the 2,400 s/gen directly — 50 full scorings per gen is
    the cost, not the optimiser.
  · OFFLINE CONNECTIVITY (Luiz 03/09: add): the trainer is supervised (DAgger vs
    a teacher), so "does this 32-tap tuple separate the teacher's actions?" is
    measurable from the collected dataset in seconds, no rollout — feature
    selection instead of black-box search. Bigger design; discuss first.
  · LEAVE-ONE-NEURON-OUT targeted mutation — NOT adopted (Luiz 03/09): it
    re-rolls only the weak neurons and never explores the neighbourhood of the
    good ones; pure exploitation of the weak slots. Would need a paired
    exploration term before it is an arm.
LOW PRIORITY (Luiz, 01/09): sn>0 x altitude (sn>0 IS well flown, attitude-only;
only the CONJUNCTION is unflown — chain 3 tests the stronger regime hypothesis);
UNSW/CICIDS MULTICLASS -> a later paper, results not worth chasing now.
Installed: ram_accelerator 12 / ram_controller 26, facades 12 / 26 — all four
agree, nothing staged.

IDS: worker PID 4994, PPID=1, ABI-12 wheel, rayon 13. ~2603 completed / 1 running /
~130 queued / 0 failed / 409 cancelled. Worker is FIFO min-id.
⚠️ THE DASHBOARD BINARY: launch ONLY from $CARGO_TARGET_DIR
(/Volumes/20260401-WDBlack-SN850X-2TB/cargo-target/release/wnn-dashboard, cwd
dashboard/). dashboard/target/release/ froze on 03/07 and predates the stale-reaper
fix; launching it requeued LIVE flows and cost 5899. The stale copy is renamed
.STALE-jul03-do-not-run. Memory: reference_dashboard_launch_cargo_target.
DIAGNOSTIC TELL for that bug: `running=0` while the worker log writes MARKER_TRAIN
lines AND a `queued` flow has a seconds-old heartbeat — BOTH halves, since
GET /api/flows returns only a PAGE and can show running=0 innocently. Check:
`select id from flows where status='queued' and last_heartbeat > datetime('now','-3 minutes');`
— MUST be empty.
THE ADDRESS FIX (29/08, memory project_bits_above_64_or_fold): bits > 64 used to
OR-FOLD connection slots i and i+64 onto one address bit; ram_core now names wide
tuples by a splitmix64 hash, <= 64 bits is IDENTITY. All reruns are queued.
BANKED: general AC/CE claim DEAD (6/18 pairs); CE20 beats production +0.951pp on
unswt-16b ONLY; unswr-quad SATURATED; cicids cell COMPLETE and NULL
(docs/ids_results.md §12). IDSZ COMPLETE · SP100 DEAD control · multiclass
baselines COMPLETE (UNSW temporal bar 0.52).
ESCALATE if the worker process count is 0 while flows are queued, or if any flow
moves to `failed`.

BLOCKED BY LUIZ, do not start: Vivado/EC2 work; buying hardware; the FPGA
flow_2747_best_fpr run.

ONLY add lines beyond the six if:
(a) a NEW controller marker landed — quote every stage's held-out block (stable%/err°/steady°, plus alt where the run prints it), name the arm's alt RANK weight + λ_alt + seed, mark the headline stage, and when both arms of a seed exist print the PAIR table.
(b) an escalation — chain dead before its markers complete, rc!=0, >1 controller running, avail below 4 GiB, a run past 5 h, any "weight_alt > 0 but ... is None", IDS worker down while flows are queued, or any IDSX/MCS flow failed.
(c) the box went IDLE — say so and name the unstarted pending items.
Otherwise stop after the six lines.


---

APPENDIX A — the pre-15/12 tick instructions, verbatim (worked examples, marker templates, gen-line history).
Moved out of the tick card 15/12/2026 so a tick reads ~40 lines instead of ~150. Consult on demand only.


Controller status tick. Check directly with Bash (do NOT spawn a subagent — a handful of files).

⚠️ SAY "RUN", NEVER "CELL". "cell" means a RAM memory cell in this project.

DISCOVER the live lever rather than assuming one — a previous cron went stale by hardcoding a finished arm. Do NOT hardcode chain names:

  TZ=America/New_York date "+%d/%m/%Y %H:%M:%S %Z"
  cd /Users/lacg/wnn
  pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" | wc -l   # LOGICAL runs — count the CHILD ONLY.
  # ⚠️ THE BRACKET IS LOAD-BEARING (11/09/2026). pgrep -f matches ANY command line containing the
  # literal — including THIS tick's own shell while it sleeps 4 s, and any long-running Bash
  # tool call that quotes the pattern. Every chain preflight uses the same pgrep as its idle
  # gate, so a monitoring command holding the literal in argv makes a chain ABORT "box not
  # idle" and the queue fail closed. That is exactly how the D0 A/B aborted at 14:38 EDT 11/09.
  # Write every monitoring pattern with a bracketed last character so it never matches itself.
  # Do NOT use the broad "-m wnn.control.phased_ga" here: it also matches the /usr/bin/time wrapper,
  # so ONE healthy run reports 2 and trips the ">1 controller running" escalation every tick. The broad
  # pattern belongs in the supervisors' kill/wait (the wrapper must not be invisible to a kill), not here.
  ps -axo pid,command | grep -E "scripts/.*(chain|driver|study|probe|handoff|supervisor|wide|queue)" | grep -v grep   # (grep -v grep drops this line's own shell; pgrep patterns above need the bracket)
  # No trailing \.sh — the supervisors are probe_handoff_supervisor.sh and sweep_ladder_probe_wide.sh,
  # neither of which ends in chain/driver/study/probe/handoff + ".sh". Anchoring on .sh hid BOTH of them
  # and made a healthy handoff look like a dead one.
  ls -dt experiments/*_markers | head -3 | while read d; do echo "$d: $(ls "$d" | wc -l)"; done
  NEW=$(ls -t logs/controller/*/*.out 2>/dev/null | head -1); echo "$NEW"; grep -aE "Gen [0-9]|GRID WINNER" "$NEW" | tail -1
  grep -ac "weight_alt > 0 but" "$NEW"      # MUST be 0 — escalate if not
  grep -cE "SIGKILL controller|SIGTERM graceful PAUSE" logs/controller/mem_watchdog.log
  vm_stat  # avail = (free+inactive+speculative+purgeable)*16384/1073741824
  sqlite3 "file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro" "select sum(status='completed'), sum(status='running'), sum(status='queued') from flows;"
  pgrep -f "wnn.ram.experiments.worker" | wc -l
  sqlite3 "file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro" "select substr(name,1,instr(name||'-','-')-1) pfx,status,count(*) from flows where status in ('queued','running') group by pfx,status;"

Output EXACTLY these SIX lines and nothing else. The STAGE gets its OWN line — standing requirement (Luiz, 16/08); do NOT collapse it into line 2:

[ctl DD/MM/YYYY HH:MM:SS EDT]  lever <name> · markers <n>/<total>
  run R/T  <tag>  (what this point tests, one clause)
  <STAGE> gen G/TOTAL  <X>s/gen  elapsed <T>  patience <used>/<max>
  elite: fit <best> · stable <S>% · err <E>° · steady <D>° · alt <A>m (best so far, during-search)
  gen:   stable <S>% · err <E>° · steady <D>° · alt <A>m (this gen's leader, during-search)
  box: <k> controller · watchdog <n> kills · avail <G> GiB · IDS <done>/<run>/<queued>

PATIENCE ON THE STAGE LINE (added 31/08/2026, Luiz). Read it off the gen line's
`(patience P/M, check every Cg)` and print it as `patience P/M`. It is USED/MAX, not
remaining — verified in generic_ga.py, where `_gens_left = (M - P) * C`, so `patience 1/5`
with `check every 2g` means one failed check spent, four left, ~8 generations before the
stage early-stops. P can be FRACTIONAL under --magnitude-aware-patience (e.g. `2.5/5`);
print it verbatim, do not round. Before the first GA gen line there is no counter yet —
print `patience —`. Do NOT confuse this with the controller's own magnitude-aware tracker,
whose display counts DOWN.

TWO GENOMES, TWO LINES. The .out gen line carries both blocks split by `|`:
  best=1.8737 (=), stable=55.00%, err=13.89°, steady=17.17°, alt=1.230m | gen: stable=0.00%, err=26.38°, steady=30.48°, alt=0.407m
· `elite:` = the INCUMBENT, fields BEFORE the `|` (five fields incl. fit).
· `gen:` = THIS GENERATION'S leader, fields AFTER the `|` (four fields, never five — it has no fitness of its own).
· They are DIFFERENT GENOMES on any `(=)` generation. Metrics are frozen per genome; if the blocks disagree that is two genomes, not one re-measured. Do NOT re-merge them.
· `(=)` does NOT mean idle — the fitness is a rank/z combine over the CURRENT pool, so it is not a fixed scale. Watching `gen:` regress is how population collapse shows before `elite:` moves.
· NEITHER is published. Stage-select ranks the union of the top-3 of EVERY stage on the val seeds.
GEN-LINE SEMANTICS CHANGED 20/09/2026 (commit on generic_ga.py; runs LAUNCHED after ~19:00 EDT
20/09 print the new form, older .out files keep the old one — tell them apart by the label after `|`):
  best=-1.1817 (new), stable=99.20%, err=1.90°, steady=1.28°, alt=0.175m | offspring: stable=98.80%, err=1.99°, steady=1.28°, alt=0.102m
· First block = pool[0], rank 1 of THIS generation's pool under the current frame — the genome that
  is published if the stage ends now (`_holdout_report` scores final_population[0]). `best=` is its
  score in this frame. `(new)` = rank 1 changed IDENTITY since the previous gen; `(=)` = same genome.
· `offspring:` = the best genome GENERATED this generation (elites excluded) — "what the population
  is producing now". On a plateau it trails pool[0]; watching it regress is population collapse.
· Print the first block as `elite:` and the second as `offspring:` (was `gen:`). The tag `(=)` in the
  OLD format was a z-frame artifact (the frozen `best_fitness` is not comparable across generations):
  16/48 ABI-30 gens printed (=) while a different genome held rank 1. In the old format read the
  `gen:` block as pool[0] and ignore `(=)`.

ALTITUDE IS NOT OPTIONAL IN A TABLE (06/09/2026, Luiz: "WHY didn't we follow the rule
of showing stable, err, steady AND ALTITUDE on all results?").
Every altitude-regimen row prints FOUR columns: stable % · err ° · steady ° · alt m
(pos m too when the run carries it). This is a STANDING rule and I broke it twice in one
session — once printing `alt —` for the A/B's OFF arm (correct: no z plant), and once
DROPPING the column from the leak comparison while the marker carried it.
WHY IT MATTERS, measured: in the leak screen the 0.90 arm wins stable/err/steady and
LOSES altitude (0.626 m vs the control's 0.515 m). gate-dist cannot see alt, so the
truncated table read as a clean sweep when the run actually TRADES ~0.11 m of altitude
hold for its attitude gains. The column is where the trade lives.
· A run with NO z plant prints `alt —` plus the reason, never 0.000 and never omitted.
· RANK on gate-distance, REPORT all four. A table with three columns is not a report.

SAME-SEED COMPARISONS: COMPARE STAGES, NOT HEADLINES (05/09/2026, Luiz asked
"same seed, what's the difference?" of two rows 7 ranks apart).
hd ranks the HEADLINE, and the headline is whatever stage-select crowned — the union
rank of the top-3 of every stage on the VAL seeds. That is a draw, not a measurement.
WORKED CASE (seed 31337002, b32 n256, byte-identical recipes, only the scorer differs):
    run                  MEMORY multiseed held-out          headline stage   hd
    TAB_on s2 (CRN)      99.8±0.4 / 1.58±0.16 / 1.14±0.09   CONNECTIONS#2    0.1442 (9th)
    SL_C   s2 (rotation) 99.8±0.4 / 1.59±0.14 / 1.13±0.25   MEMORY#0         0.1129 (2nd)
Same jerk (0.0159), same mono_viol (7): the two searches converged on the SAME
controller. Seven ranks of hd is one val draw. The scorer's real effect is one stage
earlier — GRID held out at 97.0±2.3% / 1.73° under CRN vs 43.2±11.4% / 9.01° under
rotation (the rotation grid winner was a lucky-pool artifact).
RULE: whenever two runs share a seed and shape, print the PER-STAGE rows and name each
headline's stage-select genome. NEVER report a same-seed rank gap as a difference in
performance when the MEMORY rows agree — say "selection draw" and show both.

NEVER SECOND-GUESS THE HEADLINE WITH TEST SEEDS (08/10/2026, Luiz). Stage rows (`[test-seeds] <STAGE> MULTI-SEED`)
and the HEADLINE row are BOTH test-seed numbers; stage-select picked the headline on the VAL seeds
(`stage_select_candidates`, 'val ...'). Saying another stage's genome 'should have won' or calling the headline a
'selection draw' BECAUSE its report row is worse = selecting on the test seeds (the leak stage-select exists to
prevent). WORKED CASE _tw15 s2: NEURONS#2 val 99.2/1.30/0.64 (fit −0.847) beat NEURONS#0 val 99.2/1.33/0.68
(−0.675); on test seeds #2 = 96.4±3.4, #0 = 99.2±0.7. The published row is 96.4. Allowed reading: 'near-tied on
val, split ~3 pp on report = val→report noise at n=1'. Never substitute the stage row for the headline.

NEW-MARKER FORMAT (05/09/2026, Luiz: "the new marker is difficult to find").
A banked marker is the POINT of the programme — it must not read as a run-on
sentence appended to a tick. When a marker lands, print the six lines, then a
BLANK LINE, then:

  >>> NEW MARKER n/T — <tag>   (banked HH:MM EDT, rc R, DDDDD s)

followed by TWO fenced tables, never prose (BOTH STICKS, Luiz 09/10/2026):
  1. STAGE-SELECT + TEST table — the two sticks side by side, each labelled:
       VAL    = the run's 5 val seeds — the RANKING stick stage-select used on the 9 candidates (top-3 of
                every stage). They DIFFER PER RUN (derived from the run seed): read them from the .out line
                "'val' = mean over 5 disjoint val seeds A..B" and print the range in the table header. Source: marker `stage_select_candidates` ('val' fields + fit).
       TEST = the 5 test seeds 99990101-05: fresh held-out, the PUBLISHED stick. Source: marker
                `held_stage_multiseed` (each stage's pool[0]) and the .out line
                `[test-seeds] HEADLINE-<GENOME> MULTI-SEED` (the headline, mean±SD).
     One row per candidate, ALL 9, ordered by val fit (lower = better), columns:
       candidate | VAL stable % · err ° · steady ° · alt m · fit | TEST stable % · err ° · steady ° · alt m
     TEST cells exist only for each stage's pool[0] (= STAGE#0) and the HEADLINE; print — elsewhere.
     Mark `<- HEADLINE`; mark duplicates `(= NEURONS#0)` (MEMORY#0 often IS NEURONS#0).
     The val column is why the headline won; the report column is what it costs on fresh seeds.
     NEVER compare a val number to a report number, never re-pick on report (see the rule above).
     Template (_tw15 s2; its val seeds were 1029590071-75):
       candidate   VAL stable err   steady alt    fit     | TEST stable  err        steady     alt
       NEURONS#2       99.2   1.30  0.64   0.164  -0.847  |   96.4±3.4  1.73±0.44  1.18±0.58  0.224±0.054  <- HEADLINE
       NEURONS#0       99.2   1.33  0.68   0.155  -0.675  |   99.2±0.7  1.45±0.24  0.87±0.10  0.196±0.037
       MEMORY#0        99.2   1.33  0.68   0.155  -0.675  |   (= NEURONS#0)
       GRID#2          98.4   1.38  0.76   0.148  -0.259  |   —
       ...
  2. The PAIR / REPLICATION table (and the per-seed LADDER table for `_tw` markers): one row per
     comparable run, columns: VAL headline stable % · err ° | TEST headline stable % · err ° ·
     steady ° · alt m · hd · rank, with a one-clause note per row. The TEST row is the published
     result; the VAL pair is the headline's own selection score (from that run's
     `stage_select_candidates` `<- HEADLINE` entry). hd/rank are TEST-stick.
Then at most two sentences of reading, and the commit hash. Column alignment is
the requirement — a reader must be able to scan down one metric.
ALWAYS carry the caveat the study needs (the A/B's 4-flag bundle; the 90.8-98.0%
seed band; n=1 is a direction). NEVER call a row a record without checking the
leaderboard rank.

MISSING VALUES — never invent one, never print 0.000 for "not measured" (a zero altitude reads as perfect altitude hold). Use an em dash.
· No `| gen:` block → `gen: — (pre-b872ba57 run)`.
· Before the first GA gen line, read fit/stable/err/steady/alt off the GRID WINNER line and tag `elite:` `(grid winner, during-search)`; that line prints the fitness FUNCTION but no VALUE → `fit —`, and `gen: —`.
If NO chain and NO controller are running, say so plainly on lines 2-3 and name what is pending.
