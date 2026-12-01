#!/usr/bin/env bash
# IDS-87 deploy waiter (Luiz 01/12: B1-a + B2-a approved; code lands ONLY at a worker-idle point).
#
# The worker spawns one flow_runner subprocess per flow from the MAIN-TREE editable install, so a
# main-tree edit would reach the next IDS-86 flow mid-cohort. This waiter never stops, pauses or
# reorders IDS work:
#   (a) waits until the worker is IDLE: no 'running' and no 'queued' flow in the DB and no flow_runner
#       process, on two polls 120 s apart (the IDS-86 queue drained);
#   (b) requires FULL: PASS from the detached IDS-86 full regression, re-runs the graft test suites on the branch, then merges ids87-graft-transfer into the main
#       tree's current branch;
#   (c) restarts the worker through scripts/worker_swap.py --auto-detect-running (no running flow ->
#       immediate clean stop + relaunch with the old worker's WNN_*/RAYON_* env; nothing to requeue)
#       so the long-lived scheduler loads the new KNOWN_PARAMS / graft settings;
#   (d) verifies the new worker is alive and the main tree resolves ids_graft_fine_step_w, validates
#       the 9 IDS-87 bodies (dry run — POSTS NOTHING), pushes.
# Every step is a line in logs/ids/ids87_deploy.log; any failure is a '!!' line and stops the waiter.
# If the merge fails, nothing is restarted (the worker keeps the old code). It never posts a flow.
set -u
R=/Users/lacg/wnn
WT=/Users/lacg/wnn/.claude/worktrees/ids87-graft
BR=ids87-graft-transfer
LOG=$R/logs/ids/ids87_deploy.log
DB=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db
PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python

say() { echo "$(date -u +%FT%TZ) IDS87D: $*" >> "$LOG"; }
fail() { say "!! $*"; exit 1; }
busy() {
	"$PY" - "$DB" <<'EOF'
import sqlite3, sys
con = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
n = con.execute("select count(*) from flows where status in ('running','queued')").fetchone()[0]
print(n)
EOF
}
idle() { [ "$(busy)" = 0 ] && ! pgrep -f "wnn.ram.experiments.flow_runne[r]" >/dev/null; }

wait_idle() {
	say "armed (pid $$): waits for worker idle (no running/queued flow, no flow_runner, 2 polls 120 s apart); then merge $BR + worker restart; posts nothing"
	while true; do
		if idle; then
			sleep 120
			idle && break
		fi
		sleep 300
	done
	say "worker idle (no running/queued flows)"
	[ -f "$R/.git/MERGE_HEAD" ] && fail "the main tree is mid-merge — not touching it"
	pgrep -f "wnn.ram.experiments.worke[r]" >/dev/null || fail "no worker process at idle — not deploying (worker down for another reason?)"
}

test_branch() {
	# IDS-86 must be unchanged by the new code: the detached full-procedure regression (flow 7645 re-run on the
	# branch vs its stored partials) has to have printed FULL: PASS (ids87_ids86_regression.py).
	grep -q "^FULL: PASS" "$R/logs/ids/ids87/ids86_regression_full_7645.txt" 2>/dev/null \
		|| fail "IDS-86 full regression (logs/ids/ids87/ids86_regression_full_7645.txt) is not FULL: PASS — nothing merged"
	say "IDS-86 full regression: $(grep '^FULL:' "$R/logs/ids/ids87/ids86_regression_full_7645.txt")"
	( cd "$WT"&& PYTHONPATH=$WT/src:$WT nice -n 5 "$PY" -m pytest tests/test_ids_graft_unit.py tests/test_ids_graft_e2e.py tests/test_ids_graft_flag_off.py -q ) \
		> "$R/logs/ids/ids87/deploy_pytest.log" 2>&1 || fail "graft test suites fail on $BR (logs/ids/ids87/deploy_pytest.log) — nothing merged"
	say "graft suites on $BR: $(tail -1 "$R/logs/ids/ids87/deploy_pytest.log")"
}

merge_main() {
	idle || fail "a flow appeared during the tests — not merging (re-arm the waiter)"
	MAINBR=$(git -C "$R" rev-parse --abbrev-ref HEAD)
	git -C "$R" merge --no-edit "$BR" >/dev/null 2>&1 || { git -C "$R" merge --abort >/dev/null 2>&1; fail "merging $BR into $MAINBR failed — aborted, worker untouched on the old code"; }
	say "merged $BR into $MAINBR: $(git -C "$R" log --oneline -1 | cut -c1-100)"
}

restart_worker() {
	OLD=$(pgrep -f "wnn.ram.experiments.worke[r]" | head -1)
	( cd "$R" && "$PY" scripts/worker_swap.py --auto-detect-running --db "$DB" ) >> "$R/logs/ids/ids87/deploy_worker_swap.log" 2>&1 \
		|| fail "worker_swap.py failed (logs/ids/ids87/deploy_worker_swap.log) — CHECK THE WORKER NOW"
	sleep 15
	NEW=$(pgrep -f "wnn.ram.experiments.worke[r]" | head -1)
	[ -n "$NEW" ] && [ "$NEW" != "$OLD" ] || fail "no new worker after the swap (old $OLD, new ${NEW:-none}) — CHECK THE WORKER NOW"
	say "worker restarted: PID $OLD -> $NEW"
}

verify_and_push() {
	( cd "$R" && PYTHONPATH=$R/src "$PY" -c "from wnn.ram.experiments.params import KNOWN_PARAMS as K; assert 'ids_graft_fine_step_w' in K" ) \
		|| fail "main tree does not resolve ids_graft_fine_step_w after the merge"
	( cd "$R" && PYTHONPATH=$R/src:$R "$PY" scripts/ids87_queue_graft_flows.py --quiet ) > "$R/logs/ids/ids87/deploy_body_validation.txt" 2>&1 \
		|| fail "IDS-87 body validation failed on the main tree (logs/ids/ids87/deploy_body_validation.txt)"
	say "IDS-87 bodies: $(tail -1 "$R/logs/ids/ids87/deploy_body_validation.txt")"
	git -C "$R" push -q origin "$MAINBR" "$BR" >/dev/null 2>&1 && say "pushed $MAINBR and $BR" || say "WARNING: push failed (merge is local)"
	say "DONE — IDS-87 graft code live on worker $NEW; NO flow posted (Luiz freezes the prereg, then posts)"
}

wait_idle
test_branch
merge_main
restart_worker
verify_and_push
