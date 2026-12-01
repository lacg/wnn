#!/usr/bin/env bash
# IDS-88 deploy waiter, option B of docs/ids88_gwide_prereg.md §9 (NOT ARMED by the draft; Luiz arms it).
#
# Runs strictly AFTER the IDS-87 waiter (scripts/ids87_deploy_waiter.sh, branch ids87-graft-transfer):
#   (a) waits for 'DONE' in logs/ids/ids87_deploy.log (IDS-87 merged + worker restarted); a '!!' line
#       there stops this waiter too (IDS-87 failed: ids88-gwide sits on top of it and is not deployed alone);
#   (b) waits for worker IDLE exactly as IDS-87 does (no running/queued flow, no flow_runner, 2 polls 120 s apart);
#   (c) requires CHECK 1 PASS (logs/ids/ids88/pool_hash_check.txt) and the graft suites on the branch;
#   (d) fast-forwards the main tree's branch to ids88-gwide (ids88-gwide is based on ids87-graft-transfer,
#       so after IDS-87's merge this is the strata_v2wide whitelist + map file + scripts only);
#   (e) restarts the worker through scripts/worker_swap.py --auto-detect-running, verifies strata_v2wide
#       resolves on the main tree, validates the 3 IDS-88 "now" bodies (dry run, POSTS NOTHING), pushes.
# Never stops, pauses or reorders IDS work; never posts a flow. Log: logs/ids/ids88_deploy.log.
# Option A (no second restart): before the IDS-87 waiter fires, fast-forward ids87-graft-transfer to
# ids88-gwide (git -C <ids87 tree> merge --ff-only ids88-gwide) and do NOT arm this script.
set -u
R=/Users/lacg/wnn
WT=/Users/lacg/wnn/.claude/worktrees/ids88-gwide
BR=ids88-gwide
LOG=$R/logs/ids/ids88_deploy.log
LOG87=$R/logs/ids/ids87_deploy.log
DB=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db
PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python

say() { echo "$(date -u +%FT%TZ) IDS88D: $*" >> "$LOG"; }
fail() { say "!! $*"; exit 1; }
busy() {
	"$PY" - "$DB" <<'PYEOF'
import sqlite3, sys
con = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
print(con.execute("select count(*) from flows where status in ('running','queued')").fetchone()[0])
PYEOF
}
idle() { [ "$(busy)" = 0 ] && ! pgrep -f "wnn.ram.experiments.flow_runne[r]" >/dev/null; }

wait_ids87() {
	say "armed (pid $$): waits for IDS-87 DONE, then worker idle; then ff-merge $BR + worker restart; posts nothing"
	until grep -q "IDS87D: DONE" "$LOG87" 2>/dev/null; do
		grep -q "IDS87D: !!" "$LOG87" 2>/dev/null && fail "IDS-87 waiter failed (see $LOG87) — $BR not deployed"
		sleep 300
	done
	say "IDS-87 DONE seen"
}

wait_idle() {
	while true; do
		if idle; then sleep 120; idle && break; fi
		sleep 300
	done
	say "worker idle"
	[ -f "$R/.git/MERGE_HEAD" ] && fail "the main tree is mid-merge — not touching it"
	pgrep -f "wnn.ram.experiments.worke[r]" >/dev/null || fail "no worker process at idle — not deploying"
}

test_branch() {
	grep -q "^CHECK 1 (pool hashes): PASS" "$R/logs/ids/ids88/pool_hash_check.txt" 2>/dev/null \
		|| fail "CHECK 1 (logs/ids/ids88/pool_hash_check.txt) is not PASS — nothing merged"
	( cd "$WT" && PYTHONPATH=$WT/src:$WT nice -n 5 "$PY" -m pytest tests/test_ids_graft_unit.py tests/test_ids_graft_e2e.py tests/test_ids_graft_flag_off.py -q ) \
		> "$R/logs/ids/ids88/deploy_pytest.log" 2>&1 || fail "graft suites fail on $BR (logs/ids/ids88/deploy_pytest.log) — nothing merged"
	say "graft suites on $BR: $(tail -1 "$R/logs/ids/ids88/deploy_pytest.log")"
}

merge_main() {
	idle || fail "a flow appeared during the tests — not merging (re-arm)"
	MAINBR=$(git -C "$R" rev-parse --abbrev-ref HEAD)
	git -C "$R" merge --ff-only "$BR" >/dev/null 2>&1 || git -C "$R" merge --no-edit "$BR" >/dev/null 2>&1 \
		|| { git -C "$R" merge --abort >/dev/null 2>&1; fail "merging $BR into $MAINBR failed — aborted, worker untouched"; }
	say "merged $BR into $MAINBR: $(git -C "$R" log --oneline -1 | cut -c1-100)"
}

restart_worker() {
	OLD=$(pgrep -f "wnn.ram.experiments.worke[r]" | head -1)
	( cd "$R" && "$PY" scripts/worker_swap.py --auto-detect-running --db "$DB" ) >> "$R/logs/ids/ids88/deploy_worker_swap.log" 2>&1 \
		|| fail "worker_swap.py failed (logs/ids/ids88/deploy_worker_swap.log) — CHECK THE WORKER NOW"
	sleep 15
	NEW=$(pgrep -f "wnn.ram.experiments.worke[r]" | head -1)
	[ -n "$NEW" ] && [ "$NEW" != "$OLD" ] || fail "no new worker after the swap (old $OLD, new ${NEW:-none}) — CHECK THE WORKER NOW"
	say "worker restarted: PID $OLD -> $NEW"
}

verify_and_push() {
	( cd "$R" && PYTHONPATH=$R/src "$PY" -c "from wnn.ram.experiments.graft_settings import STRATA_MAPS as M; assert 'strata_v2wide' in M" ) \
		|| fail "main tree does not resolve strata_v2wide after the merge"
	( cd "$R" && PYTHONPATH=$R/src:$R "$PY" scripts/ids88_queue_gwide_flows.py --quiet ) > "$R/logs/ids/ids88/deploy_body_validation.txt" 2>&1 \
		|| fail "IDS-88 body validation failed on the main tree (logs/ids/ids88/deploy_body_validation.txt)"
	say "IDS-88 bodies: $(tail -1 "$R/logs/ids/ids88/deploy_body_validation.txt")"
	git -C "$R" push -q origin "$MAINBR" "$BR" >/dev/null 2>&1 && say "pushed $MAINBR and $BR" || say "WARNING: push failed (merge is local)"
	say "DONE — strata_v2wide live on worker $NEW; NO flow posted (Luiz freezes the prereg, then posts)"
}

wait_ids87
wait_idle
test_branch
merge_main
restart_worker
verify_and_push
