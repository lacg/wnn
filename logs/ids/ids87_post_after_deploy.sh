#!/usr/bin/env bash
# IDS-87b poster (Luiz 01/12: "freeze IDS-87b ... and post it after the deploy").
# Waits for the IDS-87 deploy waiter's DONE line in logs/ids/ids87_deploy.log, then POSTs the 9 IDS-87b
# graft-only flows from the MAIN tree (validated before any post), PATCHes them to queued, and verifies each
# has exactly 1 experiment row (Rule 2). Any '!!' in the deploy log = refuse. Every step -> logs/ids/ids87_post.log.
set -u
R=/Users/lacg/wnn
DLOG=$R/logs/ids/ids87_deploy.log
PLOG=$R/logs/ids/ids87_post.log
VENV=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv
DB="file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"
say() { echo "$(date -u +%FT%TZ) $*" >> "$PLOG"; }
fail() { say "!! REFUSED: $*"; exit 1; }

say "armed (pid $$): waits for the IDS-87 deploy DONE line, then posts + queues the 9 IDS-87b flows"
until grep -q "DONE — IDS-87 graft code live" "$DLOG" 2>/dev/null; do
	grep -q '!!' "$DLOG" 2>/dev/null && fail "the deploy log has a '!!' line — not posting"
	sleep 120
done
say "deploy DONE seen"
grep -q "strata_t1" "$R/src/wnn/ram/experiments/graft_settings.py" || fail "main tree has no strata_t1 — deploy did not carry IDS-87b"
grep -q "Status: \*\*FROZEN\*\*" "$R/docs/ids87_unswt_graft_transfer_prereg.md" || fail "main-tree prereg is not FROZEN"
OUT=$(cd "$R" && PYTHONPATH=$R/src "$VENV/bin/python" scripts/ids87_queue_graft_flows.py --post --quiet 2>&1) || fail "post script failed: $(echo "$OUT" | tail -3)"
echo "$OUT" >> "$PLOG"
IDS=$(echo "$OUT" | awk '/^POSTED /{print $2}')
[ "$(echo "$IDS" | wc -w | tr -d ' ')" = 9 ] || fail "expected 9 POSTED flows, got: $IDS"
for fid in $IDS; do
	n=$(sqlite3 "$DB" "select count(*) from experiments where flow_id=$fid")
	[ "$n" = 1 ] || fail "flow $fid has $n experiments (expected 1) — not queuing anything"
done
"$VENV/bin/python" - $IDS <<'EOF' >> "$PLOG" 2>&1 || fail "PATCH queued failed"
import json, ssl, sys, urllib.request
ctx = ssl._create_unverified_context()
for fid in sys.argv[1:]:
	req = urllib.request.Request(f"https://localhost:3000/api/flows/{fid}", data=json.dumps({"status": "queued"}).encode(),
		headers={"Content-Type": "application/json"}, method="PATCH")
	urllib.request.urlopen(req, context=ctx).read()
	print(f"queued {fid}")
EOF
say "DONE — IDS-87b flows posted + queued: $(echo $IDS)"
