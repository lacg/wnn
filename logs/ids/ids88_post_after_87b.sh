#!/usr/bin/env bash
# IDS-86 fresh-seed controls + IDS-88 tuning flows poster (Luiz 01/12 ~22:00 EST: "freeze IDS-88 and set up that
# deploy and posting"). Runs AFTER the IDS-87b poster's DONE line (so FIFO order = IDS-87b, then these):
#   1. IDS-86 RA/RW controls on the completed fresh seeds (sources 7654, 7655) — scripts/ids86_queue_graft_flows.py --later
#   2. IDS-88 G-wide TUNING flows (sources 7591-7593) — scripts/ids88_queue_gwide_flows.py (prereg §7: tuning first)
# Fresh-seed IDS-88 flows are NOT posted here: they need check 2 (--arm G reproduction of 7654/7655) first.
# Every body is validated before any post; each posted flow must have exactly 1 experiment row; then PATCH queued.
set -u
R=/Users/lacg/wnn
P87=$R/logs/ids/ids87_post.log
LOG=$R/logs/ids/ids88_post.log
VENV=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv
DB="file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
fail() { say "!! REFUSED: $*"; exit 1; }

post_and_queue() {  # $1 = label, rest = command
	local label=$1; shift
	local out ids n
	out=$(cd "$R" && PYTHONPATH=$R/src "$VENV/bin/python" "$@" 2>&1) || fail "$label post failed: $(echo "$out" | tail -3)"
	echo "$out" | grep -E "^(OK|POSTED|[0-9]+ bodies)" >> "$LOG"
	ids=$(echo "$out" | awk '/^POSTED /{print $2}')
	[ -n "$ids" ] || fail "$label posted nothing"
	for fid in $ids; do
		n=$(sqlite3 "$DB" "select count(*) from experiments where flow_id=$fid")
		[ "$n" = 1 ] || fail "$label flow $fid has $n experiments (expected 1) — not queuing"
	done
	"$VENV/bin/python" - $ids <<'EOF' >> "$LOG" 2>&1 || fail "$label PATCH queued failed"
import json, ssl, sys, urllib.request
ctx = ssl._create_unverified_context()
for fid in sys.argv[1:]:
	req = urllib.request.Request(f"https://localhost:3000/api/flows/{fid}", data=json.dumps({"status": "queued"}).encode(),
		headers={"Content-Type": "application/json"}, method="PATCH")
	urllib.request.urlopen(req, context=ctx).read()
	print(f"queued {fid}")
EOF
	say "$label posted + queued: $(echo $ids)"
}

say "armed (pid $$): waits for the IDS-87b poster DONE, then IDS-86 fresh controls + IDS-88 tuning flows"
until grep -q "DONE — IDS-87b flows posted" "$P87" 2>/dev/null; do
	grep -q '!!' "$P87" 2>/dev/null && fail "the IDS-87b poster log has a '!!' line — not posting"
	sleep 120
done
say "IDS-87b poster DONE seen"
for f in 7654 7655; do
	[ "$(sqlite3 "$DB" "select status from flows where id=$f")" = completed ] || fail "source flow $f is not completed"
done
grep -q "strata_v2wide" "$R/src/wnn/ram/experiments/graft_settings.py" || fail "main tree has no strata_v2wide — deploy did not carry IDS-88"
grep -q "Status: \*\*FROZEN\*\*" "$R/docs/ids88_gwide_prereg.md" || fail "main-tree IDS-88 prereg is not FROZEN"
post_and_queue "IDS-86 fresh controls" scripts/ids86_queue_graft_flows.py --later --post --source 20424=7654 --source 20425=7655
post_and_queue "IDS-88 tuning" scripts/ids88_queue_gwide_flows.py --post --quiet
say "DONE — IDS-86 fresh controls + IDS-88 tuning flows queued; IDS-88 fresh-seed flows wait for check 2 (--arm G on 7654/7655)"
