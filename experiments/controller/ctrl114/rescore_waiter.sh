#!/bin/bash
# CTRL-114 re-score waiter (Luiz 04/12/2026: "re-score: queued for the first free heavy-runner slot").
# Run from a FROZEN snapshot (git archive of the merge commit) with the unpacked ctrl114 controller wheel — nothing is
# installed, no live import is touched, the standard caches are never written (a NEW data dir). Launch detached:
#   nohup nice -n 10 bash <snap>/logs/controller/ctrl114/rescore_waiter.sh <base> > <base>/waiter.out 2>&1 &
# <base> holds snap/ (the snapshot), site/ (the unpacked wheel) and data/ (the new caches).
#
# Starts only when BOTH hold (re-checked before every controller, so it never stacks on a second heavy runner):
#   1. fewer than 2 heavy runners live: the IDS flow_runner + phased_ga runs (bracketed pgrep patterns, no self-match);
#   2. the WNN-10 ids57 gate is over: <wnn10>/gates/ids/summary.txt ends in DONE, or its launcher (PID 20730) is gone.
# Per controller: allin.py score (ALLIN_POS_SENSOR=mocap, ALLIN_DATA=<base>/data, CTRL84_SITE=<base>/site), then
# rescore_gate.py: every existing column must reproduce the standard cache EXACTLY, else a '!!' line and stop.
# Every step logs a 'C114R' line to the live runs.log (append only).
set -u
BASE="$1"
SNAP="$BASE/snap"
SITE="$BASE/site"
DATA="$BASE/data"
PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
RUNS_LOG=/Users/lacg/wnn/logs/controller/ctrl48/runs.log
IDS57_SUMMARY=/Volumes/20260401-WDBlack-SN850X-2TB/src/wnn/10/wheels/gates/ids/summary.txt
IDS57_PID=20730
# Order: the doc's plan (§5), row B LAST so a row-B probe mismatch cannot block the MLP rows.
ROWS=(l2bnmp_mocap_trl2_s1 l2bnmp_mocap_trl2_s2 l2bnmp_mocap_trl2_s3 l2bnmp_mocap_trl2_s4 l2bnmp_mocap_trl2_s5
	l2bnmp_mocap_s1 l2bnmp_mocap_s2 l2bnmp_mocap_s3 l2bnmp_mocap_s4 l2bnmp_mocap_s5
	mpcofA pid lqi
	mlptrc5_s1 mlptrc5_s2 mlptrc5_s3 mlptrc5_s4 mlptrc5_s5 mlptrc_s1
	mpcofB)

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) C114R $*" >> "$RUNS_LOG"; echo "$(date -u +%H:%M:%SZ) $*"; }

heavy() {
	local n=0
	pgrep -f '[w]nn[.]ram[.]experiments[.]flow_runner' > /dev/null && n=$((n + 1))
	# the real interpreter only (capital P: the /usr/bin/time wrapper's argv says 'python'), one per run
	n=$((n + $(pgrep -f '[P]ython -u -m wnn[.]control[.]phased_ga' | wc -l)))
	echo "$n"
}

ids57_over() {
	[ -f "$IDS57_SUMMARY" ] && [ "$(tail -n 1 "$IDS57_SUMMARY" | awk '{print $NF}')" = "DONE" ] && return 0
	kill -0 "$IDS57_PID" 2> /dev/null && return 1
	return 0
}

wait_slot() {
	local said=""
	while true; do
		local h; h=$(heavy)
		if ids57_over && [ "$h" -lt 2 ]; then
			return 0
		fi
		local why="heavy=$h ids57=$(ids57_over && echo over || echo pending)"
		if [ "$why" != "$said" ]; then
			log "WAIT $1: $why"
			said="$why"
		fi
		sleep 300
	done
}

mkdir -p "$DATA"
log "ARMED pid=$$ snap=$SNAP site=$SITE data=$DATA rows=${#ROWS[@]} (ABI $(PYTHONPATH="$SITE" "$PY" -c 'import ram_controller as c; print(c.ABI_VERSION)'))"
export ALLIN_POS_SENSOR=mocap ALLIN_DATA="$DATA" CTRL84_SITE="$SITE" CARGO_TARGET_DIR="$BASE/cargo-target"
for k in "${ROWS[@]}"; do
	wait_slot "$k"
	t0=$(date +%s)
	case "$k" in
		mpcof*|pid|lqi) export RAYON_NUM_THREADS=3 ;;
		*) export RAYON_NUM_THREADS=1 ;;
	esac
	out=$(nice -n 10 "$PY" "$SNAP/logs/controller/ctrl83/allin.py" score "$k" 2>&1)
	rc=$?
	line=$(echo "$out" | grep '^\[allin\]' | tail -n 1)
	if [ $rc -ne 0 ]; then
		log "!! $k score rc=$rc: $(echo "$out" | tail -n 3 | tr '\n' ' ' | cut -c1-600)"
		exit 2
	fi
	gate=$("$PY" "$SNAP/logs/controller/ctrl114/rescore_gate.py" "$k" "$DATA" 2>&1)
	grc=$?
	if [ $grc -ne 0 ]; then
		log "$gate"
		log "!! STOPPED at $k: identity gate failed (wheel or source skew); nothing after it was scored"
		exit 2
	fi
	log "$k $(( $(date +%s) - t0 ))s | $line | $gate"
done
log "DONE ${#ROWS[@]} rows -> $DATA (table: scripts/ctrl_seed_table.py overlays it via CTRL114_LIT_DATA)"
