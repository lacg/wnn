#!/bin/bash
# CTRL-170: fly a teacher-free queue (about 20 min per run) BESIDE the paper set without holding it up. The paper driver
# (slots 1) starts no run while a teacher-free run is alive, so the queue starts only while the flying paper run is younger
# than MAXMIN minutes (a paper run takes about 140 min or more).
#   (nohup scripts/ctrl170_beside_paper.sh SPEC SITE MAXMIN LOG > /dev/null 2>&1 < /dev/null &)
# SPEC under experiments/controller; SITE = the unpacked controller wheel; LOG = the launcher + driver log.
# Stop before the next run: touch logs/controller/ctrl170/stop.
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); SPEC=$1 SITE=$2 MAXMIN=$3 LOG=$4; D=/Users/lacg/wnn/logs/controller/ctrl170
PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
say() { echo "[ctrl170 launcher] $* $(date '+%d/%m/%Y %H:%M:%S %Z')" >> "$LOG"; }
young_run() {   # exactly one phased_ga, elapsed [[H]H:]MM:SS below MAXMIN
	local p e; p=$(pgrep -f 'MacOS/Python -u -m wnn.control.phased_g[a]') || return 1
	[ "$(echo "$p" | wc -l)" -eq 1 ] || return 1
	e=$(ps -o etime= -p "$p" | tr -d ' ')
	[[ $e =~ ^(([0-9]+):)?([0-9]+):[0-9]+$ ]] && [ $((10#${BASH_REMATCH[2]:-0} * 60 + 10#${BASH_REMATCH[3]})) -lt "$MAXMIN" ]
}
cd "$REPO" || exit 2
say "armed: $SPEC"
until young_run; do [ -e "$D/stop" ] && { say "stopped"; exit 0; }; sleep 30; done
say "launching"
WNN_CTRL_SITE=$SITE PYTHONPATH=$SITE:$REPO/src nice -n 15 "$PY" -u -m wnn.control_bench.experiment "$SPEC" >> "$LOG" 2>&1
say "driver rc=$?"
