#!/bin/bash
# CTRL-170 n = 3 read of R3 (experiments/controller/ctrl170_n3.toml): waits for the DWC B2 trainer (PID argument) to end, then
# for a paper-set run younger than 15 min, so the four runs (~20 min each) fit inside it: the paper driver (slots 1)
# starts nothing while a teacher-free run is alive. Stop: touch logs/controller/ctrl170/stop.
#   (nohup scripts/ctrl170_n3.sh PID > logs/controller/ctrl170/n3_launcher.log 2>&1 < /dev/null &)
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); AFTER=$1; D=/Users/lacg/wnn/logs/controller/ctrl170
SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site118_main PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
say() { echo "[ctrl170 n3] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
fresh_run() {   # exactly one phased_ga, elapsed [MM:SS] below 15 min
	local p e; p=$(pgrep -f 'MacOS/Python -u -m wnn.control.phased_g[a]') || return 1
	[ "$(echo "$p" | wc -l)" -eq 1 ] || return 1
	e=$(ps -o etime= -p "$p" | tr -d ' '); [[ $e =~ ^([0-9]+):[0-9]+$ ]] && [ "$((10#${BASH_REMATCH[1]}))" -lt 15 ]
}
cd "$REPO" || exit 2
say "armed, after pid $AFTER"
while kill -0 "$AFTER" 2> /dev/null; do sleep 60; done
say "DWC trainer ended, waiting for a fresh paper run"
until fresh_run; do [ -e "$D/stop" ] && { say "stopped"; exit 0; }; sleep 30; done
say "launching"
WNN_CTRL_SITE=$SITE PYTHONPATH=$SITE:$REPO/src nice -n 15 "$PY" -u -m wnn.control_bench.experiment experiments/controller/ctrl170_n3.toml >> "$D/driver_n3.out" 2>&1
say "driver rc=$?"
