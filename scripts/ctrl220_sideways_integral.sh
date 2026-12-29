#!/bin/bash
# CTRL-220 (docs/ctrl220_sideways_integral_prereg.md): the tunings of the classical rows on the ordinary day, one after another, on the tuning drones only.
# Order: the old PID with the tilt correction (its integral alone), MPCOF, the tuned PID, the geometric controller. Reads no TEST, commits nothing.
# Starts when every PID in the arguments has ended. At most 2 processes fly, at nice 15.
#   scripts/detach_launch.py /dev/null REPO -- scripts/ctrl220_sideways_integral.sh PID...
#   ONLY="pidabp mpcof" in the environment flies those alone. Started again, it goes on after the last finished batch.
#   Stop before the next tuning: touch logs/controller/ctrl220/stop      Stop now: kill the script's process group.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site220_integral PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python L=$PWD/logs/controller/ctrl220
mkdir -p "$L"; exec >> "$L/driver.out" 2>&1
export PYTHONPATH=$SITE:$PWD/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap RAYON_NUM_THREADS=1
say() { echo "[ctrl220] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
mkdir "$L/lock" 2> /dev/null || { say "another launcher holds $L/lock, nothing flown"; exit 1; }
trap 'rmdir "$L/lock"' EXIT
QUEUE=${ONLY:-pidabp mpcof pid geometric}
say "armed, $QUEUE, after $*"
for p in "$@"; do while kill -0 "$p" 2> /dev/null; do sleep 20; done; done
n=0 want=0
for c in $QUEUE; do
	[ -e "$L/stop" ] && { say "stop file, $c not flown"; break; }
	want=$((want + 1)); say "$c starts"
	(cd /tmp && exec nice -n 15 "$PY" -u -m wnn.control_bench.fair.tune --controller "$c" --cell day --workers 2 --out "$L/tune_$c.yaml" 2>&1) | grep --line-buffered -v '^\[CTBR\]' > "$L/tune_$c.out"
	[ "${PIPESTATUS[0]}" -eq 0 ] && { n=$((n + 1)); say "$c tuned"; } || say "$c FAILED, see $L/tune_$c.out"
done
say "done, $n of $want tuned"
