#!/bin/bash
# CTRL-172 GPU pilot: give Crazyflow's Mellinger at T = 15 s (one core, the longest lane) a second process.
# The running lane flies XM0 then XM1p; this flies XM1p beside it. The two must never write one record file, so the lane is
# paused (SIGSTOP) while it is still on its last XM0 unit and resumed when the helper has ended: it then finds XM1p on
# record and flies only what is missing (all of it, if the helper failed).
#   (nohup scripts/ctrl172_mellinger_split.sh <lane pid> >> <out>/lanes/helper.txt 2>&1 < /dev/null &)
set -u
LANE=$1
REPO=$(cd "$(dirname "$0")/.." && pwd)
V=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv-crazyflow/bin/python
OUT=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/crossflow_runs/ctrl172_gpu
REF=/Users/lacg/wnn/logs/controller/ctrl176
export PYTHONPATH=$REPO/src WNN_CTRL_PYTHON=$V RAYON_NUM_THREADS=1 ALLIN_DATA=$REF/allin TRACK_DATA=$REF/track
say() { echo "[mellinger helper] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
ps -o command= -p "$LANE" | grep -q -- "--controllers mellinger --tasks fig8_T15" || { say "FAIL: pid $LANE is not the T15 Mellinger lane"; exit 2; }
done_units() { grep -c '^wall_s' "$OUT/sealed/XM0__mellinger__fig8_T15.yaml" 2> /dev/null || true; }
[ "$(done_units)" -lt 30 ] || { say "FAIL: too late, the lane is about to reach XM1p"; exit 2; }
cd "$REPO" || exit 2
nice -n 10 "$V" -m wnn.control_bench.crossflow.score "$REPO/experiments/controller/ctrl172_crossflow.yaml" --controllers mellinger --tasks fig8_T15 --cells XM1p &
HELP=$!; trap 'kill -CONT $LANE 2> /dev/null' EXIT
say "helper $HELP started, lane $LANE"
paused=0
while kill -0 $HELP 2> /dev/null; do
	if [ $paused -eq 0 ] && [ "$(done_units)" -ge 34 ]; then kill -STOP "$LANE" && paused=1 && say "lane paused on its last XM0 unit"; fi
	sleep 5
done
wait $HELP; say "helper ended rc=$?; lane resumed"
