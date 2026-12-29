#!/bin/bash
# CTRL-215 (docs/ctrl215_classical_thrust_error.md): MPCOF tuned, PID + tilt correction and Geometric tuned on the standard TEST with R3-B's random hover thrust error. No training, no GPU, one process, nice 15.
#   scripts/ctrl215_classical_thrust_error.sh gates      every gate; each one that passes leaves a mark in ctrl215/gates, the first that fails stops
#   scripts/ctrl215_classical_thrust_error.sh read       the twelve reads, once; refused by the reader until every gate has passed
# Stop before the next one: touch /Users/lacg/wnn/logs/controller/ctrl215/stop
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); W=/Volumes/20260401-WDBlack-SN850X-2TB L=/Users/lacg/wnn/logs/controller/ctrl215
export WNN_CTRL_SITE=$W/wnn7/site215_hover_error CTRL215_DATA=$L ALLIN_POS_SENSOR=mocap RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 WNN_CONTROLLER_GPU_EVAL=0
export PYTHONPATH=$WNN_CTRL_SITE:$REPO/src
say() { echo "[ctrl215] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
run() { [ -e "$L/stop" ] && { say "stopped by request"; exit 0; }; (cd /tmp && exec nice -n 15 "$W/wnn/venv/bin/python" -m "$@" 2>&1) | grep --line-buffered -vE '^\[CTBR\]|^\[ctrl170-test'; return "${PIPESTATUS[0]}"; }
M=wnn.control_bench.mismatch
case ${1:-} in
gates)
	say "gates, from $REPO"
	for g in motors factors; do [ -e "$L/gates/$g" ] || run $M.classical_thrust_error $g || { say "GATE FAILED $g"; exit 2; }; done
	for t in hold 3.5 5.5 15; do for k in mpcofB88 pidabp fgeo; do
		[ -e "$L/gates/one_${k}_$t" ] || run $M.classical_thrust_error one --row $k --task $t || { say "GATE FAILED $k $t"; exit 2; }
	done; done
	for t in hold 3.5; do run $M.no_thrust_error --story ctrl187 --seed 3 --task $t --parity || { say "GATE FAILED: R3-B $t"; exit 2; }; done
	touch "$L/gates/r3b_unchanged"; say "all gates passed" ;;
read)
	[ -e "$L/gates/r3b_unchanged" ] || { say "R3-B's gate has not passed"; exit 2; }
	for t in hold 3.5 5.5 15; do for k in mpcofB88 pidabp fgeo; do
		[ -e "$L/reads/${k}__error__$t.yaml" ] || run $M.classical_thrust_error read --row $k --task $t || { say "FAILED $k $t"; exit 2; }
	done; done; say "reads done" ;;
*) echo "gates or read" >&2; exit 2 ;;
esac
