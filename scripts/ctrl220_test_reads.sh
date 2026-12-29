#!/bin/bash
# CTRL-220 (docs/ctrl220_sideways_integral_prereg.md, section 5): the one TEST read of each frozen version, with and without the sideways sum: hold and three figure-8s, 35 drones x 100 flights.
# Only for rows whose choice is frozen in section 8 of that document. A task that is read is not repeated.
#   scripts/detach_launch.py /dev/null REPO -- scripts/ctrl220_test_reads.sh mpcof pidabp      Stop before the next read: touch logs/controller/ctrl220/stop_reads
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site220_integral PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python L=$PWD/logs/controller/ctrl220
T=$L/data/test; mkdir -p "$T"; exec >> "$L/reads.out" 2>&1
say() { echo "[ctrl220-reads] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
export PYTHONPATH=$SITE:$PWD/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
for c in "$@"; do grep -q "^| \`$c\` |.*FROZEN" docs/ctrl220_sideways_integral_prereg.md || { say "$c is not frozen, nothing read"; exit 2; }; done
one() {   # ROW with|without TASK
	local n="${1}_$2" t=$3
	[ -e "$L/stop_reads" ] && return
	ls "$T/${n}__"*"$( [ "$t" = hold ] && echo __10s.yaml || echo "_T$t.yaml")" > /dev/null 2>&1 && return
	(cd /tmp && exec nice -n 15 "$PY" -m wnn.control_bench.ordinary_day.read --tuned "$L/tune_$1.yaml" --sum "$2" --name "$n" --task "$t" --out-dir "$T" 2>&1) | grep --line-buffered -v '^\[CTBR\]'
	[ "${PIPESTATUS[0]}" -eq 0 ] || say "FAILED $n $t"
}
say "reads of $*"
for c in "$@"; do for t in hold 3.5 5.5 15; do one "$c" with "$t" & one "$c" without "$t"; wait; done; say "$c read"; done
say "done"
