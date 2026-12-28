#!/bin/bash
# CTRL-170 (docs/ctrl170_prereg.md section 38): the attitude columns of R3's TEST reads, by repeating the stored flights (scoring/level_attitude.py for the hold,
# path_attitude.py for the figure-8; they refuse a flight whose position numbers moved). One at a time while the reads run, three once they are done. It looks
# again every minute, so CTRL-196's TEST reads get their columns too.       Stop: touch logs/controller/ctrl170/test_reads/stop_attitude
#   (nohup scripts/ctrl170_test_attitude.sh > /dev/null 2>&1 < /dev/null &)       scripts/ctrl170_test_attitude.sh one FILE     one file
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); W=/Volumes/20260401-WDBlack-SN850X-2TB; SITE=$W/wnn7/site118_path
C=/Users/lacg/wnn/logs/controller; L=$C/ctrl170/test_reads; mkdir -p "$L"
export PYTHONPATH=$SITE:$REPO/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap RAYON_NUM_THREADS=1
shopt -s nullglob
kind() { case $1 in *__track_all*) echo path ;; *) echo level ;; esac; }
column_file() { echo "$(dirname "$1")/$(kind "$1")_attitude/$(basename "$1")"; }
one() {
	local k; k=$(kind "$1"); [ -e "$L/stop_attitude" ] && return 0
	(cd /tmp && nice -n 15 "$W/wnn/venv/bin/python" -m "wnn.control_bench.scoring.${k}_attitude" "$1" 2>&1) | grep -E "^\[$k-attitude\]|^${k}_attitude|Error"
	[ -e "$(column_file "$1")" ] || { echo "$1" >> "$L/refused_attitude"; echo "REFUSED $1"; }
}
[ "${1:-}" = one ] && { shift; one "$@"; exit; }
exec >> "$L/attitude.out" 2>&1
echo "[test-attitude] started $(date '+%d/%m/%Y %H:%M:%S %Z')"
missing() {   # in the order of the reads
	local f
	for f in "$C"/ctrl196/data/test/*.yaml "$C"/ctrl187/data/test/*r3bp*.yaml "$C"/ctrl191/data/test/*r3ba*.yaml "$C"/ctrl190/data/test/*r3bt*.yaml \
		"$C"/ctrl194/data/test/*r3bh*.yaml "$C"/ctrl1{87,91,90,94}/data/test/*r3q*.yaml; do
		[ -e "$(column_file "$f")" ] || grep -qxF "$f" "$L/refused_attitude" 2> /dev/null || echo "$f"
	done
}
while [ ! -e "$L/stop_attitude" ]; do
	n=1; [ -e "$L/reads_done" ] && n=3
	todo=$(missing | head -n $n)
	[ -n "$todo" ] && xargs -P $n -L 1 "$REPO/scripts/ctrl170_test_attitude.sh" one <<< "$todo" || sleep 60
done
echo "[test-attitude] stopped $(date '+%d/%m/%Y %H:%M:%S %Z')"
