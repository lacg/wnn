#!/bin/bash
# CTRL-196: the attitude columns of its VAL reads, by repeating the stored reads (scoring/path_attitude.py and level_attitude.py; they refuse a flight whose
# position numbers moved). Its own lane because the val lanes of ctrl192 / ctrl193 were running, on a file list without ctrl196, when this was armed.
# The 15 000 it memories go first. Ends when all 72 reads have their columns. Stop: touch logs/controller/ctrl196/stop_attitude
#   (nohup scripts/ctrl196_attitude.sh > /dev/null 2>&1 < /dev/null &)
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); W=/Volumes/20260401-WDBlack-SN850X-2TB; SITE=$W/wnn7/site118_path
L=/Users/lacg/wnn/logs/controller/ctrl196; V=$L/data/val; mkdir -p "$V"; exec >> "$L/attitude.out" 2>&1
export PYTHONPATH=$SITE:$REPO/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap RAYON_NUM_THREADS=2
shopt -s nullglob; have=()
one() {   # one READ KIND: fill the read's columns unless they are there or were refused
	local out; out=$V/$2_attitude/$(basename "$1")
	[ -e "$out" ] || grep -qxF "$1" "$L/refused_attitude" 2> /dev/null && return
	(cd /tmp && nice -n 15 "$W/wnn/venv/bin/python" -m "wnn.control_bench.scoring.$2_attitude" "$1" 2>&1) | grep -E "^\[$2-attitude\]|^$2_attitude|Error"
	[ -e "$out" ] || { echo "$1" >> "$L/refused_attitude"; echo "[ctrl196] REFUSED $1"; }
}
echo "[ctrl196] attitude armed $(date '+%d/%m/%Y %H:%M:%S %Z')"
while [ ! -e "$L/stop_attitude" ]; do
	for m in 15k final; do
		for f in "$V"/*_"${m}"__track_all*.yaml; do [ -e "$L/stop_attitude" ] || one "$f" path; done
		for f in "$V"/*_"${m}"__all*__10s__val.yaml; do [ -e "$L/stop_attitude" ] || one "$f" level; done
	done
	have=("$V"/path_attitude/*.yaml "$V"/level_attitude/*.yaml)
	[ ${#have[@]} -ge 72 ] && break
	sleep 60
done
echo "[ctrl196] attitude ended, ${#have[@]} of 72 $(date '+%d/%m/%Y %H:%M:%S %Z')"
