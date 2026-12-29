#!/bin/bash
# CTRL-218 (docs/ctrl170_prereg.md section 48): CTRL-196's R3-B (128 start positions, both hints) with the nominal hover command in every flight and without the input that told it the command's error. Lane a = s1 then s3, b = s2.
# Each 15 000 it memory gets its TEST read (hold and figure-8) WITHOUT the hover thrust error as soon as it is saved, then its attitude columns, while the training may go on. No VAL read.
# Starts when every PID in the arguments has ended.
#   scripts/detach_launch.py /dev/null REPO -- scripts/ctrl218_nominal_hover.sh a PID...      Stop both lanes before their next run or read: touch logs/controller/ctrl218/stop
#   scripts/ctrl218_nominal_hover.sh read SEED hold|15|5.5|3.5                                one read and its attitude columns (what the lanes call)
# The driver is started as experiment.__main__ for the reason given in scripts/ctrl184_mass.sh. One log tag, so one driver lock, per lane; slots = 2 keeps
# at most two trainings on the machine.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
A=${1:-}; case $A in a) SEEDS="1 3" ;; b) SEEDS="2" ;; read) ;; *) echo "lane a or b, or read SEED TASK" >&2; exit 2 ;; esac
shift; SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site118_path PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
REG=ctrl218r3bo L=$PWD/logs/controller/ctrl218; D=$L/data/nominal T=$L/data/test; mkdir -p "$D" "$T"
export PYTHONPATH=$SITE:$PWD/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap
run() { (cd /tmp && RAYON_NUM_THREADS=1 exec nice -n 15 "$PY" -m "$@" 2>&1) | grep --line-buffered -vE '^\[CTBR\]|^\[ctrl170-test'; return "${PIPESTATUS[0]}"; }
if [ "$A" = read ]; then
	s=${1:?seed} t=${2:?task}; name=${REG}_s${s}_15k f=$T/${REG}_s${s}_15k__track_noerr+pos-mocap_fig8_T$t.yaml kind=path
	[ "$t" = hold ] && f=$T/${name}__noerr+pos-mocap__10s.yaml kind=level
	[ -e "$L/stop" ] && exit 0
	[ -e "$f" ] || run wnn.control_bench.mismatch.no_thrust_error_memory --arm r3b --seed "$s" --artifact "$D/ctrl170r3b_s${s}__it15000.npz" --name "$name" --task "$t" --out-dir "$T" \
		|| { echo "FAILED s$s $t"; exit 1; }
	[ -e "$T/${kind}_attitude/$(basename "$f")" ] || run "wnn.control_bench.scoring.${kind}_attitude" "$f" || { echo "NO ATTITUDE COLUMNS s$s $t"; exit 1; }
	exit 0
fi
exec >> "$L/driver_$A.out" 2>&1
say() { echo "[ctrl218] lane $A: $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
count() { ls "$@" 2> /dev/null | wc -l | tr -d ' '; }
say "armed, seeds $SEEDS, after $*"
for p in "$@"; do while kill -0 "$p" 2> /dev/null; do sleep 20; done; done
[ -e "$L/stop" ] && { say "stop file, nothing flown"; exit 0; }
nice -n 15 "$PY" -u -m wnn.control_bench.experiment.__main__ "experiments/controller/ctrl218_nominal_hover_$A.toml" & DRV=$!
n=0 want=0
for s in $SEEDS; do
	m=$D/ctrl170r3b_s${s}__it15000.npz want=$((want + 1))
	until [ -e "$m" ] || ! kill -0 $DRV 2> /dev/null; do sleep 20; done
	[ -e "$m" ] || { say "s$s has no 15 000 it memory, stopping the reads"; break; }
	sleep 20   # the file is written in place
	printf "read $s %s\n" hold 3.5 5.5 15 | xargs -P 2 -L 1 scripts/ctrl218_nominal_hover.sh
	have=$(count "$T/${REG}_s${s}_15k__"*.yaml) cols=$(count "$T"/{level,path}_attitude/"${REG}_s${s}_15k__"*.yaml)
	[ "$have" -eq 4 ] && n=$((n + 1)) && say "s$s read on TEST" || say "s$s TEST READ INCOMPLETE, $have of 4"
	[ "$cols" -eq 4 ] && say "s$s attitude columns done" || say "s$s ATTITUDE COLUMNS INCOMPLETE, $cols of 4"
done
wait $DRV
say "done, $n of $want read"
