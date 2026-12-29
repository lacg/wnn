#!/bin/bash
# CTRL-209 (docs/ctrl170_prereg.md section 44): CTRL-196 arm A's R3-B (128 start positions, both hints) with one change: a reward term for the last centimetres, weight 1, half pay at 0.08 m. Lane a = s1 then s3, b = s2.
# Each 15 000 it memory gets its TEST read (hold and figure-8) as soon as it is saved, then its attitude columns, while the training may go on. No VAL read.
# Starts when every PID in the arguments has ended.
#   scripts/detach_launch.py /dev/null REPO -- scripts/ctrl209_near.sh a PID...      Stop both lanes before their next run: touch logs/controller/ctrl209/stop
# The trainings load wnn7/site207_209 (ABI 118 with the two new switches), the read scripts set wnn7/site118_path themselves. The driver is started as experiment.__main__ for the
# reason given in scripts/ctrl184_mass.sh. One log tag, so one driver lock, per lane; slots = 2 keeps at most two trainings on the machine.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
A=${1:-}; case $A in a) SEEDS="1 3" ;; b) SEEDS="2" ;; *) echo "lane a or b" >&2; exit 2 ;; esac
shift; SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site207_209 PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
REG=ctrl209r3bc L=$PWD/logs/controller/ctrl209; D=$L/data/near T=$L/data/test; mkdir -p "$D" "$T"
export PYTHONPATH=$SITE:$PWD/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap
exec >> "$L/driver_$A.out" 2>&1
say() { echo "[ctrl209] lane $A: $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
count() { ls "$@" 2> /dev/null | wc -l | tr -d ' '; }
say "armed, seeds $SEEDS, after $*"
for p in "$@"; do while kill -0 "$p" 2> /dev/null; do sleep 20; done; done
[ -e "$L/stop" ] && { say "stop file, nothing flown"; exit 0; }
nice -n 15 "$PY" -u -m wnn.control_bench.experiment.__main__ "experiments/controller/ctrl209_near_$A.toml" & DRV=$!
n=0 want=0
for s in $SEEDS; do
	m=$D/ctrl170r3b_s${s}__it15000.npz want=$((want + 1))
	until [ -e "$m" ] || ! kill -0 $DRV 2> /dev/null; do sleep 20; done
	[ -e "$m" ] || { say "s$s has no 15 000 it memory, stopping the reads"; break; }
	sleep 20   # the file is written in place
	for w in hold 3.5 5.5 15; do echo "one ctrl209 $REG r3b $s 15k $w $D"; done | xargs -P 2 -L 1 scripts/ctrl170_test_reads.sh
	have=$(count "$T/${REG}_s${s}_15k__"*.yaml)
	[ "$have" -eq 4 ] && n=$((n + 1)) && say "s$s read on TEST" || say "s$s TEST READ INCOMPLETE, $have of 4"
	[ "$have" -gt 0 ] && printf 'one %s\n' "$T/${REG}_s${s}_15k__"*.yaml | xargs -P 2 -L 1 scripts/ctrl170_test_attitude.sh
	cols=$(count "$T"/{level,path}_attitude/"${REG}_s${s}_15k__"*.yaml)
	[ "$cols" -eq "$have" ] && say "s$s attitude columns done" || say "s$s ATTITUDE COLUMNS INCOMPLETE, $cols of $have"
done
wait $DRV
say "done, $n of $want read"
