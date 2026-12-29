#!/bin/bash
# CTRL-207 (docs/ctrl170_prereg.md section 42): CTRL-196 arm A's R3-B (128 start positions, both hints) with one change, more varied training drones: mass x0.5 to x1.6, motor lag 0.20 to 0.80 s and command delay 0 to 24 ms, slow motors only with short delays. Lane a = s1 then s3, b = s2.
# Each 15 000 it memory gets its TEST read (hold and figure-8) as soon as it is saved, then its attitude columns, while the training may go on. No VAL read.
# When the lane has trained, its memories fly CTRL-205's levels (about 32 min per memory, one core).
# Starts when every PID in the arguments has ended.
#   scripts/detach_launch.py /dev/null REPO -- scripts/ctrl207_drones.sh a PID...      Stop both lanes before their next run: touch logs/controller/ctrl207/stop
# The trainings load wnn7/site207_209 (ABI 118 with the two new switches), the read scripts set wnn7/site118_path themselves. The driver is started as experiment.__main__ for the
# reason given in scripts/ctrl184_mass.sh. One log tag, so one driver lock, per lane; slots = 2 keeps at most two trainings on the machine.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
A=${1:-}; case $A in a) SEEDS="1 3" ;; b) SEEDS="2" ;; *) echo "lane a or b" >&2; exit 2 ;; esac
shift; SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site207_209 READ_SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site118_path PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
REG=ctrl207r3bv L=$PWD/logs/controller/ctrl207; D=$L/data/varied T=$L/data/test; mkdir -p "$D" "$T"
export PYTHONPATH=$SITE:$PWD/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap
exec >> "$L/driver_$A.out" 2>&1
say() { echo "[ctrl207] lane $A: $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
count() { ls "$@" 2> /dev/null | wc -l | tr -d ' '; }
say "armed, seeds $SEEDS, after $*"
for p in "$@"; do while kill -0 "$p" 2> /dev/null; do sleep 20; done; done
[ -e "$L/stop" ] && { say "stop file, nothing flown"; exit 0; }
nice -n 15 "$PY" -u -m wnn.control_bench.experiment.__main__ "experiments/controller/ctrl207_drones_$A.toml" & DRV=$!
n=0 want=0
for s in $SEEDS; do
	m=$D/ctrl170r3b_s${s}__it15000.npz want=$((want + 1))
	until [ -e "$m" ] || ! kill -0 $DRV 2> /dev/null; do sleep 20; done
	[ -e "$m" ] || { say "s$s has no 15 000 it memory, stopping the reads"; break; }
	sleep 20   # the file is written in place
	for w in hold 3.5 5.5 15; do echo "one ctrl207 $REG r3b $s 15k $w $D"; done | xargs -P 2 -L 1 scripts/ctrl170_test_reads.sh
	have=$(count "$T/${REG}_s${s}_15k__"*.yaml)
	[ "$have" -eq 4 ] && n=$((n + 1)) && say "s$s read on TEST" || say "s$s TEST READ INCOMPLETE, $have of 4"
	[ "$have" -gt 0 ] && printf 'one %s\n' "$T/${REG}_s${s}_15k__"*.yaml | xargs -P 2 -L 1 scripts/ctrl170_test_attitude.sh
	cols=$(count "$T"/{level,path}_attitude/"${REG}_s${s}_15k__"*.yaml)
	[ "$cols" -eq "$have" ] && say "s$s attitude columns done" || say "s$s ATTITUDE COLUMNS INCOMPLETE, $cols of $have"
done
wait $DRV
# CTRL-205's levels again (section 42): each read memory flies its standard cell first and must repeat its published read, then the whole grid, one core per memory.
export PYTHONPATH=$READ_SITE:$PWD/src WNN_CTRL_SITE=$READ_SITE RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 CTRL205_DATA=$PWD/logs/controller/ctrl205/data
for s in $SEEDS; do
	[ "$(count "$T/${REG}_s${s}_15k__"*.yaml)" -eq 4 ] && [ ! -e "$L/stop" ] || { say "s$s levels not flown"; continue; }
	for p in --parity ""; do
		(cd /tmp && exec nice -n 15 "$PY" -m wnn.control_bench.mismatch.r3_read --story ctrl207 --seed "$s" $p) || { say "s$s LEVELS FAILED ${p:-grid}"; continue 2; }
	done
	say "s$s levels done"
done
say "done, $n of $want read"
