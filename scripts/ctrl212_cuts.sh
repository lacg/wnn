#!/bin/bash
# CTRL-212 (docs/ctrl170_prereg.md section 46): CTRL-196's R3-B (128 start positions, both hints), first arm A, the height-error input's ten cuts within 0.6 m, then arm A+B, those and CTRL-208's ten more cuts on each sideways position-error input. Lane a = s1 then s3, b = s2.
# Each 15 000 it memory gets its TEST read (hold and figure-8) as soon as it is saved, then its attitude columns, while the training may go on. No VAL read.
# Starts when every PID in the arguments has ended.
#   scripts/detach_launch.py /dev/null REPO -- scripts/ctrl212_cuts.sh a PID...      Stop both lanes before their next run: touch logs/controller/ctrl212/stop
# The driver is started as experiment.__main__ for the reason given in scripts/ctrl184_mass.sh. One log tag, so one driver lock, per lane; slots = 2 keeps
# at most two trainings on the machine. ctrl170_test_attitude.sh's own loop does not look at this story, so the columns are asked for here, file by file.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
A=${1:-}; case $A in a) SEEDS="1 3" ;; b) SEEDS="2" ;; *) echo "lane a or b" >&2; exit 2 ;; esac
shift; SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site118_path PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
L=$PWD/logs/controller/ctrl212; T=$L/data/test; mkdir -p "$T"
export PYTHONPATH=$SITE:$PWD/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap
exec >> "$L/driver_$A.out" 2>&1
say() { echo "[ctrl212] lane $A: $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
count() { ls "$@" 2> /dev/null | wc -l | tr -d ' '; }
fly() {   # ARM REGISTRY_ARM: this lane's seeds of one arm, trained and read
	local ARM=$1 REG=$2 DRV n=0 want=0 s m have cols; local D=$L/data/$ARM; mkdir -p "$D"
	[ -e "$L/stop" ] && { say "stop file, $ARM not flown"; return; }
	nice -n 15 "$PY" -u -m wnn.control_bench.experiment.__main__ "experiments/controller/ctrl212_${ARM}_$A.toml" & DRV=$!
	for s in $SEEDS; do
		m=$D/ctrl170r3b_s${s}__it15000.npz want=$((want + 1))
		until [ -e "$m" ] || ! kill -0 $DRV 2> /dev/null; do sleep 20; done
		[ -e "$m" ] || { say "$ARM s$s has no 15 000 it memory, stopping the reads"; break; }
		sleep 20   # the file is written in place
		for w in hold 3.5 5.5 15; do echo "one ctrl212 $REG r3b $s 15k $w $D"; done | xargs -P 2 -L 1 scripts/ctrl170_test_reads.sh
		have=$(count "$T/${REG}_s${s}_15k__"*.yaml)
		[ "$have" -eq 4 ] && n=$((n + 1)) && say "$ARM s$s read on TEST" || say "$ARM s$s TEST READ INCOMPLETE, $have of 4"
		[ "$have" -gt 0 ] && printf 'one %s\n' "$T/${REG}_s${s}_15k__"*.yaml | xargs -P 2 -L 1 scripts/ctrl170_test_attitude.sh
		cols=$(count "$T"/{level,path}_attitude/"${REG}_s${s}_15k__"*.yaml)
		[ "$cols" -eq "$have" ] && say "$ARM s$s attitude columns done" || say "$ARM s$s ATTITUDE COLUMNS INCOMPLETE, $cols of $have"
	done
	wait $DRV
	say "$ARM done, $n of $want read"
}
say "armed, seeds $SEEDS, after $*"
for p in "$@"; do while kill -0 "$p" 2> /dev/null; do sleep 20; done; done
fly height ctrl212r3bz
fly both ctrl212r3bqz
say "done"
