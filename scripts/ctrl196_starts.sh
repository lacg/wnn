#!/bin/bash
# CTRL-196 (docs/ctrl170_prereg.md section 37.1): R3-B with 128 start positions per iteration, s1 to s3. Lane a = with both hints, b = without the lean hint and
# the height integral; the two lanes fly the same seed side by side. Each 15 000 it memory gets its TEST read (hold and figure-8) as soon as it is saved, while
# the training may go on; the attitude columns come from scripts/ctrl170_test_attitude.sh. No VAL read. Starts when every PID in the arguments has ended.
#   (nohup scripts/ctrl196_starts.sh a PID... > /dev/null 2>&1 < /dev/null &)      Stop both lanes before their next run: touch logs/controller/ctrl196/stop
# The driver is started as experiment.__main__ for the reason given in scripts/ctrl184_mass.sh. One log tag, so one driver lock, per lane; slots = 2 keeps
# at most two trainings on the machine.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
A=${1:-}; case $A in a) REG=ctrl196r3bn DIR=hints ;; b) REG=ctrl196r3bnh DIR=nohints ;; *) echo "lane a or b" >&2; exit 2 ;; esac
shift; SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site118_path PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
L=$PWD/logs/controller/ctrl196; D=$L/data/$DIR; mkdir -p "$D" "$L/data/test"
export PYTHONPATH=$SITE:$PWD/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap
exec >> "$L/driver_$A.out" 2>&1
say() { echo "[ctrl196] lane $A: $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
say "armed, after $*"
for p in "$@"; do while kill -0 "$p" 2> /dev/null; do sleep 20; done; done
nice -n 15 "$PY" -u -m wnn.control_bench.experiment.__main__ "experiments/controller/ctrl196_starts_$A.toml" & DRV=$!
n=0
for s in 1 2 3; do
	m=$D/ctrl170r3b_s${s}__it15000.npz
	until [ -e "$m" ] || ! kill -0 $DRV 2> /dev/null; do sleep 20; done
	[ -e "$m" ] || { say "s$s has no 15 000 it memory, stopping the reads"; break; }
	sleep 20   # the file is written in place
	for w in hold 3.5 5.5 15; do echo "one ctrl196 $REG r3b $s 15k $w $D"; done | xargs -P 2 -L 1 scripts/ctrl170_test_reads.sh
	have=$(ls "$L/data/test/${REG}_s${s}_15k__"*.yaml 2> /dev/null | wc -l)
	[ "$have" -eq 4 ] && n=$((n + 1)) && say "s$s read on TEST" || say "s$s TEST READ INCOMPLETE,$have of 4"
done
wait $DRV
say "done, $n of 3 read"
