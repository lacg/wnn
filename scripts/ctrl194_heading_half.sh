#!/bin/bash
# CTRL-194 (docs/ctrl170_prereg.md section 32): one arm's three trainings in turn; each seed's VAL reads (all-in hold and figure-8,
# of the 15 000 it memory and of the final one) as soon as it is done. VAL only. Starts when every PID in the arguments has ended.
#   (nohup scripts/ctrl194_heading_half.sh b PID... > /dev/null 2>&1 < /dev/null &)      Stop before the next run: touch logs/controller/ctrl194/stop
# The driver is started as experiment.__main__ for the reason given in scripts/ctrl184_mass.sh. It flies beside the DWC 16k (CTRL-181).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
A=$1; shift; SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site118_hhalf PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
L=$PWD/logs/controller/ctrl194 TF=wnn.control_bench.teacher_free; D=$L/data; mkdir -p "$D/val"
export PYTHONPATH=$SITE:$PWD/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap
exec >> "$L/driver_$A.out" 2>&1
say() { echo "[ctrl194] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
say "armed, after $*"
for p in "$@"; do while kill -0 "$p" 2> /dev/null; do sleep 20; done; done
nice -n 15 "$PY" -u -m wnn.control_bench.experiment.__main__ "experiments/controller/ctrl194_heading_half_$A.toml" & DRV=$!
n=0
for s in 1 2 3; do
	until [ -e "$L/ctrl194r3${A}h_s$s.done" ] || ! kill -0 $DRV 2> /dev/null; do sleep 20; done
	[ -e "$L/ctrl194r3${A}h_s$s.done" ] || { say "s$s not trained, stopping the reads"; break; }
	ok=1 pids=()
	for m in "__it15000:15k" ":final"; do
		o="--arm r3$A --seed $s --artifact $D/ctrl170r3${A}_s$s${m%%:*}.npz --name ctrl194r3${A}h_s${s}_${m##*:} --out-dir $D/val"
		for r in hold_read track_read; do RAYON_NUM_THREADS=1 nice -n 15 "$PY" -m $TF.$r $o & pids+=($!); done
	done
	for p in "${pids[@]}"; do wait "$p" || ok=0; done
	[ $ok = 1 ] && n=$((n + 1)) && say "s$s read" || say "s$s READ FAILED"
done
wait $DRV
say "done, $n of 3 read"
