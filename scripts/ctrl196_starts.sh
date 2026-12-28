#!/bin/bash
# CTRL-196 (docs/ctrl170_prereg.md section 37): R3-B with 128 start positions per iteration instead of 32, on CTRL-187's recipe, seeds s1 to s9 in two lanes
# side by side (a = 1 3 5 7 9, b = 2 4 6 8); each seed's VAL reads (all-in hold and figure-8, of the 15 000 it memory and of the final one) as soon as it is
# done. VAL only. Starts when every PID in the arguments has ended.
#   (nohup scripts/ctrl196_starts.sh a PID... > /dev/null 2>&1 < /dev/null &)      Stop both lanes before their next run: touch logs/controller/ctrl196/stop
# The driver is started as experiment.__main__ for the reason given in scripts/ctrl184_mass.sh. One log tag, so one driver lock, per lane; slots = 2 keeps
# at most two trainings on the machine.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
A=${1:-}; case $A in a) SEEDS=(1 3 5 7 9) ;; b) SEEDS=(2 4 6 8) ;; *) echo "lane a or b" >&2; exit 2 ;; esac
shift; SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site118_path PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
L=$PWD/logs/controller/ctrl196 TF=wnn.control_bench.teacher_free; D=$L/data; mkdir -p "$D/val"
export PYTHONPATH=$SITE:$PWD/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap
exec >> "$L/driver_$A.out" 2>&1
say() { echo "[ctrl196] lane $A: $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
say "armed, after $*"
for p in "$@"; do while kill -0 "$p" 2> /dev/null; do sleep 20; done; done
nice -n 15 "$PY" -u -m wnn.control_bench.experiment.__main__ "experiments/controller/ctrl196_starts_$A.toml" & DRV=$!
n=0
for s in "${SEEDS[@]}"; do
	until [ -e "$L/ctrl196r3bn_s$s.done" ] || ! kill -0 $DRV 2> /dev/null; do sleep 20; done
	[ -e "$L/ctrl196r3bn_s$s.done" ] || { say "s$s not trained, stopping the reads"; break; }
	ok=1 pids=()
	for m in "__it15000:15k" ":final"; do
		o="--arm r3b --seed $s --artifact $D/ctrl170r3b_s$s${m%%:*}.npz --name ctrl196r3bn_s${s}_${m##*:} --out-dir $D/val"
		for r in hold_read track_read; do RAYON_NUM_THREADS=1 nice -n 15 "$PY" -m $TF.$r $o & pids+=($!); done
	done
	for p in "${pids[@]}"; do wait "$p" || ok=0; done
	[ $ok = 1 ] && n=$((n + 1)) && say "s$s read" || say "s$s READ FAILED"
done
wait $DRV
say "done, $n of ${#SEEDS[@]} read"
