#!/bin/bash
# CTRL-186 (docs/ctrl170_prereg.md section 24): R3-Q's section 19 recipe with patience, s1 to s3 in turn; each seed's final memory is
# read on VAL (all-in hold and figure-8) as soon as it is done. Starts when one of the two launchers in the arguments has ended (two
# runs in the air at most); when both have ended and all three seeds are read, it releases the DWC 16k (CTRL-181).
#   (nohup scripts/ctrl186_patience.sh PID_Q PID_B > /dev/null 2>&1 < /dev/null &)   Stop before the next run: touch logs/controller/ctrl186/stop
# The driver is started as experiment.__main__ for the reason given in scripts/ctrl184_mass.sh.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site118_credit PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
L=$PWD/logs/controller/ctrl186 TF=wnn.control_bench.teacher_free; D=$L/data HOLD=$PWD/logs/controller/ctrl185/hold_dwc; mkdir -p "$D/val"
export PYTHONPATH=$SITE:$PWD/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap
exec >> "$L/driver_q.out" 2>&1
say() { echo "[ctrl186] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
say "armed, after the first of $1 $2"
while kill -0 "$1" 2> /dev/null && kill -0 "$2" 2> /dev/null; do sleep 20; done
nice -n 15 "$PY" -u -m wnn.control_bench.experiment.__main__ experiments/controller/ctrl186_patience_q.toml & DRV=$!
n=0
for s in 1 2 3; do
	until [ -e "$L/ctrl186r3qp_s$s.done" ] || ! kill -0 $DRV 2> /dev/null; do sleep 20; done
	[ -e "$L/ctrl186r3qp_s$s.done" ] || { say "s$s not trained, stopping the reads"; break; }
	ok=1 pids=()
	for r in hold_read track_read; do
		RAYON_NUM_THREADS=2 nice -n 15 "$PY" -m $TF.$r --arm r3q --seed $s --artifact "$D/ctrl170r3q_s$s.npz" --name ctrl186r3qp_s${s}_final --out-dir "$D/val" & pids+=($!)
	done
	for p in "${pids[@]}"; do wait "$p" || ok=0; done
	[ $ok = 1 ] && n=$((n + 1)) && say "s$s read" || say "s$s READ FAILED"
done
wait $DRV
say "done, $n of 3 read"
while kill -0 "$1" 2> /dev/null || kill -0 "$2" 2> /dev/null; do sleep 20; done
[ $n = 3 ] && rmdir "$HOLD" && say "DWC 16k released"
