#!/bin/bash
# CTRL-189 (docs/ctrl170_prereg.md section 26): R3-Q on mass +-38 % with the calm term against the path; three trainings in turn, each
# seed's VAL reads as soon as it is done (as scripts/ctrl187_path.sh). VAL only.
#   (nohup scripts/ctrl189_both.sh > /dev/null 2>&1 < /dev/null &)      Stop before the next run: touch logs/controller/ctrl189/stop
# It keeps a file in hold_dwc while it runs; whichever of this and CTRL-187 ends last releases the DWC 16k.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
A=q SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site118_path PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
L=$PWD/logs/controller/ctrl189 TF=wnn.control_bench.teacher_free; D=$L/data HOLD=$PWD/logs/controller/ctrl185/hold_dwc; mkdir -p "$D/val"
export PYTHONPATH=$SITE:$PWD/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap
exec >> "$L/driver_$A.out" 2>&1
say() { echo "[ctrl189] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
touch "$HOLD/both"; say "armed"
nice -n 15 "$PY" -u -m wnn.control_bench.experiment.__main__ "experiments/controller/ctrl189_both_q.toml" & DRV=$!
n=0
for s in 1 2 3; do
	until [ -e "$L/ctrl189r3${A}b_s$s.done" ] || ! kill -0 $DRV 2> /dev/null; do sleep 20; done
	[ -e "$L/ctrl189r3${A}b_s$s.done" ] || { say "s$s not trained, stopping the reads"; break; }
	ok=1 pids=()
	for m in "__it15000:15k" ":final"; do
		o="--arm r3$A --seed $s --artifact $D/ctrl170r3${A}_s$s${m%%:*}.npz --name ctrl189r3${A}b_s${s}_${m##*:} --out-dir $D/val"
		for r in hold_read track_read; do RAYON_NUM_THREADS=1 nice -n 15 "$PY" -m $TF.$r $o & pids+=($!); done
	done
	for p in "${pids[@]}"; do wait "$p" || ok=0; done
	[ $ok = 1 ] && n=$((n + 1)) && say "s$s read" || say "s$s READ FAILED"
done
wait $DRV
say "done, $n of 3 read"
unlink "$HOLD/both"; rmdir "$HOLD" 2> /dev/null && say "DWC 16k released"
