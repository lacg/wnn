#!/bin/bash
# CTRL-185 (docs/ctrl170_prereg.md section 23): one arm's three trainings in turn; each seed's VAL reads (all-in hold and figure-8,
# of the 15 000 it memory and of the final one) as soon as it is done. VAL only. Run once per arm; the two arms fly side by side.
#   (nohup scripts/ctrl185_rate.sh q > /dev/null 2>&1 < /dev/null &)      Stop before the next run: touch logs/controller/ctrl185/stop
# The driver is started as experiment.__main__: the CTRL-181 launcher reserves 11 GB for a paper run while a process named
# "control_bench.experiment " lives, and this queue needs about 2.5 GB per run.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
A=$1; SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site118_rate PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
L=$PWD/logs/controller/ctrl185 TF=wnn.control_bench.teacher_free; D=$L/data; mkdir -p "$D/val"
export PYTHONPATH=$SITE:$PWD/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap
exec >> "$L/driver_$A.out" 2>&1
nice -n 15 "$PY" -u -m wnn.control_bench.experiment.__main__ "experiments/controller/ctrl185_rate_$A.toml" & DRV=$!
for s in 1 2 3; do
	until [ -e "$L/ctrl185r3${A}s_s$s.done" ] || ! kill -0 $DRV 2> /dev/null; do sleep 20; done
	[ -e "$L/ctrl185r3${A}s_s$s.done" ] || { echo "[ctrl185] s$s not trained, stopping the reads $(date '+%d/%m/%Y %H:%M:%S %Z')"; break; }
	pids=()
	for m in "__it15000:15k" ":final"; do
		o="--arm r3$A --seed $s --artifact $D/ctrl170r3${A}_s$s${m%%:*}.npz --name ctrl185r3${A}s_s${s}_${m##*:} --out-dir $D/val"
		for r in hold_read track_read; do RAYON_NUM_THREADS=1 nice -n 15 "$PY" -m $TF.$r $o & pids+=($!); done
	done
	wait "${pids[@]}"
	echo "[ctrl185] s$s read $(date '+%d/%m/%Y %H:%M:%S %Z')"
done
wait $DRV
echo "[ctrl185] done $(date '+%d/%m/%Y %H:%M:%S %Z')"
# the DWC 16k (CTRL-181) waits for both arms
touch "$L/finished_$A"; [ -e "$L/finished_q" ] && [ -e "$L/finished_b" ] && [ -e "$L/hold_dwc" ] && unlink "$L/hold_dwc" && echo "[ctrl185] DWC 16k released $(date '+%d/%m/%Y %H:%M:%S %Z')"
