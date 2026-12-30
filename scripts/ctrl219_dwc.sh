#!/bin/bash
# CTRL-219 (docs/ctrl219_ordinary_day_prereg.md, section 7): the largest DWC (b1x) on the ordinary day, s1 to s3, one at a time on the GPU, each read once on TEST right after its training.
# Starts when every PID in the arguments has ended; each training waits for no IDS flow, no other DWC training and 28 GB available (it needs 20 to 28; Luiz 30/12: do not wait for 38). A finished head or read is not repeated.
#   scripts/detach_launch.py /dev/null REPO -- scripts/ctrl219_dwc.sh PID...      Stop before the next training or read: touch logs/controller/ctrl219/stop_dwc
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
WD=/Volumes/20260401-WDBlack-SN850X-2TB/wnn; SITE=${WD}7/site219_day2 PD=$WD/venv-dwc/bin/python PY=$WD/venv/bin/python L=$PWD/logs/controller/ctrl219
T=$L/data/test; mkdir -p "$T"; exec >> "$L/driver_dwc.out" 2>&1
say() { echo "[ctrl219-dwc] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
stopped() { [ -e "$L/stop_dwc" ]; }
export PYTHONPATH=$SITE:$PWD/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap
ready() { ! pgrep -f '[-]m wnn.ram.experiments.flow_runne[r] ' > /dev/null && ! pgrep -f '[r]ivals.dwc_trainer' > /dev/null && "$PY" -c 'import sys
from wnn.control_bench.experiment import host_guard as H
sys.exit(H.avail_gb() < 28)'; }
say "armed, after $*"
for p in "$@"; do while kill -0 "$p" 2> /dev/null; do sleep 30; done; done
for s in 1 2 3; do
	k=mlpdayb1x_s$s
	if ! ls "$L"/data/"$k".npz > /dev/null 2>&1; then
		until stopped || ready; do sleep 60; done
		stopped && { say "stopped before $k"; exit 0; }
		say "train $k"
		(cd /tmp && exec nice -n 10 "$PD" -u -m wnn.control_bench.rivals.dwc_trainer dagger --pair day --arm b1x --seed "$s" --device mps --snapshot-root "$WD/ctrl219_dwc_snapshots") > "$L/$k.out" 2>&1 || { say "FAILED training $k"; exit 3; }
	fi
	for t in hold 3.5 5.5 15; do
		stopped && exit 0
		ls "$T/${k}__"*"$( [ "$t" = hold ] && echo __10s.yaml || echo "_T$t.yaml")" > /dev/null 2>&1 && continue
		(cd /tmp && RAYON_NUM_THREADS=2 exec nice -n 15 "$PY" -m wnn.control_bench.ordinary_day.read --id "$k" --task "$t" --out-dir "$T") >> "$L/$k.read.out" 2>&1 || { say "FAILED read $k $t"; exit 3; }
	done
	say "$k read on TEST"
done
say "done"
