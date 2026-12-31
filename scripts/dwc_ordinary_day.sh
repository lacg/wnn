#!/bin/bash
# The DWC on the ordinary day (docs/ctrl219_ordinary_day_prereg.md, section 18), seeds 1 to 3 one at a time, each read once on TEST (hold, figure-8 at 3 speeds). Luiz, 31/12/2026.
#   229 = 2x1024 (b1): on the CPU, so it may fly beside IDS. Four settings per seed; `pick` takes one over the three seeds, so the reads come after all three.
#   230 = 2x16384 (b1x): on the GPU, so it waits until no IDS flow is running or queued, and for 28 GB. Each seed is read right after its training.
# R3-B goes first (Luiz, 31/12/2026): no seed starts while an r3b_arms.sh lane is flying or armed. To let an arm in, arm its lane behind the PID of the DWC trainer in the air.
# Starts when every PID in the arguments has ended. A finished training or read is not repeated.
#   scripts/detach_launch.py /dev/null REPO -- scripts/dwc_ordinary_day.sh 229|230 PID...      Stop before the next training or read: touch logs/controller/ctrl<story>/stop
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
N=${1:-}; shift || true
case $N in 229) ARM=b1 DEV=cpu GB=10 ;; 230) ARM=b1x DEV=mps GB=28 ;; *) echo "story 229 or 230" >&2; exit 2 ;; esac
WD=/Volumes/20260401-WDBlack-SN850X-2TB/wnn; SITE=${WD}7/site219_day2 PD=$WD/venv-dwc/bin/python PY=$WD/venv/bin/python L=$PWD/logs/controller/ctrl$N
D=$PWD/logs/controller/ctrl219/data T=$L/data/test; mkdir -p "$T"; exec >> "$L/driver.out" 2>&1
say() { echo "[ctrl$N dwc $ARM] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
stopped() { [ -e "$L/stop" ]; }
export PYTHONPATH=$SITE:$PWD/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap
ids_idle() { ! pgrep -f '[-]m wnn.ram.experiments.flow_runne[r] ' > /dev/null && [ "$(sqlite3 "file:$WD/db/wnn.db?mode=ro" "select count(*) from flows where status in ('running','queued')")" = 0 ]; }
ready() { ! pgrep -f '[r]ivals.dwc_trainer' > /dev/null && ! pgrep -f '[t]eacher_free.rw_train' > /dev/null && ! pgrep -f '[r]3b_arms.sh' > /dev/null && { [ $DEV = cpu ] || ids_idle; } && "$PY" -c 'import sys
from wnn.control_bench.experiment import host_guard as H
sys.exit(H.avail_gb() < float(sys.argv[1]))' $GB; }
train() {
	local k=mlpday${ARM}_s$1
	[ -e "$D/${k}__val.yaml" ] && return
	until stopped || ready; do sleep 60; done
	stopped && { say "stopped before $k"; exit 0; }
	say "train $k"
	(cd /tmp && OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4 exec nice -n 10 "$PD" -u -m wnn.control_bench.rivals.dwc_trainer dagger --pair day --arm $ARM --seed "$1" --device $DEV --snapshot-root "$WD/ctrl219_dwc_snapshots") > "$L/$k.out" 2>&1 || { say "FAILED training $k"; exit 3; }
	say "$k trained"
}
read_test() {
	local k=mlpday${ARM}_s$1 t
	for t in hold 3.5 5.5 15; do
		stopped && { say "stopped before the read $k $t"; exit 0; }
		ls "$T/${k}__"*"$( [ "$t" = hold ] && echo __10s.yaml || echo "_T$t.yaml")" > /dev/null 2>&1 && continue
		(cd /tmp && RAYON_NUM_THREADS=2 exec nice -n 15 "$PY" -m wnn.control_bench.ordinary_day.read --id "$k" --task "$t" --out-dir "$T") >> "$L/$k.read.out" 2>&1 || { say "FAILED read $k $t"; exit 3; }
	done
	say "$k read on TEST"
}
say "armed, after $*"
for p in "$@"; do while kill -0 "$p" 2> /dev/null; do sleep 30; done; done
if [ $ARM = b1 ]; then
	for s in 1 2 3; do train $s; done
	[ -e "$D/mlpdayb1_s3.npz" ] || (cd /tmp && exec "$PD" -m wnn.control_bench.rivals.dwc_trainer pick --pair day) >> "$L/pick.out" 2>&1 || { say "FAILED pick"; exit 3; }
	for s in 1 2 3; do read_test $s; done
else
	for s in 1 2 3; do train $s; read_test $s; done
fi
say "done"
