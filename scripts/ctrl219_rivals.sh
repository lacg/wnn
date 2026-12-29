#!/bin/bash
# CTRL-219 (docs/ctrl219_ordinary_day_prereg.md, sections 6 and 7): the learned rivals on the ordinary day, one after another: MLP s1 to s3, then SF-PPO s1 to s3.
# Each head gets its TEST read (hold and figure-8, once, attitude columns included) right after its training. First, with TUNE, CTRL-220's tunings of those rows.
# Starts when every PID in the arguments has ended. A head that is trained, or a task that is read, is not repeated.
#   TUNE="pid geometric" scripts/detach_launch.py /dev/null REPO -- scripts/ctrl219_rivals.sh PID...      Stop before the next training or read: touch logs/controller/ctrl219/stop_rivals
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site219_day2 PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python L=$PWD/logs/controller/ctrl219
T=$L/data/test; mkdir -p "$T"; exec >> "$L/driver_rivals.out" 2>&1
say() { echo "[ctrl219-rivals] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
stopped() { [ -e "$L/stop_rivals" ]; }
export PYTHONPATH=$SITE:$PWD/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap OMP_NUM_THREADS=2
say "armed, tunings: ${TUNE:-none}, after $*"
for p in "$@"; do while kill -0 "$p" 2> /dev/null; do sleep 20; done; done
[ -z "${TUNE:-}" ] || stopped || (unset PYTHONPATH WNN_CTRL_SITE OMP_NUM_THREADS; ONLY=$TUNE scripts/ctrl220_sideways_integral.sh) || say "TUNINGS FAILED, see ctrl220/driver.out"
head_of() {   # ID TRAINER ARGS...: train it if it has no file, then its four reads
	local id=$1 t; shift
	stopped && return
	if ! ls "$L"/data/*"$id".npz "$L"/data/*/"$id".npz > /dev/null 2>&1; then
		say "train $id"
		(cd /tmp && exec nice -n 15 "$PY" -u -m "$@" --pair day 2>&1) | grep --line-buffered -v '^\[CTBR\]' > "$L/$id.out"
		[ "${PIPESTATUS[0]}" -eq 0 ] || { say "FAILED training $id"; return; }
	fi
	for t in hold 3.5 5.5 15; do
		stopped && return
		ls "$T/${id}__"*"$( [ "$t" = hold ] && echo __10s.yaml || echo "_T$t.yaml")" > /dev/null 2>&1 && continue
		(cd /tmp && RAYON_NUM_THREADS=1 exec nice -n 15 "$PY" -m wnn.control_bench.ordinary_day.read --id "$id" --task "$t" --out-dir "$T" 2>&1) | grep --line-buffered -v '^\[CTBR\]' >> "$L/$id.read.out"
		[ "${PIPESTATUS[0]}" -eq 0 ] || { say "FAILED read $id $t"; return; }
	done
	say "$id read on TEST"
}
for s in 1 2 3; do head_of "mlpdayc5_s$s" wnn.control_bench.rivals.mlp_trainer --arm c5 --seed "$s"; done
for s in 1 2 3; do head_of "mlpdayr_s$s" wnn.control_bench.rivals.ppo_trainer --arm r --seed "$s" --iterations 15000; done
say "done"
