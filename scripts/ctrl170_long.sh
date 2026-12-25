#!/bin/bash
# CTRL-170 section 19: the six 15 000 it mixed trainings, ONE per paper run (about 65 min each; the shortest paper run so far
# took 93 min, so a training starts only in a paper run's first MAXMIN = 20 minutes and does not hold up the next one).
# After each: the VAL figure-8 and the tilt / heading split of the memory. VAL only.
#   (nohup scripts/ctrl170_long.sh > /dev/null 2>&1 < /dev/null &)      Stop: touch logs/controller/ctrl170/stop
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site118_credit PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
L=logs/controller/ctrl170 D=logs/controller/ctrl170/data TF=wnn.control_bench.teacher_free
mkdir -p "$D/track_mix_15k" "$D/split_train_mix_15k"
read_val() {   # ARM SEED: both VAL reads of one memory, side by side
	local a=$1 s=$2 art="$D/train_mix_15k/ctrl170r3$1_s$2.npz"
	[ -e "$art" ] || { echo "no memory: $art"; return 1; }
	export PYTHONPATH=$SITE:$PWD/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 RAYON_NUM_THREADS=1 ALLIN_POS_SENSOR=mocap
	nice -n 15 "$PY" -m $TF.track_read --arm "r3$a" --seed "$s" --artifact "$art" --name "ctrl170r3${a}l_s$s" --out-dir "$D/track_mix_15k" > "$D/track_mix_15k/r3${a}l_s$s.out" 2>&1 &
	nice -n 15 "$PY" -m $TF.attitude_split --row "r3$a" --seed "$s" --artifact "$art" --threads 1 --out-dir "$D/split_train_mix_15k" > "$D/split_train_mix_15k/r3${a}_s$s.out" 2>&1 &
	wait
}
for r in b1 q1 b2 q2 b3 q3; do
	[ -e "$L/stop" ] && exit 0
	scripts/ctrl170_beside_paper.sh "experiments/controller/ctrl170_long_$r.toml" "$SITE" 20 "$L/driver_long.out"
	(read_val "${r:0:1}" "${r:1}") >> "$L/driver_long.out" 2>&1
done
