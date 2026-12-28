#!/bin/bash
# CTRL-204: the ONE TEST read of the fair rivals (docs/ctrl204_fair_pid_prereg.md sections 4 and 5): hold 10 s, figure-8 T = 15 / 5.5 / 3.5 s, then the
# attitude columns; all perturbations, mocap, 35 drones x 100. Two reads at a time. A read already on disk is not flown again.
#   scripts/ctrl204_test_read.sh
R="$(cd "$(dirname "$0")/.." && pwd)"; W=/Volumes/20260401-WDBlack-SN850X-2TB; L=/Users/lacg/wnn/logs/controller/ctrl204
export ALLIN_POS_SENSOR=mocap RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 WNN_CONTROLLER_GPU_EVAL=0 WNN_CTRL_SITE=$W/wnn7/site204_fairpid
export PYTHONPATH=$WNN_CTRL_SITE:$R/src ALLIN_DATA=$L/test/allin TRACK_DATA=$L/test/track
PY="nice -n 15 $W/wnn/venv/bin/python -m wnn.control_bench.scoring"
cd "$R" || exit 1
mkdir -p "$L/test/log"
one() {   # controller, task
	if [ "$2" = hold ]; then $PY.allin score "$1" --horizon 10 --alt-integral pi && $PY.level_attitude "$ALLIN_DATA/$1+ai-pi__all"*__10s.yaml
	else $PY.track score "$1" --T "$2" --alt-integral pi && $PY.path_attitude "$TRACK_DATA/$1__track_all"*"+ai-pi_fig8_T$2.yaml"; fi > "$L/test/log/$1__$2.log" 2>&1
	echo "$1 $2 rc=$? $(date '+%d/%m/%Y %H:%M')"
}
export -f one; export PY L
{ for k in fpid fgeo fwpid pidabp; do for t in 15 5.5 3.5 hold; do echo "$k $t"; done; done
  for k in fpid_nodrag fgeo_nodrag; do for t in 15 5.5 3.5; do echo "$k $t"; done; done; } | xargs -P 2 -L 1 bash -c 'one $0 $1'
echo "done"
