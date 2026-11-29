#!/bin/bash
# CTRL-97 step 2: DR-train the three MLP arms for ONE seed (c, b, a), nice 15, CPU fit (torch threads 2).
#   nohup bash logs/controller/ctrl97/dr_lane.sh <seed> > /dev/null 2>&1 &
S=${1:?seed}
D=/Users/lacg/wnn/logs/controller/ctrl97
PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
export PYTHONPATH=/Users/lacg/wnn/src RAYON_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WNN_CONTROLLER_GPU_EVAL=0
cd /tmp || exit 1
for arm in c b a; do
	echo "$(date -u +%FT%TZ) dr_lane s$S START mlp${arm}dr_s$S" >> $D/lanes.log
	nice -n 15 $PY $D/mlp_dr.py $arm $S > $D/data/mlp${arm}dr_s$S.log 2>&1
	echo "$(date -u +%FT%TZ) dr_lane s$S END mlp${arm}dr_s$S rc=$? $(tail -1 $D/data/mlp${arm}dr_s$S.log | cut -c1-200)" >> $D/lanes.log
done
