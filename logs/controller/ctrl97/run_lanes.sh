#!/bin/bash
# CTRL-97 launcher: N scoring lanes (jobs97.py, one core each, nice 15) + the 3 DR-training lanes (dr_lane.sh).
#   nohup bash logs/controller/ctrl97/run_lanes.sh [N=5] > /dev/null 2>&1 &
N=${1:-5}
D=/Users/lacg/wnn/logs/controller/ctrl97
PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
cd /tmp || exit 1
for s in 1 2 3; do nohup bash $D/dr_lane.sh $s > /dev/null 2>&1 & done
for i in $(seq 1 $N); do
	PYTHONPATH=/Users/lacg/wnn/src nohup nice -n 15 $PY $D/jobs97.py lane L$i > $D/data/lane_L$i.out 2>&1 &
done
