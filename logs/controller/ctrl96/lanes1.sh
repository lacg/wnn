#!/bin/bash
# CTRL-96 round 1: mlpc_s1 (VAL) - clip test, horizon control, single factors. nice 15, 2 threads/lane.
cd /Users/lacg/wnn/logs/controller/ctrl96
PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=2
run() { nice -n 15 $PY probe.py score "$@" 2>&1 | grep '^\[ctrl96\]\|Error\|error' ; }
( run 1 c raw all 10; run 1 c clipT all 10; run 1 c raw nom 5 ) > lane_a.log &
( run 1 wnn raw all 10; run 1 c clipP all 10; run 1 c clipT nom 5; run 1 c clipP nom 5 ) > lane_b.log &
( for c in f_wear f_mass f_lag f_noise f_inertia f_latency nomf; do run 1 c raw $c 5; done ) > lane_c.log &
wait
echo DONE > lanes1.done
