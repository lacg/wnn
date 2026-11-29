#!/bin/bash
# CTRL-96 round 3: latency dose-response (mlpc_s1, WNN), original mlpa_s1 VAL baseline, all-but-latency
cd /Users/lacg/wnn/logs/controller/ctrl96
PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=2
run() { nice -n 15 $PY probe.py score "$@" 2>&1 | grep '^\[ctrl96\]\|Error' ; }
( run 1 a raw all 10; run 1 wnn raw f_latency 5; for m in 1 2 4; do run 1 c raw lat$m 5; done ) > lane_f.log &
( for m in 6 8 12; do run 1 c raw lat$m 5; done; run 1 wnn raw lat12 5 ) > lane_g.log &
wait; echo DONE > lanes3.done
