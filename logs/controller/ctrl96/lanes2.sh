#!/bin/bash
# CTRL-96 round 2: saturating-activation MLP (the 2-hidden-layer Rust head cannot host an input-clip pre-layer).
cd /Users/lacg/wnn/logs/controller/ctrl96
PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=2
run() { nice -n 15 $PY probe.py score "$@" 2>&1 | grep '^\[ctrl96\]\|Error' ; }
( run 1 c sat99_5 all 10; run 1 c sat99_5 nom 5 ) > lane_d.log &
( run 1 c sat100 all 10; run 1 c sat100 nom 5 ) > lane_e.log &
wait
echo DONE > lanes2.done
