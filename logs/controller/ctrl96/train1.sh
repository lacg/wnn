#!/bin/bash
# CTRL-96 (b)+(DR): retrain mlpa_s1 at its VAL-selected HP: base (repro spread), r2 (2x rounds), e4 (4x eps/round), dr (all-in ranges)
cd /Users/lacg/wnn/logs/controller/ctrl96
PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=2
tr() { nice -n 15 $PY probe.py train 1 a $1 > train_a_$1.log 2>&1; }
sc() { nice -n 15 $PY probe.py score 1 /Users/lacg/wnn/logs/controller/ctrl96/data/mlpa_s1__$1.npz raw $2 $3 2>&1 | grep '^\[ctrl96\]\|Error' ; }
( tr base; sc base all 10; sc base nom 5; tr r2; sc r2 all 10 ) > lane_t1.log &
( tr dr; sc dr all 10; sc dr nom 5; tr e4; sc e4 all 10 ) > lane_t2.log &
wait
echo DONE > train1.done
