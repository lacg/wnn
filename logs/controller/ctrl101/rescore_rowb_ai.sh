#!/bin/bash
# CTRL-103 Amendment 1 (Luiz 02/12 option 1): row B / B88 (+ A) re-scored with --alt-integral pole3 (report-only).
cd /Users/lacg/wnn/logs/controller/ctrl101
V=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python; SLOCK=/tmp/c101q_score.lock
RUNS=/Users/lacg/wnn/logs/controller/ctrl48/runs.log; log() { echo "$(date -u +%FT%TZ) C103Q $*" >> $RUNS; }
export ALLIN_POS_SENSOR=mocap PYTHONPATH=/Users/lacg/wnn/src RAYON_NUM_THREADS=3
until mkdir $SLOCK 2>/dev/null; do sleep 30; done
trap 'rmdir $SLOCK 2>/dev/null' EXIT
for c in all nom; do
	out=$(nice -n 15 $V track.py score mpcofB --T 15,5.5,3.5 --cell $c --alt-integral pole3 2>&1); rc=$?
	log "BASELINE mpcofB +ai-pole3 track $c (Amendment 1): rc=$rc: $(echo "$out" | grep '^\[track\]' | tr '\n' ';' | cut -c1-700)$([ $rc -eq 0 ] || echo " $(echo "$out" | tail -3 | tr '\n' ' ' | cut -c1-400)")"
done
