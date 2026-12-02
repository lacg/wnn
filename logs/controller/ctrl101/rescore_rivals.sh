#!/bin/bash
# CTRL-101: re-run the classical tracking baselines that crashed at 14:37Z (score_rival returned 3 values; fixed).
# Same command/env as queue_track.sh score_track; same score lock so it never overlaps the driver's post-END scoring.
ROOT=/Users/lacg/wnn; RUNS=$ROOT/logs/controller/ctrl48/runs.log; VENV=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv
CTL=$ROOT/logs/controller/ctrl101; SPEC=mocap; PERIODS=15,5.5,3.5; PP=$ROOT/src; SLOCK=/tmp/c101q_score.lock
log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
score_track()
{
	local k=$1 cell=$2 out rc
	out=$(cd $CTL && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP RAYON_NUM_THREADS=2 nice -n 15 $VENV/bin/python track.py score $k --T $PERIODS --cell $cell 2>&1); rc=$?
	echo "rc=$rc: $(echo "$out" | grep '^\[track\]' | sed -E 's/^\[track\] +//; s/ +/ /g' | tr '\n' ';' | cut -c1-900)$([ $rc -eq 0 ] || echo " $(echo "$out" | tail -3 | tr '\n' ' ' | cut -c1-500)")"
}
until mkdir $SLOCK 2>/dev/null; do sleep 30; done
trap 'rmdir $SLOCK 2>/dev/null' EXIT
for c in all nom; do
	for k in mpcofA pid lqi; do log "C101Q BASELINE $k track $c (re-run, score_rival fix): $(score_track $k $c)"; done
done
log "C101Q BASELINE rivals re-run DONE"
