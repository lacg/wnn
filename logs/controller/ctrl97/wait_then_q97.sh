#!/bin/bash
# CTRL-97 start condition (Luiz 29/11/2026): start ctrl97/queue_iz.sh (the WNN DR arm l2bnmiz) by itself once
#   (1) CTRL-95 has logged 'Q95 DONE' in runs.log, and
#   (2) no controller is running (no phased_ga, no Q95 driver).
# 'Q95 ABORT' -> logs 'Q97 HOLD' and exits without starting (one controller at a time; Luiz decides).
# Run detached (PPID 1): nohup bash logs/controller/ctrl97/wait_then_q97.sh > logs/controller/ctrl97/wait.out 2>&1 &
cd /Users/lacg/wnn || exit 1
RUNS=logs/controller/ctrl48/runs.log
log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
log "Q97 waiter armed (pid $$, ctrl97/wait_then_q97.sh): l2bnmiz s1-s3 start after 'Q95 DONE' and no controller running"
until grep -q "Q95 DONE" $RUNS; do
	if grep -q "Q95 ABORT" $RUNS; then
		log "Q97 HOLD: CTRL-95 logged an ABORT ($(grep 'Q95 ABORT' $RUNS | tail -1 | cut -c1-200)); CTRL-97 WNN DR not started"
		exit 1
	fi
	sleep 120
done
until ! pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" >/dev/null && ! pgrep -f "queue_p[i].sh" >/dev/null; do sleep 120; done
log "Q97 start condition met (Q95 DONE, no controller running)"
bash logs/controller/ctrl97/queue_iz.sh
