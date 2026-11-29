#!/bin/bash
# CTRL-98 start condition (Luiz 29/11/2026): start ctrl98/queue_n5.sh (l2bnmi / l2bnmp / l2bnmpi s4-s5) by itself once
#   (1) CTRL-97's WNN block (l2bnmiz s1-s3, ctrl97/queue_iz.sh) has logged 'Q97 DONE' in runs.log, and
#   (2) no controller is running (no phased_ga, no Q95 / Q97 driver).
# 'Q97 ABORT' or 'Q97 HOLD' -> logs 'Q98 HOLD' and exits without starting (one controller at a time; Luiz decides).
# Run detached (PPID 1): nohup bash logs/controller/ctrl98/wait_then_q98.sh > logs/controller/ctrl98/wait.out 2>&1 &
cd /Users/lacg/wnn || exit 1
RUNS=logs/controller/ctrl48/runs.log
log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
# The trigger is the driver's own line 'Q97 DONE queue [...]'. NEVER write that literal in a line this waiter logs:
# the first version matched its own "armed" line and started early (29/11 11:59 EST, stopped in preflight, nothing flew).
log "Q98 waiter armed (pid $$, ctrl98/wait_then_q98.sh): l2bnmi / l2bnmp / l2bnmpi s4-s5 start after the l2bnmiz block (CTRL-97 WNN) is done and no controller running"
until grep -qE "Z Q97 DONE queue \[" $RUNS; do
	if grep -qE "Z Q97 (ABORT|HOLD):" $RUNS; then
		log "Q98 HOLD: CTRL-97 WNN block did not finish ($(grep -E 'Z Q97 (ABORT|HOLD):' $RUNS | tail -1 | cut -c1-200)); CTRL-98 not started"
		exit 1
	fi
	sleep 120
done
until ! pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" >/dev/null && ! pgrep -f "queue_(p[i]|i[z]).sh" >/dev/null; do sleep 120; done
log "Q98 start condition met (l2bnmiz block done, no controller running)"
bash logs/controller/ctrl98/queue_n5.sh
