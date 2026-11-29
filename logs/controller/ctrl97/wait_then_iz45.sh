#!/bin/bash
# CTRL-97 Amendment 2 (Luiz 29/11/2026): l2bnmiz s4 + s5 after CTRL-98 (their references are CTRL-98's l2bnmi s4/s5).
# Trigger = the CTRL-98 driver's own completion line ('Z Q98 DONE queue ['). NEVER write that literal in a line this
# waiter logs (a waiter that matches its own log line fires early — happened to the first CTRL-98 waiter).
# CTRL-98 abort / hold -> 'Q97b HOLD' and exit. Detached: nohup bash logs/controller/ctrl97/wait_then_iz45.sh > logs/controller/ctrl97/wait_iz45.out 2>&1 &
cd /Users/lacg/wnn || exit 1
RUNS=logs/controller/ctrl48/runs.log
log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
log "Q97b waiter armed (pid $$, ctrl97/wait_then_iz45.sh): l2bnmiz s4-s5 start after the CTRL-98 n=5 block is done and no controller running"
until grep -qE "Z Q98 DONE queue \[" $RUNS; do
	if grep -qE "Z Q98 (ABORT|HOLD):" $RUNS; then
		log "Q97b HOLD: the CTRL-98 block did not finish ($(grep -E 'Z Q98 (ABORT|HOLD):' $RUNS | tail -1 | cut -c1-200)); l2bnmiz s4-s5 not started"
		exit 1
	fi
	sleep 120
done
until ! pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" >/dev/null && ! pgrep -f "queue_(n[5]|i[z]).sh" >/dev/null; do sleep 120; done
log "Q97b start condition met (CTRL-98 block done, no controller running)"
Q97_QUEUE="l2bnmiz:4 l2bnmiz:5" bash logs/controller/ctrl97/queue_iz.sh
