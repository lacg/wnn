#!/bin/bash
# CTRL-97 Amendment 3 (Luiz 29/11/2026): the stacked arm l2bnmpiz (DR + privileged teacher) s1-s3 after l2bnmiz s4-s5,
# then s4-s5 ONLY if ctrl97/stack_rule.py passes (no worse than the worse parent on every column).
# Trigger = the driver's own completion line for the s4-s5 queue (exact queue text: earlier 'Q97 DONE' lines exist).
# NEVER write a trigger literal in a line this waiter logs. Detached via scripts/detach_launch.py.
cd /Users/lacg/wnn || exit 1
RUNS=logs/controller/ctrl48/runs.log
log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
idle() { ! pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" >/dev/null && ! pgrep -f "queue_(n[5]|i[z]).sh" >/dev/null; }
log "Q97c waiter armed (pid $$, ctrl97/wait_then_pz.sh): l2bnmpiz s1-s3 after the l2bnmiz s4-s5 queue is done, s4-s5 only if stack_rule passes"
START=$(wc -l < $RUNS)
until grep -qE "Z Q97 DONE queue \[l2bnmiz:4 l2bnmiz:5\]" $RUNS; do
	if tail -n +$START $RUNS | grep -qE "Z Q97 ABORT:|Z Q97b HOLD:|Z Q98 (ABORT|HOLD):"; then
		log "Q97c HOLD: an upstream block stopped ($(tail -n +$START $RUNS | grep -E 'Z Q97 ABORT:|Z Q97b HOLD:|Z Q98 (ABORT|HOLD):' | tail -1 | cut -c1-200)); l2bnmpiz not started"
		exit 1
	fi
	sleep 120
done
until idle; do sleep 120; done
log "Q97c start condition met (l2bnmiz s4-s5 done, no controller running): l2bnmpiz s1-s3"
Q97_QUEUE="l2bnmpiz:1 l2bnmpiz:2 l2bnmpiz:3" bash logs/controller/ctrl97/queue_iz.sh || { log "Q97c HOLD: the l2bnmpiz s1-s3 queue exited non-zero; s4-s5 not started"; exit 1; }
r=$(/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python logs/controller/ctrl97/stack_rule.py); rc=$?
log "Q97c RULE $r (rc=$rc)"
[ $rc -eq 0 ] || { log "Q97c STOP: l2bnmpiz stays at n=3 (rule not met); nothing more queued"; exit 0; }
until idle; do sleep 120; done
Q97_QUEUE="l2bnmpiz:4 l2bnmpiz:5" bash logs/controller/ctrl97/queue_iz.sh
