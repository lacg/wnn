#!/bin/bash
# CTRL-100 block waiter (Luiz 30/11 ~19:05 EST). Waits for the controller ABI-75 install
# (/Volumes/20260401-WDBlack-SN850X-2TB/ctrl100/install_after_q99.sh): its flag-off PASS line AND its final line, no
# controller run, no CTRL-99 driver and no install script alive -> runs logs/controller/ctrl100/queue_mocap.sh in DRY
# mode against the installed ABI 75 -> only if DRY passes, exec's the driver (same detached process).
# The install's '!!' line, the install script exiting without its final line, or a failing DRY = ONE 'C100Q HOLD: why'
# line in runs.log and nothing launches. Never writes a literal it greps for (its own lines start 'C100Q ').
cd /Users/lacg/wnn || exit 1
RUNS=logs/controller/ctrl48/runs.log
CTL=logs/controller/ctrl100
log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
hold() { log "C100Q HOLD: $* — nothing launched"; exit 1; }
seen() { grep -qE "Z C100 $1" $RUNS; }
log "C100Q waiter armed (pid $$, ctrl100/arm_after_c100.sh): after the ABI-75 install's PASS + final line and no controller -> DRY -> the CTRL-100 mocap block"
until seen "flag-off check PASS: " && seen "DONE: "; do
	seen '!! ' && hold "the ABI-75 install failed (its '!!' line in runs.log); the controller stays on ABI 74"
	if ! pgrep -f "ctrl100/install_after_q9[9].sh" >/dev/null; then
		sleep 5
		seen "flag-off check PASS: " && seen "DONE: " && break
		seen '!! ' && hold "the ABI-75 install failed (its '!!' line in runs.log); the controller stays on ABI 74"
		hold "the ABI-75 install script is gone without its PASS + final line"
	fi
	sleep 60
done
until ! pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" >/dev/null && ! pgrep -f "queue_n1[0].sh" >/dev/null \
	&& ! pgrep -f "ctrl100/install_after_q9[9].sh" >/dev/null; do sleep 60; done
C100Q_DRY=1 bash $CTL/queue_mocap.sh > $CTL/dry.log 2>&1
rc=$?
[ $rc -eq 0 ] && tail -1 $CTL/dry.log | grep -q "^DRY OK (C100Q): 10 runs validated" \
	|| hold "DRY failed rc=$rc ($(tail -1 $CTL/dry.log | sed 's/^C100Q ABORT: //' | cut -c1-400)); see $CTL/dry.log"
log "C100Q DRY PASS on the installed ABI 75 ($(tail -1 $CTL/dry.log | cut -c1-200)); launching the driver"
exec bash $CTL/queue_mocap.sh
