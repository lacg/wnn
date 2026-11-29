#!/bin/bash
# CTRL-95 start condition (Luiz 29/11/2026): start ctrl95/queue_pi.sh by itself once
#   (1) the l2bnmp s1 re-fly has an END line in runs.log,
#   (2) its all-in 10 s score has landed (ctrl83/data/l2bnmp_s1__all__10s.json carries pos_ok),
#   (3) no controller is running (no phased_ga, no Q94 driver).
# END rc != 0 -> logs 'Q95 HOLD' and exits without starting (the re-fly did not confirm).
# Run detached (PPID 1): nohup bash logs/controller/ctrl95/wait_then_queue.sh > logs/controller/ctrl95/wait.out 2>&1 &
cd /Users/lacg/wnn || exit 1
RUNS=logs/controller/ctrl48/runs.log
TAG=C-S2-d_wposx2_a73_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_full_s1
J=logs/controller/ctrl83/data/l2bnmp_s1__all__10s.json
log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
# only the END after the LAST START of the tag (the first l2bnmp s1 flight ENDed rc=1 before the re-fly)
end_line() { awk -v t="$TAG" 'index($0, "START " t " ") {e = ""} index($0, "END " t " rc=") {e = $0} END {print e}' $RUNS; }
until [ -n "$(end_line)" ]; do sleep 120; done
case "$(end_line)" in
	*" rc=0 "*) ;;
	*) log "Q95 HOLD: l2bnmp s1 re-fly END is not rc=0 ($(end_line | grep -oE 'rc=[0-9]+')); CTRL-95 not started"; exit 1;;
esac
until grep -q '"pos_ok"' $J 2>/dev/null && ! pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" >/dev/null && ! pgrep -f "queue_v7[3]" >/dev/null; do sleep 120; done
log "Q95 start condition met (l2bnmp s1 END rc=0, all-in 10 s landed, no controller running)"
bash logs/controller/ctrl95/queue_pi.sh
