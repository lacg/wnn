#!/bin/bash
# IDS-94 batch 2 waiter (prereg docs/ids_unswt_gw_ab_transfer_prereg.md §4.2): when BOTH new unswt E hosts
# are completed, validate then post G, RA, RW, ABt, At on each (10 graft-only flows, FIFO at the back of the queue).
# Usage: batch2_waiter.sh <H24 flow id> <H25 flow id>. Log: logs/ids/ids94/batch2_waiter.log ; '!!' = needs a human.
cd /Users/lacg/wnn || exit 1
DB="file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"; PY="wnn/bin/python"; export PYTHONPATH=$PWD/src
H24=$1; H25=$2
log(){ echo "$(date '+%d/%m/%Y %H:%M %Z') $*"; }
wait_done(){ while :; do s=$(sqlite3 "$DB" "select status from flows where id=$1"); [ "$s" = completed ] && return 0
	case "$s" in failed|cancelled|"") log "!! host flow $1 is '$s' - batch 2 NOT posted"; return 1;; esac; sleep 120; done; }
[ -n "$H24" ] && [ -n "$H25" ] || { log "!! usage: batch2_waiter.sh <H24> <H25>"; exit 2; }
log "armed: waiting for hosts r20424=$H24 r20425=$H25 (pid $$)"
wait_done "$H24" || exit 2; log "$H24 (r20424) completed"
wait_done "$H25" || exit 2; log "$H25 (r20425) completed"
ARGS="--batch 2 --host 20424=$H24 --host 20425=$H25 --quiet"
out=$($PY scripts/ids94_queue_flows.py $ARGS 2>&1); rc=$?; log "validation (dry run) rc=$rc"; echo "$out"
if [ $rc -ne 0 ] || [ "$(echo "$out" | grep -c '^OK ')" != 10 ]; then log "!! batch 2 validation failed - nothing posted"; exit 3; fi
out=$($PY scripts/ids94_queue_flows.py $ARGS --post 2>&1); rc=$?; echo "$out"
n=$(echo "$out" | grep -c '^POSTED ')
if [ $rc -ne 0 ] || [ "$n" != 10 ]; then log "!! batch 2 post incomplete (rc=$rc, posted $n of 10)"; exit 4; fi
log "DONE batch 2: 10 flows posted and queued"
