#!/bin/zsh
# CTRL-84 waiter (Luiz 28/11 ~22:00 EST): MLP arm (c) = compact-memory matched (2 x 366, docs/ctrl84_mlp_baseline_prereg.md)
# runs AFTER the in-flight a/b loop. Detached; nice 15; never touches the a/b loop or the WNN queue.
#   1. wait for "CTRL-84 MLP campaign DONE" in ctrl48/runs.log (the a/b loop's last line; polled every 60 s)
#   2. the 10 s standard read of the a/b heads (they were scored at 120 s, their launched read): allin.py score
#      mlp{a,b}_s{1,2,3} --horizon 10 (cached ones skip) -> "N84 MLP <id> all-in 10s (standard re-score ...)" lines
#   3. run_mlp.sh c 1..3 (train + VAL-select + all-in 10 s + nom 2 s), then "CTRL-84 MLP (c) DONE"
# If the a/b loop exits non-zero it never writes its DONE line: this waiter then waits forever (kill it by PID).
set -uo pipefail
HERE=${0:A:h}
SHARED=/Users/lacg/wnn/logs/controller
RUNS=$SHARED/ctrl48/runs.log
PY=${WNN_PY:-/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python}
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> $RUNS }
until grep -q 'CTRL-84 MLP campaign DONE' $RUNS; do sleep 60; done
log "CTRL-84 MLP (c) waiter: a/b campaign DONE seen -> a/b 10 s standard re-score, then run_mlp.sh c 1..3"
for A in a b; do
	for S in 1 2 3; do
		ID=mlp${A}_s$S
		LINE=$(cd /tmp && PYTHONPATH=/Users/lacg/wnn/src ALLIN_DATA=$SHARED/ctrl83/data RAYON_NUM_THREADS=1 nice -n 15 \
			$PY $SHARED/ctrl83/allin.py score $ID --horizon 10 2>&1 | tail -1)
		log "N84 MLP $ID all-in 10s (standard re-score; TEST, report-only): rc=$? ${LINE:-cached}"
	done
done
for S in 1 2 3; do
	zsh $HERE/run_mlp.sh c $S || { log "CTRL-84 MLP (c) FAIL at s$S rc=$?"; exit 1; }
done
log "CTRL-84 MLP (c) DONE"
