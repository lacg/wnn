#!/bin/bash
# CTRL-205 (docs/ctrl205_model_mismatch_prereg.md): MPCOF tuned, CTRL-204's PID and geometric rows and the R3-B memories on drones that differ from the model. No training, no GPU, two reads at
# most at once with one core each, nice 20 (renice the script by 5, its reads add 15). Runs from a frozen copy of the committed code, so no checkout has to stay as it is:
#   git archive COMMIT src scripts experiments | tar -x -C $W/wnn7/src_ctrl205_fair ; the MPCOF test binary next to it as $W/wnn7/src_ctrl205_fair/b88_probe
#   python scripts/detach_launch.py LOG $W/wnn7/src_ctrl205_fair -- /bin/bash scripts/ctrl205_mismatch.sh
# A read on disk is skipped, so the same command resumes. Stop before the next read: touch /Users/lacg/wnn/logs/controller/ctrl205/stop
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO" || exit 2
renice 5 -p $$ > /dev/null 2>&1   # with the reads' own 15: 20, the level of the trainings beside them
W=/Volumes/20260401-WDBlack-SN850X-2TB SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site118_path
FAIR=$W/wnn7/site204_fairpid   # the wheel of CTRL-204's rows, same ABI
C=/Users/lacg/wnn/logs/controller; L=$C/ctrl205; mkdir -p "$L/data"
export PYTHONPATH=$SITE:$REPO/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 CTRL205_DATA=$L/data   # set here: a value left in the shell must not move the output
M=wnn.control_bench.mismatch
say() { echo "[ctrl205] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
run() { (cd /tmp && exec nice -n 15 "$W/wnn/venv/bin/python" -m "$@" 2>&1) | grep --line-buffered -vE '^\[CTBR\]|^\[ctrl170-test'; return "${PIPESTATUS[0]}"; }
one() {
	case $1 in *classical_read) export WNN_CTRL_SITE=$FAIR PYTHONPATH=$FAIR:$REPO/src ;; esac
	local rc=0; run "$@" || rc=$?
	case $rc in 0) ;; 3) touch "$L/stopped" ;; 2) echo "$*" >> "$L/failed"; say "DIFFERENT $*" ;; *) echo "$*" >> "$L/failed"; touch "$L/broken"; say "FAILED rc $rc $*" ;; esac
}
halt() { [ -e "$L/stopped" ] && { say "stopped by request, $1; remove $L/stop and start again to resume"; exit 0; }; return 0; }
[ "${1:-}" = one ] && { shift; one "$@"; exit 0; }
fly() { xargs -P 2 -L 1 "$REPO/scripts/ctrl205_mismatch.sh" one; }
if [ "${1:-}" = after ]; then   # after PID: wait for the launcher before this one, so there are never more than two reads
	say "armed, pid $$, waiting for the launcher $2 to end"
	while ps -p "$2" -o command= | grep -q ctrl205_mismatch; do sleep 30; done
fi
say "started, pid $$, from $REPO"; rm -f "$L/failed" "$L/broken" "$L/stopped"
printf '%s\n' "$M.mpcof_read --probe $REPO/b88_probe --parity" "$M.r3_read --story ctrl190 --seed 1 --parity" "$M.r3_read --story ctrl196 --seed 1 --parity" "$M.r3_read --story ctrl187 --seed 9 --parity" \
	"$M.classical_read --id fpid --parity" "$M.classical_read --id fgeo --parity" "$M.classical_read --id pidabp --parity" | fly
[ -e "$L/broken" ] && { say "a parity read did not run, nothing flown"; exit 1; }
[ -e "$L/failed" ] && { say "PARITY FAILED, nothing flown"; exit 2; }
halt "during the parity gate"
say "parity passed"
{
	echo "$M.mpcof_read --probe $REPO/b88_probe"
	for k in fpid fgeo pidabp; do echo "$M.classical_read --id $k"; done
	for s in 1 2 3 4 5 6 7 8 9; do for a in ctrl190 ctrl187; do echo "$M.r3_read --story $a --seed $s"; done; [ "$s" = 3 ] && echo "$M.r3_read --story ctrl196 --seed 1"; done
	for s in 1 2 3 4 5 6 7 8 9; do echo "$M.r3_read --story ctrl190 --seed $s --steady-command"; done
} | fly
halt "reads on disk are kept"
for s in 2 3; do [ -e "$C/ctrl196/data/hints/ctrl170r3b_s${s}__it15000.npz" ] && [ -e "$C/ctrl196/data/test/ctrl196r3bn_s${s}_15k__track_all+pos-mocap_fig8_T5.5.yaml" ] && echo "$M.r3_read --story ctrl196 --seed $s"; done | fly
halt "reads on disk are kept"
run $M.report > "$L/tables.txt"; run $M.chart "$L/curves.png"
say "done, failed: $(cat "$L/failed" 2> /dev/null | wc -l | tr -d ' ')"
