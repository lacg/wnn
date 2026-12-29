#!/bin/bash
# CTRL-210 (docs/ctrl210_no_thrust_error.md): the R3-B memories on the standard TEST without the random +-10 % error on the hover thrust. No training, no GPU. One process per lane, nice 15.
# From a frozen copy of the committed code:   git archive COMMIT src scripts | tar -x -C $W/wnn7/src_ctrl210
#   scripts/ctrl210_no_thrust_error.sh gate                                                       the parity gate, writes gate_passed
#   python scripts/detach_launch.py LOG $W/wnn7/src_ctrl210 -- /bin/bash scripts/ctrl210_no_thrust_error.sh lane      one lane; a second one shares the list, never start a third
# A read on disk, or claimed by the other lane, is skipped. A failed read is listed in `failed` and not repeated. Stop before the next read: touch /Users/lacg/wnn/logs/controller/ctrl210/stop
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO" || exit 2
W=/Volumes/20260401-WDBlack-SN850X-2TB SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site118_path
L=/Users/lacg/wnn/logs/controller/ctrl210; R=$L/reads; mkdir -p "$R" "$L/claims"
export PYTHONPATH=$SITE:$REPO/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 CTRL210_DATA=$R
say() { echo "[ctrl210] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
run() { (cd /tmp && exec nice -n 15 "$W/wnn/venv/bin/python" -m "$@" 2>&1) | grep --line-buffered -vE '^\[CTBR\]|^\[ctrl170-test'; return "${PIPESTATUS[0]}"; }
fly() {   # STORY REGISTRY SEED TASK
	local what=$4 f kind; f=$R/${2}_s${3}_15k__track_noerr+pos-mocap_fig8_T$4.yaml kind=path
	[ "$what" = hold ] && { f=$R/${2}_s${3}_15k__noerr+pos-mocap__10s.yaml; kind=level; }
	[ -e "$f" ] || run wnn.control_bench.mismatch.no_thrust_error --story "$1" --seed "$3" --task "$what" || { echo "$*" >> "$L/failed"; say "FAILED $*"; return; }
	run "wnn.control_bench.scoring.${kind}_attitude" "$f"
	[ -e "$R/${kind}_attitude/$(basename "$f")" ] || { echo "attitude $*" >> "$L/failed"; say "NO ATTITUDE $*"; }
}
case ${1:-} in
gate)
	for t in hold 3.5 5.5 15; do run wnn.control_bench.mismatch.no_thrust_error --story ctrl187 --seed 3 --task "$t" --parity || { say "GATE FAILED at $t"; exit 2; }; done
	touch "$L/gate_passed"; say "gate passed" ;;
lane)
	[ -e "$L/gate_passed" ] || { say "no gate_passed, nothing read"; exit 2; }
	say "lane started, pid $$, from $REPO"
	for s in 1 2 3 4 5 6 7 8 9; do for a in "ctrl196 ctrl196r3bn" "ctrl187 ctrl187r3bp" "ctrl190 ctrl190r3bt"; do
		[ "$s" -gt 3 ] && [ "${a%% *}" = ctrl196 ] && continue
		for t in hold 3.5 5.5 15; do
			[ -e "$L/stop" ] && { say "stopped by request"; exit 0; }
			mkdir "$L/claims/${a%% *}_s${s}_$t" 2> /dev/null || continue
			fly $a "$s" "$t"
		done
	done; done
	say "lane done, failed: $(cat "$L/failed" 2> /dev/null | wc -l | tr -d ' ')" ;;
*) echo "gate or lane" >&2; exit 2 ;;
esac
