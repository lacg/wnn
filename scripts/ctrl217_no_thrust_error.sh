#!/bin/bash
# CTRL-217 (docs/ctrl217_no_thrust_error_table.md): the TEST read WITHOUT the hover thrust error, for each 15 000 it memory of the stories below, as soon as its normal TEST read is
# complete. The one table shows an R3 seed from this read only. No training, no GPU, one process at a time, nice 15. A new R3 story: add it to STORIES (and restart the waiter).
#   scripts/detach_launch.py /dev/null REPO -- /bin/bash scripts/ctrl217_no_thrust_error.sh wait       waits for new seeds, looks every minute, until the stop file
#   scripts/ctrl217_no_thrust_error.sh now                                                            what is ready now, then ends
# Per memory: the gate (the same reader with the error ON repeats the published read on all four tasks, bit for bit), the four reads, their attitude columns.
# A failure is listed in `failed` and that memory is left alone until its line is taken out. Log: logs/controller/ctrl217/waiter.out. Stop before the next flight: touch logs/controller/ctrl217/stop
set -uo pipefail
STORIES="ctrl207 ctrl208 ctrl209 ctrl216 ctrl211 ctrl212"
MODE=${1:-}; case $MODE in now|wait) ;; *) echo "now or wait" >&2; exit 2 ;; esac
REPO=$(cd "$(dirname "$0")/.." && pwd); W=/Volumes/20260401-WDBlack-SN850X-2TB SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site118_path
C=/Users/lacg/wnn/logs/controller; L=$C/ctrl217 R=$C/ctrl210/reads HOLD=__all+pos-mocap__10s.yaml; mkdir -p "$L/gate" "$R"
export PYTHONPATH=$SITE:$REPO/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 CTRL210_DATA=$R
exec >> "$L/waiter.out" 2>&1
shopt -s nullglob
say() { echo "[ctrl217] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
OLD=$(cat "$L/pid" 2> /dev/null); [ -n "$OLD" ] && ps -p "$OLD" -o command= | grep -q ctrl217_no_thrust && { say "already running as $OLD"; exit 1; }
echo $$ > "$L/pid"
run() { (cd /tmp && exec nice -n 15 "$W/wnn/venv/bin/python" -m "$@" 2>&1) | grep --line-buffered -vE '^\[CTBR\]|^\[ctrl170-test'; return "${PIPESTATUS[0]}"; }
fail() { echo "$1" >> "$L/failed"; say "FAILED $1: $2"; }
stopped() { [ -e "$L/stop" ]; }
file_of() { [ "$2" = hold ] && echo "$R/$1__noerr+pos-mocap__10s.yaml" || echo "$R/$1__track_noerr+pos-mocap_fig8_T$2.yaml"; }
columns_of() { local k=path; [ "$2" = hold ] && k=level; echo "$R/${k}_attitude/$(basename "$(file_of "$1" "$2")")"; }
ready() {   # its four reads and their attitude columns are there; without the columns, 45 minutes after the last read
	local d=$1 n=$2 reads cols
	reads=("$d/$n"__*.yaml) cols=("$d"/{level,path}_attitude/"$n"__*.yaml)
	[ ${#reads[@]} -eq 4 ] && { [ ${#cols[@]} -eq 4 ] || [ -z "$(find "${reads[@]}" -mmin -45)" ]; }
}
finished() { local t; for t in hold 3.5 5.5 15; do [ -e "$(columns_of "$1" "$t")" ] || return 1; done; }
gate() {
	local t; [ -e "$L/gate/$1" ] && return 0
	for t in hold 3.5 5.5 15; do stopped && return 1; run wnn.control_bench.mismatch.no_thrust_error --name "$1" --task "$t" --parity || { fail "$1" "gate, $t"; return 1; }; done
	touch "$L/gate/$1"
}
read_memory() {
	local n=$1 t f k; say "$n"
	gate "$n" || return
	for t in hold 3.5 5.5 15; do
		stopped && return
		f=$(file_of "$n" "$t"); k=path; [ "$t" = hold ] && k=level
		[ -e "$f" ] || run wnn.control_bench.mismatch.no_thrust_error --name "$n" --task "$t" || { fail "$n" "read, $t"; return; }
		run "wnn.control_bench.scoring.${k}_attitude" "$f"; [ -e "$(columns_of "$n" "$t")" ] || { fail "$n" "attitude, $t"; return; }
	done
	say "$n read without the error"
}
pass() {
	local s h n
	for s in $STORIES; do for h in "$C/$s/data/test/"*"_15k$HOLD"; do
		n=$(basename "$h" "$HOLD"); stopped && return
		finished "$n" || grep -qxF "$n" "$L/failed" 2> /dev/null || { ready "$C/$s/data/test" "$n" && read_memory "$n"; }
	done; done
}
say "$MODE, pid $$, from $REPO, stories $STORIES"
while ! stopped; do pass; [ "$MODE" = now ] && break; sleep 60; done
stopped && say "stopped by request"
say "ended"
