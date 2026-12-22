#!/bin/bash
# CTRL-172 pilot matrix split over N scorer processes (Luiz 21/12/2026). Takes over from the serial matrix step of
# scripts/ctrl172_pilot.sh AFTER its gates, on the SAME flown commit (this file is not a flown path).
# A job = one (controller, task): score.py flies every cell of it and skips the units already on record, so a job
# never shares a record file with another one and a takeover repeats nothing. Then one completeness pass and the unseal.
#   (nohup scripts/ctrl172_pilot_split.sh >> <out>/pilot.log 2>&1 < /dev/null &)
# Live controls in <out>/split/: `workers` = the number of processes (re-read every 10 s); `stop` = start no new job.
# It starts nothing while another crossflow.score is alive (start this first, then stop the serial scorer).
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
V=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv-crazyflow/bin/python
SPEC=$REPO/experiments/controller/ctrl172_crossflow.yaml
OUT=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/crossflow_runs/ctrl172
S=$OUT/split
export PYTHONPATH=$REPO/src WNN_CTRL_PYTHON=$V RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-8}
cd "$REPO"
say() { echo "[ctrl172 split] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
flown() { git log -1 --format=%H -- src experiments/controller scripts/ctrl172_pilot.sh; }
mkdir -p "$S/done" "$S/logs"
[ -f "$S/workers" ] || echo 3 > "$S/workers"
FLOWN=$(flown)
grep -q "^commit: ['\"]*$FLOWN" "$OUT/gates/determinism.yaml" || { say "FAIL: the gates are not on the flown commit $FLOWN"; exit 2; }
[ -z "$(git status --porcelain --untracked-files=no -- src experiments/controller scripts/ctrl172_pilot.sh)" ] || { say "FAIL: dirty flown tree"; exit 2; }
say "waiting for the serial scorer to end"
while pgrep -f '[c]ontrol_bench.crossflow.score' > /dev/null; do sleep 1; done
JOBS=()
while read -r j; do JOBS+=("$j"); done < <("$V" -c "
import sys; from wnn.io import research_yaml as ry
s = ry.load(sys.argv[1]); print('\n'.join(f'{k} {t}' for k in s['controllers'] for t in s['tasks']))" "$SPEC")
[ "${#JOBS[@]}" -gt 0 ] || { say "FAIL: no jobs"; exit 2; }
say "start: ${#JOBS[@]} jobs, flown commit $FLOWN"
job() {   # controller task
	nice -n 10 "$V" -m wnn.control_bench.crossflow.score "$SPEC" --controllers "$1" --tasks "$2"
	local rc=$?
	if [ $rc -eq 0 ]; then touch "$S/done/$1__$2"; say "job $1 $2 done"; else touch "$S/stop"; say "job $1 $2 FAIL rc=$rc"; fi
}
PIDS=(); next=0
while :; do
	live=()
	for p in ${PIDS[@]+"${PIDS[@]}"}; do kill -0 "$p" 2> /dev/null && live+=("$p"); done
	PIDS=(${live[@]+"${live[@]}"})
	want=$(cat "$S/workers")
	while [ "${#PIDS[@]}" -lt "$want" ] && [ "$next" -lt "${#JOBS[@]}" ] && [ ! -e "$S/stop" ]; do
		[ "$(flown)" = "$FLOWN" ] || { touch "$S/stop"; say "FAIL: the flown tree moved"; break; }
		read -r k t <<< "${JOBS[$next]}"; next=$((next + 1))
		say "job $k $t start"
		job "$k" "$t" &
		PIDS+=("$!")
	done
	[ "${#PIDS[@]}" -eq 0 ] && { [ "$next" -ge "${#JOBS[@]}" ] || [ -e "$S/stop" ]; } && break
	sleep 10
done
[ -e "$S/stop" ] && { say "stopped before the matrix was complete"; exit 3; }
nice -n 10 "$V" -m wnn.control_bench.crossflow.score "$SPEC" --unseal || { say "unseal FAIL"; exit 4; }
echo "[ctrl172 pilot] done $(date '+%d/%m/%Y %H:%M %Z')"
