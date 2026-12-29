#!/usr/bin/env bash
# SessionStart hook, source "compact" (Luiz 29/12/2026): the state of the machine right after a compaction, read and never changed, so that the
# session goes on from facts and not from the summary. Every part may fail without stopping the others; always exit 0.
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$(git -C "$here" rev-parse --path-format=absolute --git-common-dir 2> /dev/null)/.." 2> /dev/null && pwd) && cd "$root" || exit 0
L=logs/controller
cut_lines() { cut -c1-"${1:-170}"; }

echo "STATE OF THE MACHINE right after the compaction, $(TZ=America/New_York date '+%d/%m/%Y %H:%M:%S %Z'). Where the summary differs, this is right."
echo "The numbers waiting in it are not a message from Luiz. Check the next tick with CronList; if none is armed, arm it with the prompt in the summary."
echo
echo "## main"
git log main --format='%h %cd %s' --date=format:'%d/%m %H:%M' -6 | cut_lines
echo "not pushed: $(git rev-list --count origin/main..main 2> /dev/null) commits; src/wnn/control tree $(git rev-parse 'main:src/wnn/control' 2> /dev/null)"
echo "worktrees:"; git worktree list | sed 1d | cut_lines
echo
echo "## Launchers and waiters (PID, running for, command; the numbers after a lane are the PIDs it waits for)"
ps -axo pid,etime,command | grep -E '[/]bin/bash [^ ]*scripts/' | cut_lines
echo
echo "## Trainings now"
ps -axo pid,etime,command | grep -E '[c]ontrol_bench\.(teacher_free\.rw_train|rivals)' | grep -v '/usr/bin/time' | sed -E 's#/[^ ]*/(Python|python[0-9.]*) ##' | cut_lines 150
find "$L" -maxdepth 2 -name '*_s[0-9]*.out' -mmin -10 2> /dev/null | sort | while read -r f; do echo "$(basename "$f" .out): $(tail -1 "$f" | cut_lines 90)"; done
echo
echo "## Driver logs of the last 24 h, last two events each (lanes finished over 2 h ago left out)"
find "$L" -maxdepth 2 -name 'driver_*.out' -mmin -1440 2> /dev/null | sort | while read -r f; do
	tail -1 "$f" | grep -q ' done, ' && [ -z "$(find "$f" -mmin -120)" ] && continue   # finished more than 2 h ago
	echo "$(basename "$(dirname "$f")") $(basename "$f" .out):"; grep -E 'START|END|read on|REFUSED|FAILED|INCOMPLETE|armed|done' "$f" | tail -2 | cut_lines 150 | sed 's/^/  /'
done
echo
echo "## Stop files"; find "$L" -maxdepth 2 -name stop 2> /dev/null | sed 's/^/  /' | grep . || echo "  none"
echo
echo "## The one table, last printed $(cat "$L/tick/ctrl.since" 2> /dev/null): $(grep -c '│' "$L/tick/ctrl.txt" 2> /dev/null) lines in $L/tick/ctrl.txt; newest per-seed file: $(ls -t "$L"/tick/helpers/r3_test_per_seed_*.txt 2> /dev/null | head -1)"
exit 0
