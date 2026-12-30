#!/bin/bash
# The last CIC-IoT choice, P against P48 (third run of each: flows 7777 and 7778). Luiz 30/12/2026: they fly once CTRL-208 is done and no other controller run is
# flying or queued (the DWC they used to wait for is held until closer to the paper). Waits for the four TEST reads of each CTRL-208 seed and for no controller training or
# launcher on two looks 5 minutes apart, then releases exactly these two flows with POST /resume, in id order. The other paused flows stay paused.
# If CTRL-208's launchers end without its three seeds it releases nothing. Stop: touch logs/ids/stop_release.
#   python3 scripts/detach_launch.py logs/ids/release_after_ctrl208.log "$PWD" -- /bin/bash scripts/ids_release_after_ctrl208.sh
set -uo pipefail
FLOWS="7777 7778"; ROOT=/Users/lacg/wnn; DATA=$ROOT/logs/controller/ctrl208/data/test; STOP=$ROOT/logs/ids/stop_release
DB="file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"; API=https://localhost:3000/api/flows
say() { echo "[ids-release] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
halt() { [ -e "$STOP" ] && { say "stopped by request, nothing released"; exit 0; }; }
# Luiz 28/12: IDS gets no core until the controller is done, so an armed controller launcher counts as busy too, also between two of its runs.
# The attitude lanes (ctrl170, ctrl192, ctrl193) never end by themselves and are left out.
launchers() { pgrep -lf '[s]cripts/(ctrl[0-9]+_|r3b_arms)' | grep -vE 'attitude' ; }
training() { pgrep -f 'teacher_free.rw_trai[n]' > /dev/null || [ -n "$(launchers)" ]; }
status() { sqlite3 "$DB" "select status || ' ' || coalesce(pause_requested, 0) from flows where id = $1"; }
say "armed, after CTRL-208"
while pgrep -f '[s]cripts/r3b_arms.sh 208' > /dev/null; do halt; sleep 60; done
for s in 1 2 3; do [ "$(ls "$DATA/ctrl208r3bqd_s${s}_15k__"*.yaml 2> /dev/null | wc -l)" -eq 4 ] || { say "FAIL: CTRL-208 ended without the four TEST reads of seed $s, nothing released"; exit 3; }; done
say "CTRL-208 done, waiting for an idle box"
idle=0; while [ "$idle" -lt 2 ]; do halt; if training; then idle=0; else idle=$((idle + 1)); fi; [ "$idle" -lt 2 ] && sleep 300; done
pgrep -f 'wnn.ram.experiments.worke[r]' > /dev/null || { say "FAIL: no IDS worker, nothing released"; exit 4; }
for f in $FLOWS; do
	case "$(status "$f")" in paused*) ;; *) say "FAIL: flow $f is '$(status "$f")', not paused"; exit 5;; esac
	curl -sk -m 30 -o /dev/null -w '%{http_code}' -X POST "$API/$f/resume" | grep -q '^20' || { say "FAIL: resume of $f refused"; exit 5; }
	say "released $f: $(status "$f")"
done
sleep 120; say "two minutes later: 7777 '$(status 7777)', 7778 '$(status 7778)' (second word must be 0)"
