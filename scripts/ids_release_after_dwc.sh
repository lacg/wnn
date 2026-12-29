#!/bin/bash
# Luiz 28/12/2026: the last CIC-IoT choice, P against P48 (third run of each: flows 7777 and 7778), flies after the DWC 16k and once the
# box is idle (Luiz 29/12: the DWC's three ordinary-day seeds, scripts/ctrl219_dwc.sh, in place of the old conditions' s4 and s5). Waits for that launcher (PID argument) to end with all three seeds read on TEST and for no controller training or launcher to run on
# two looks 5 minutes apart, then releases exactly these two flows with POST /resume, in id order. The other paused flows stay paused.
# If the DWC ends without its three seeds it releases nothing. Stop: touch logs/ids/stop_release.
#   python3 scripts/detach_launch.py logs/ids/release_after_dwc.log "$PWD" -- /bin/bash scripts/ids_release_after_dwc.sh PID
set -uo pipefail
DWC=$1; FLOWS="7777 7778"; ROOT=/Users/lacg/wnn; DATA=$ROOT/logs/controller/ctrl219/data/test; STOP=$ROOT/logs/ids/stop_release
DB="file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"; API=https://localhost:3000/api/flows
say() { echo "[ids-release] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
halt() { [ -e "$STOP" ] && { say "stopped by request, nothing released"; exit 0; }; }
# Luiz 28/12: IDS gets no core until the controller is done, so an armed controller launcher counts as busy too, also between two of its runs.
# The attitude lanes (ctrl170, ctrl192, ctrl193) never end by themselves and are left out.
launchers() { pgrep -lf 'scripts/ctrl[0-9]+_' | grep -vE 'attitude' ; }
training() { pgrep -f 'teacher_free.rw_trai[n]' > /dev/null || [ -n "$(launchers)" ]; }
status() { sqlite3 "$DB" "select status || ' ' || coalesce(pause_requested, 0) from flows where id = $1"; }
say "armed, after DWC pid $DWC"
while kill -0 "$DWC" 2> /dev/null; do halt; sleep 60; done
for s in 1 2 3; do [ "$(ls "$DATA/mlpdayb1x_s${s}__"*.yaml 2> /dev/null | wc -l)" -eq 4 ] || { say "FAIL: the DWC ended without the four TEST reads of seed $s, nothing released"; exit 3; }; done
say "DWC done, waiting for an idle box"
idle=0; while [ "$idle" -lt 2 ]; do halt; if training; then idle=0; else idle=$((idle + 1)); fi; [ "$idle" -lt 2 ] && sleep 300; done
pgrep -f 'wnn.ram.experiments.worke[r]' > /dev/null || { say "FAIL: no IDS worker, nothing released"; exit 4; }
for f in $FLOWS; do
	case "$(status "$f")" in paused*) ;; *) say "FAIL: flow $f is '$(status "$f")', not paused"; exit 5;; esac
	curl -sk -m 30 -o /dev/null -w '%{http_code}' -X POST "$API/$f/resume" | grep -q '^20' || { say "FAIL: resume of $f refused"; exit 5; }
	say "released $f: $(status "$f")"
done
sleep 120; say "two minutes later: 7777 '$(status 7777)', 7778 '$(status 7778)' (second word must be 0)"
