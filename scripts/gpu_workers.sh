#!/bin/bash
# How many of our GPU trainers may run at once: the oldest N processes matching PATTERN run, the others wait paused (SIGSTOP:
# nothing is lost, results do not change). N is read from FILE every 5 s, so `echo 2 > FILE` takes effect while they train.
# Every normal exit resumes them all; after a kill -9 of this script: pkill -CONT -f PATTERN. Ends with the DRIVER process.
#   (nohup scripts/gpu_workers.sh '[r]ivals.dwc_trainer' FILE DRIVER_PID > <log> 2>&1 < /dev/null &)
set -u
PATTERN=$1 FILE=$2 DRIVER=$3
trap 'pkill -CONT -f "$PATTERN"' EXIT
trap 'exit 0' INT TERM HUP
last=""
while kill -0 "$DRIVER" 2> /dev/null; do
	n=$(cat "$FILE" 2> /dev/null); [[ $n =~ ^[0-9]+$ ]] || n=1
	i=0 now="$n of"
	for p in $(pgrep -f "$PATTERN" | sort -n); do
		if [ $i -lt "$n" ]; then kill -CONT "$p" 2> /dev/null; now+=" $p"; else kill -STOP "$p" 2> /dev/null; now+=" ($p paused)"; fi
		i=$((i + 1))
	done
	[ "$now" = "$last" ] || echo "$(date '+%d/%m/%Y %H:%M:%S') allowed $now"
	last=$now; sleep 5
done
