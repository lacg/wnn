#!/bin/bash
# CTRL-181: the largest DWC (dwc_trainer --arm b1x) on the paper seeds s1-s5, one at a time on the GPU, each scored on TEST
# right after its training. Starts after the CTRL-172 Crazyflow launcher (PID argument) has ended; each seed waits for its
# paired run, no IDS flow, and 38 GB available (it needs about 20 to 28; the memory watchdog acts below 10; 40 until 27/12, when the idle box held at 38.9) AFTER the memory a
# paper run still takes up to its 11 GB peak: in the gap between two runs the box shows 40 to 44 GB that the next run needs. Finished seeds are skipped. Stop before the next seed:
# touch logs/controller/ctrl168/data/stop_b1x.
#   (nohup scripts/ctrl181_dwc_large.sh PID > logs/controller/ctrl168/data/b1x.log 2>&1 < /dev/null &)
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); AFTER=$1
VD=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv-dwc/bin/python V=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
LOGS=/Users/lacg/wnn/logs/controller; DATA=$LOGS/ctrl168/data; RUNS=$LOGS/ctrl48
SNAPS=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/ctrl181_snapshots   # about 100 GB while a fold trains, emptied after it
export PYTHONPATH=$REPO/src WNN_CONTROLLER_GPU_EVAL=0
say() { echo "[ctrl181] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
ready() {   # the paired run is finished, IDS idle, memory free
	ls "$RUNS"/*_ps167_twtmmg_bin_full_s"$1".done > /dev/null 2>&1 && ! pgrep -f '[-]m wnn.ram.experiments.flow_runne[r] ' > /dev/null &&
		"$V" -c 'import sys
from wnn.control_bench.experiment import host_guard as H
rss = [float(l) / 1048576 for l in sys.argv[1].split()]                    # the flying paper run, GB
grow = max(0.0, 11.0 - sum(rss)) if H._count("[c]ontrol_bench.experiment ") else 0.0   # what it (or the next one) still takes
sys.exit(H.avail_gb() - grow < 38)' "$(pgrep -f 'Python -u -m wnn.control.phased_g[a]' | xargs -I{} ps -o rss= -p {})"
}
score() {   # the paper set's reads and caches, in the one shared scoring slot
	ALLIN_DATA=$LOGS/ctrl176/allin TRACK_DATA=$LOGS/ctrl176/track ALLIN_POS_SENSOR=mocap RAYON_NUM_THREADS=2 nice -n 10 "$V" - "$1" "$LOGS/registry/scoring.lock" <<'PY'
import subprocess, sys
from pathlib import Path
from wnn.control_bench.experiment import host_guard as H
k, lock = sys.argv[1], Path(sys.argv[2])
S, sensor = "wnn.control_bench.scoring.", ["--horizon", "10", "--pos-sensor", "mocap"]
steps = [["allin", "score", k] + sensor, ["allin_pos", k, "--horizon", "10"]]
steps += [["track", "score", k, "--T", "15,5.5,3.5", "--cell", c] for c in ("all", "nom")]
with H.scoring_slot(lock):
	rc = [subprocess.run([sys.executable, "-m", S + s[0]] + s[1:], cwd="/tmp").returncode for s in steps]
sys.exit(any(rc))
PY
}
cd "$REPO" || exit 2
"$VD" -c "from wnn.control import _accel; import ram_controller as c, sys; sys.exit(0 if c.ABI_VERSION == 118 else 2)" || { say "FAIL: venv-dwc wheel != ABI 118"; exit 2; }
say "armed, after pid $AFTER"
while kill -0 "$AFTER" 2> /dev/null; do sleep 60; done
for s in 1 2 3 4 5; do
	k=mlpdwcb1x_s$s
	if [ ! -e "$DATA/$k.npz" ]; then
		until ready "$s"; do sleep 120; done
		[ -e "$DATA/stop_b1x" ] && { say "stopped before $k"; exit 0; }
		say "train $k"; t0=$SECONDS
		nice -n 10 "$VD" -u -m wnn.control_bench.rivals.dwc_trainer dagger --arm b1x --seed "$s" --device mps --snapshot-root "$SNAPS" > "$DATA/b1x_s$s.log" 2>&1 || { say "FAIL: training $k"; exit 3; }
		echo "$(date -u '+%Y-%m-%dT%H:%M:%SZ') MLP $k TRAIN done ($(( (SECONDS - t0) / 60 )) min)" >> "$RUNS/runs.log"
	fi
	[ -e "$DATA/$k.scored" ] && continue
	say "score $k"; score "$k" > "$DATA/score_$k.out" 2>&1 || { say "FAIL: scoring $k"; exit 3; }
	touch "$DATA/$k.scored"; say "scored $k"
done
say "done"
