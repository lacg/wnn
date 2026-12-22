#!/bin/bash
# CTRL-172 amendment A3: train the two DWC rivals on the PILOT's seeds s1-s5 (registry/mlp_ids.py PAIRS['dwcp'], paired with
# TWTMMG sN), the CTRL-168 protocol unchanged: B1 = DAgger (4-config grid on s1-s3, pooled VAL pick, then fixed), then
# B2 = SAC at the declared 1M steps. On MPS (IDS is held); seeds of a step train together. Finished heads are skipped.
#   (nohup scripts/ctrl168_dwc_pilot_train.sh > <data>/train.log 2>&1 < /dev/null &)
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
V=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv-dwc/bin/python
DATA=/Users/lacg/wnn/logs/controller/ctrl168/data/pilot
export PYTHONPATH=$REPO/src RAYON_NUM_THREADS=3
cd "$REPO" || exit 2; mkdir -p "$DATA"
say() { echo "[ctrl168 pilot] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
"$V" -c "from wnn.control import _accel; import ram_controller as c, sys; sys.exit(0 if c.ABI_VERSION == 118 else 2)" || { say "FAIL: venv-dwc wheel != ABI 118"; exit 2; }
train() {   # arm, command, output that marks it finished, then the seeds
	local arm=$1 cmd=$2 mark=$3 s pids=() rc=0; shift 3
	for s in "$@"; do
		[ -e "$DATA/mlpdwcp${arm}_s$s$mark" ] && continue
		nice -n 10 "$V" -u -m wnn.control_bench.rivals.dwc_trainer "$cmd" --pair dwcp --seed "$s" --device mps > "$DATA/${arm}_s$s.log" 2>&1 & pids+=($!)
	done
	for s in ${pids[@]+"${pids[@]}"}; do wait "$s" || rc=1; done
	say "$arm seeds $* rc=$rc"; [ $rc -eq 0 ] || { say FAIL; exit 3; }
}
say "start $(git rev-parse --short HEAD)"
train b1 dagger __val.yaml 1 2 3
[ -e "$DATA/dwcb1_pick.yaml" ] || "$V" -m wnn.control_bench.rivals.dwc_trainer pick --pair dwcp || { say FAIL; exit 3; }
train b1 dagger .npz 4 5
train b2 sac .npz 1 2 3 4 5
say "done"
