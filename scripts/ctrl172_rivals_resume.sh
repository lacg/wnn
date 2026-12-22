#!/bin/bash
# CTRL-172 GPU pilot, 22/12/2026: finish the rivals lane, then the matrix. The lane stopped on its home gate at
# (H1, mpcofA, fig8_T15): alt_steady alone, 2.0e-5 m apart (the fast path sums it in f32, the per-step loop in f64; the
# tolerance is 1.8e-5 m there); scores, terminal states and crash classes are identical. Over all 80 home rival cells one
# more is over it: (H2, pid, fig8_T15). The gate stays as it is: these two fly the per-step loop (backend python), every other
# cell stays on the CPU twin under the same gate. Then: every lane rc=0, the flown tree unmoved, the unseal.
#   (nohup scripts/ctrl172_rivals_resume.sh <driver pid> >> <out>/pilot.log 2>&1 < /dev/null &)
set -u
DRIVER=$1
REPO=$(cd "$(dirname "$0")/.." && pwd)
V=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv-crazyflow/bin/python
OUT=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/crossflow_runs/ctrl172_gpu
REF=/Users/lacg/wnn/logs/controller/ctrl176
export PYTHONPATH=$REPO/src WNN_CTRL_PYTHON=$V ALLIN_DATA=$REF/allin TRACK_DATA=$REF/track
cd "$REPO" || exit 2
say() { echo "[ctrl172 gpu] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
die() { say "FAIL: $1"; exit "${2:-1}"; }
flown() { git log -1 --format=%H -- src experiments/controller scripts/ctrl172_pilot_gpu.sh; }
score() { nice -n 10 "$V" -m wnn.control_bench.crossflow.score "$REPO/experiments/controller/ctrl172_crossflow.yaml" "$@"; }
lane() {   # name, then the score.py arguments
	local n=$1; shift
	score "$@" > "$OUT/lanes/$n.log" 2>&1; local rc=$?
	say "lane $n rc=$rc"; return $rc
}
fast() {   # the CPU twin's cells, one lane after the other
	lane rivals_mpcofA_T15 --backend cpu --controllers mpcofA --tasks fig8_T15 --cells "$1" || return 1
	lane rivals_mpcofA --backend cpu --controllers mpcofA --tasks fig8_T5.5,fig8_T3.5 || return 1
	lane rivals_pid_T15 --backend cpu --controllers pid --tasks fig8_T15 --cells "$2" || return 1
	lane rivals_pid --backend cpu --controllers pid --tasks hold10,fig8_T5.5,fig8_T3.5 || return 1
	lane rivals_lqi --backend cpu --controllers lqi
}
FLOWN=$(flown); grep -q "flown commit $FLOWN " "$OUT/pilot.log" || die "the flown tree is not this pilot's" 2
cells() { "$V" -c "import sys; from wnn.io import research_yaml as ry; print(','.join(c for c in ry.load(sys.argv[1])['cells'] if c != sys.argv[2]))" experiments/controller/ctrl172_crossflow.yaml "$1"; }
A=$(cells H1); P=$(cells H2)
say "rivals resume (2 cells on the per-step loop)"
PIDS=()
RAYON_NUM_THREADS=1 lane rivals_loop_mpcofA --backend python --controllers mpcofA --tasks fig8_T15 --cells H1 & PIDS+=($!)
RAYON_NUM_THREADS=1 lane rivals_loop_pid --backend python --controllers pid --tasks fig8_T15 --cells H2 & PIDS+=($!)
RAYON_NUM_THREADS=5 fast "$A" "$P" & PIDS+=($!)
rc=0; for p in "${PIDS[@]}"; do wait "$p" || rc=1; done
[ $rc -eq 0 ] || die "a resumed rivals lane failed (see $OUT/lanes)" 3
while kill -0 "$DRIVER" 2> /dev/null; do sleep 10; done   # it ends with 'a lane failed' because of the first rivals lane
for n in metal_l2bnmp metal_mlptrc5 metal_mlptrsfr mellinger_hold10 mellinger_fig8_T15 mellinger_fig8_T5.5 mellinger_fig8_T3.5; do
	grep -q "lane $n rc=0 " "$OUT/pilot.log" || die "lane $n did not end with rc=0" 3
done
[ "$(flown)" = "$FLOWN" ] && [ -z "$(git status --porcelain --untracked-files=no -- src experiments/controller scripts/ctrl172_pilot_gpu.sh)" ] || die "the flown tree moved during the matrix" 3
score --unseal || die "unseal" 4
say "done"
