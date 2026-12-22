#!/bin/bash
# CTRL-172 EXPLORATORY pilot (s1-s5) on the GPU (prereg FROZEN v3 + A1 + A2): the gates, then the matrix in parallel
# lanes, then the unseal. Controller ABI 117; a NEW output folder (the spec's `out`), the CPU pilot's records stay where they are.
#   (nohup scripts/ctrl172_pilot_gpu.sh >> <out>/pilot.log 2>&1 < /dev/null &)   # subshell: reparents to PPID 1
# Lanes: the 15 trained controllers on Metal (3 processes, one per kind); B88 / MPCOF A / PID / LQI on the Rust CPU twin (6 threads);
# Crazyflow's Mellinger on the per-step loop, one process per task. Resumable: units on record are skipped.
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
V=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv-crazyflow/bin/python
SPEC=$REPO/experiments/controller/ctrl172_crossflow.yaml
REF=/Users/lacg/wnn/logs/controller/ctrl176
FLOWNPATHS=(src experiments/controller scripts/ctrl172_pilot_gpu.sh)
export PYTHONPATH=$REPO/src WNN_CTRL_PYTHON=$V RAYON_NUM_THREADS=8 ALLIN_DATA=$REF/allin TRACK_DATA=$REF/track
cd "$REPO" || exit 2
say() { echo "[ctrl172 gpu] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
die() { say "FAIL: $1"; exit "${2:-2}"; }
[ "$(git rev-parse --abbrev-ref HEAD)" = main ] || die "run from main (WNN-18)"
grep -q "^EXPECTED_ABI = 117$" src/wnn/control/_accel.py || die "main is not ABI 117"
[ -z "$(git status --porcelain --untracked-files=no -- "${FLOWNPATHS[@]}")" ] || die "dirty flown tree"
"$V" -c "import ram_controller as c, sys; sys.exit(0 if c.ABI_VERSION == 117 else 2)" || die "venv wheel != ABI 117"
grep -q "END ok" "$REF/rescore.log" || die "the ABI-117 reference (scripts/ctrl176_rescore.sh) is not complete"
pgrep -f '[c]rossflow.score' > /dev/null && die "another crossflow.score is alive"
[ "$(curl -sk 'https://localhost:3000/api/flows' | "$V" -c "import sys, yaml; d = yaml.safe_load(sys.stdin); print(sum(f['status'] == 'running' and f['name'].startswith('CTRL') is False for f in d))")" = 0 ] || die "an IDS flow is running: the GPU is IDS's (standing rule)"
OUT=$("$V" -c "import sys; from wnn.io import research_yaml as ry; print(ry.load(sys.argv[1])['out'])" "$SPEC")
mkdir -p "$OUT/lanes"
flown() { git log -1 --format=%H -- "${FLOWNPATHS[@]}"; }
FLOWN=$(flown)
say "flown commit $FLOWN (HEAD $(git rev-parse --short HEAD))"
score() { nice -n 10 "$V" -m wnn.control_bench.crossflow.score "$SPEC" "$@"; }
nice -n 10 "$V" -m wnn.control_bench.crossflow.gh1 "$SPEC" --jobs 10 || die "G-H1a"
nice -n 10 "$V" -m pytest -q -p no:cacheprovider tests/test_ctrl172_arm_b_pid_lqi.py tests/test_ctrl175_crossflow_gpu.py || die "arm-B / GPU gates"
score --determinism X1 l2bnmp_mocap_trpl2h5otb10twtmmg_s1 fig8_T3.5 99990101 || die "determinism"
say "gates PASS, matrix start"
names() { "$V" -c "import sys; from wnn.io import research_yaml as ry; print(','.join(k for k in ry.load(sys.argv[1])['controllers'] if k.startswith(tuple(sys.argv[2].split(',')))))" "$SPEC" "$1"; }
lane() {   # name, then the score.py arguments
	local n=$1; shift
	score "$@" > "$OUT/lanes/$n.log" 2>&1; local rc=$?
	say "lane $n rc=$rc"; return $rc
}
PIDS=()
for a in l2bnmp mlptrc5 mlptrsfr; do lane "metal_$a" --backend metal --controllers "$(names $a)" & PIDS+=($!); done
RAYON_NUM_THREADS=6 lane rivals --backend cpu --controllers "$(names mpcof,pid,lqi)" & PIDS+=($!)
for t in hold10 fig8_T15 fig8_T5.5 fig8_T3.5; do RAYON_NUM_THREADS=1 lane "mellinger_$t" --controllers mellinger --tasks "$t" & PIDS+=($!); done
rc=0; for p in "${PIDS[@]}"; do wait "$p" || rc=1; done
[ $rc -eq 0 ] || die "a lane failed (see $OUT/lanes)" 3
[ "$(flown)" = "$FLOWN" ] || die "the flown tree moved during the matrix" 3
score --unseal || die "unseal" 4
say "done"
