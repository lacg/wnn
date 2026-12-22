#!/bin/bash
# CTRL-172 EXPLORATORY pilot (s1-s5) on the GPU, group by group (prereg FROZEN v3 + A1-A3). A group = one arm's controller
# id prefix (the spec lists its seeds). For each group, in the order given:
#   1. wait until every seed's payload exists (the DWC heads: scripts/ctrl168_dwc_pilot_train.sh);
#   2. the group's reference on OUR simulator (scripts/ctrl176_rescore.sh), then the gates: G-H1a, the arm-B / GPU tests
#      (first group only), the determinism unit;
#   3. fly seed by seed on Metal (the CPU twin, bit-identical, while an IDS flow or the DWC training holds the GPU), and rebuild the readout
#      (<out>/readout_pilot.{txt,yaml}) after every seed.
#   (nohup scripts/ctrl172_pilot_gpu.sh GROUP... >> <out>/pilot.log 2>&1 < /dev/null &)   # subshell: reparents to PPID 1
# Resumable: units on record are skipped. The first flight (22/12/2026, ABI 117: TWTMMG, MLP, SF-PPO, the rivals, Mellinger)
# is this script at commit a9d0a0c24.
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
V=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv-crazyflow/bin/python
SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site118_main
SPEC=$REPO/experiments/controller/ctrl172_crossflow.yaml
REF=/Users/lacg/wnn/logs/controller/ctrl176
FLOWNPATHS=(src experiments/controller scripts/ctrl172_pilot_gpu.sh)
export PYTHONPATH=$REPO/src WNN_CTRL_PYTHON=$V RAYON_NUM_THREADS=8 ALLIN_DATA=$REF/allin TRACK_DATA=$REF/track
cd "$REPO" || exit 2
say() { echo "[ctrl172 gpu] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
die() { say "FAIL: $1"; exit "${2:-2}"; }
[ $# -gt 0 ] || die "name the group(s) to fly"
OUT=$("$V" -c "import sys; from wnn.io import research_yaml as ry; print(ry.load(sys.argv[1])['out'])" "$SPEC")
mkdir -p "$OUT/lanes"
score() { nice -n 10 "$V" -m wnn.control_bench.crossflow.score "$SPEC" "$@"; }
flown() { git log -1 --format=%H -- "${FLOWNPATHS[@]}"; }
clean() { [ -z "$(git status --porcelain --untracked-files=no -- "${FLOWNPATHS[@]}")" ]; }
ids_idle() { [ "$(curl -sk 'https://localhost:3000/api/flows' | "$V" -c "import sys, yaml; d = yaml.safe_load(sys.stdin); print(sum(f['status'] == 'running' and f['name'].startswith('CTRL') is False for f in d))")" = 0 ]; }
gpu_free() { ids_idle && ! pgrep -f "[c]trl168_dwc_pilot_train" > /dev/null; }
seeds_of() { "$V" -c "import sys; from wnn.io import research_yaml as ry; print(' '.join(k for k in ry.load(sys.argv[1])['controllers'] if k.startswith(sys.argv[2] + '_s')))" "$SPEC" "$1"; }
missing() { "$V" -c "import os, sys; from wnn.control_bench.registry import mlp_ids as M; print(sum(M.is_mlp(k) and not os.path.exists(M.payload_path(k)) for k in sys.argv[1:]))" "$@"; }
lane() {   # name, then the score.py arguments
	local n=$1; shift
	score "$@" > "$OUT/lanes/$n.log" 2>&1; local rc=$?
	say "lane $n rc=$rc"; return $rc
}
readout() {
	nice -n 10 "$V" -m wnn.control_bench.crossflow.table "$SPEC" --yaml "$OUT/readout_next.yaml" > "$OUT/readout_next.txt" 2>> "$OUT/readout.err" \
		&& mv "$OUT/readout_next.txt" "$OUT/readout_pilot.txt" && mv "$OUT/readout_next.yaml" "$OUT/readout_pilot.yaml" || say "readout not rebuilt (see readout.err)"
}
fly_group() {
	local g=$1 ks k f backend; ks=$(seeds_of "$g"); [ -n "$ks" ] || die "no controller $g in the spec"
	until [ "$(missing $ks)" = 0 ]; do sleep 60; done
	[ "$(git rev-parse --abbrev-ref HEAD)" = main ] || die "run from main (WNN-18)"
	clean || die "dirty flown tree"
	"$V" -c "from wnn.control import _accel; import ram_controller as c, sys; sys.exit(0 if c.ABI_VERSION == 118 else 2)" || die "venv wheel != ABI 118"
	pgrep -f '[c]rossflow.score' > /dev/null && die "another crossflow.score is alive"
	f=$(flown); say "flown commit $f (HEAD $(git rev-parse --short HEAD))"
	gpu_free && export RESCORE_GPU=2 || export RESCORE_GPU=0
	ALLIN_ONLY="$ks" scripts/ctrl176_rescore.sh "$SITE" "$V" "$REF" || die "reference re-score of $g"
	nice -n 10 "$V" -m wnn.control_bench.crossflow.gh1 "$SPEC" --controllers "${ks// /,}" --jobs 10 || die "G-H1a"
	[ -n "$TESTED" ] || nice -n 10 "$V" -m pytest -q -p no:cacheprovider tests/test_ctrl172_arm_b_pid_lqi.py tests/test_ctrl175_crossflow_gpu.py || die "arm-B / GPU gates"
	TESTED=1
	score --determinism X1 "${ks%% *}" fig8_T3.5 99990101 || die "determinism"
	say "gates PASS, matrix start"
	for k in $ks; do
		backend=metal; gpu_free || backend=cpu
		lane "${backend}_$k" --backend "$backend" --controllers "$k" || die "a lane failed (see $OUT/lanes)" 3
		[ "$(flown)" = "$f" ] && clean || die "the flown tree moved during $k" 3
		readout
	done
}
TESTED=
for g in "$@"; do fly_group "$g"; done
say "done"
