#!/bin/bash
# CTRL-146 path-task reads (docs/ctrl146_path_tasks_prereg.md — score ONLY after its DRAFT rules are ratified).
# NOT armed by default. Arm it (detached, PPID 1) only after the prereg is ratified:
#   nohup setsid scripts/ctrl146_path_reads.sh > /dev/null 2>&1 &
# Steps: wait for the track-stable backfill to finish (TSTB DONE) and for no controller process; merge ctrl146-path-tasks
# into the live branch; install the controller wheel (ABI 90, swap-free: the IDS worker never imports it); FIGURE GATE
# (re-score cached figure-8 rows into a scratch dir under ABI 90, every field equal except wall_s / abi / gate); then
# the shape reads, rivals first (mpcofB's row-A gate needs the mpcofA caches), the WNN arms, MLP s1. '!!' = one tick line.
set -u
cd /Users/lacg/wnn || exit 1
RUNS=logs/controller/ctrl48/runs.log; D=logs/controller/ctrl146; L=$D/run.log; mkdir -p "$D"
V=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
export PYTHONPATH=/Users/lacg/wnn/src ALLIN_POS_SENSOR=mocap RAYON_NUM_THREADS=2
SHAPES=pentagram:0.5,pentagram:1,zigzag,poly,waypoints
say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) C146 $*" >> "$RUNS"; echo "$(TZ=America/New_York date '+%d/%m %H:%M') $*" >> "$L"; }
fail() { say "!! $*"; exit 1; }
say "armed (pid $$): after TSTB DONE -> merge ctrl146-path-tasks -> wheel ABI 90 -> figure gate -> shape reads"
until grep -aq "TSTB DONE" "$RUNS"; do sleep 120; done
while pgrep -f "wnn.control_bench.scoring.trac[k]" > /dev/null || pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" > /dev/null \
	|| pgrep -f "wnn.control_bench.experimen[t]" > /dev/null; do sleep 60; done
[ -z "$(git status --porcelain --untracked-files=no)" ] || fail "live tree has uncommitted changes"
git fetch -q origin || fail "git fetch"
git merge --no-edit origin/ctrl146-path-tasks >> "$L" 2>&1 || { git merge --abort; fail "merge of ctrl146-path-tasks conflicted"; }
git push -q origin HEAD >> "$L" 2>&1 || say "push failed (local only)"
( cd src/wnn/ram/strategies/accelerator && env -u CONDA_PREFIX VIRTUAL_ENV=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv \
	PATH=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin:$PATH nice -n 15 maturin develop --release -m controller/Cargo.toml ) >> "$L" 2>&1 \
	|| fail "controller wheel build"
[ "$("$V" -c 'import ram_controller as c; print(c.ABI_VERSION)')" = 90 ] || fail "controller wheel is not ABI 90"
say "merged + wheel ABI 90 ($(git rev-parse --short HEAD)); figure-8 gate"
# FIGURE GATE: the ABI-89 caches re-score bit-identical under ABI 90 (scratch TRACK_DATA; the live caches are untouched).
rm -rf /tmp/ctrl146_fig8_gate
for k in mpcofA l2bnmp_mocap_trpl2h5otb10_s1; do
	TRACK_DATA=/tmp/ctrl146_fig8_gate nice -n 15 "$V" -m wnn.control_bench.scoring.track score "$k" --T 5.5 >> "$L" 2>&1 || fail "figure gate: score $k"
done
"$V" - >> "$L" 2>&1 <<'EOF' || fail "figure gate: a figure-8 cache did not re-score bit-identical under ABI 90"
import glob, json, os, sys
from wnn.control_bench.scoring.track import reproduce_diff
bad = 0
for p in glob.glob("/tmp/ctrl146_fig8_gate/*.json"):
	old = json.load(open(os.path.join("/Users/lacg/wnn/logs/controller/ctrl101/data", os.path.basename(p))))
	old.pop("trk_fail_abi", None)   # the backfill's provenance key, not a score
	new = json.load(open(p))
	d = reproduce_diff(old, new)
	print(os.path.basename(p), "OK" if not d else d)
	bad += bool(d)
sys.exit(1 if bad else 0)
EOF
say "figure gate OK (mpcofA + base s1 at T=5.5 re-score bit-identical under ABI 90); shape reads"
run() { nice -n 15 "$V" -m wnn.control_bench.scoring.track run --shape "$SHAPES" --controllers "$1" >> "$L" 2>&1 \
	&& say "shapes $1 OK" || say "!! shapes $1 rc=$? (see $L)"; }
for k in mpcofA pid lqi mpcofB; do run "$k"; done
for k in l2bnmp_mocap_trpl2h5otb10_s1 l2bnmp_mocap_trpl2h5otb10_s2 l2bnmp_mocap_trpl2h5otb10_s3 \
	l2bnmp_mocap_trpl2h5otb10twt_s1 l2bnmp_mocap_trpl2h5otb10twt_s2 l2bnmp_mocap_trpl2h5otb10twt_s3 \
	l2bnmp_mocap_trpl2h5otb10twtm_s1 l2bnmp_mocap_trpl2h5otb10twtm_s2 l2bnmp_mocap_trpl2h5otb10twtm_s3; do run "$k"; done
say "rivals + WNN shape reads done; MLP s1 next (~3.8 h)"
run mlptrc5_s1
say "DONE"
