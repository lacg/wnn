#!/bin/bash
# CTRL-146 path-task reads, YAML-aware (docs/ctrl146_path_tasks_prereg.md, RATIFIED 11/12); live copy logs/controller/ctrl146/path_reads_yaml.sh. Replaces path_reads_armed.sh
# (launcher 23308, stopped on purpose 12/12): ctrl146 is merged and the controller wheel installed by deploy-1212
# (controller ABI 93), so this script merges / installs NOTHING. Launch it AFTER the deploy's 'DONE deploy-1212' line,
# detached (PPID 1):
#   /Users/lacg/wnn/wnn/bin/python /Users/lacg/wnn/scripts/detach_launch.py /Users/lacg/wnn/logs/controller/ctrl146/launcher.out \
#       /Users/lacg/wnn -- bash /Users/lacg/wnn/logs/controller/ctrl146/path_reads_yaml.sh
# Steps: wait for the deploy DONE line and for no controller scoring / training process; check the installed controller
# wheel (ABI >= 90, == the facade); FIGURE GATE (re-score cached figure-8 rows into a scratch dir, every field equal except
# wall_s / abi / gate; the gate globs the scratch YAML caches and FAILS when it finds none — never passes vacuously);
# then the shape reads, rivals first (mpcofB's row-A gate needs the mpcofA caches), the WNN arms, MLP s1.
# 'C146' lines in ctrl48/runs.log; '!!' = one tick line. The last line is 'C146 DONE' (the SF-PPO scoring waits for it).
set -u
cd /Users/lacg/wnn || exit 1
RUNS=logs/controller/ctrl48/runs.log; D=logs/controller/ctrl146; L=$D/run.log; mkdir -p "$D"
V=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
DEPLOY_LOG=logs/ids/deploy1212/deploy.log
GATE=/tmp/ctrl146_fig8_gate_yaml
export PYTHONPATH=/Users/lacg/wnn/src ALLIN_POS_SENSOR=mocap RAYON_NUM_THREADS=2
SHAPES=pentagram:0.5,pentagram:1,zigzag,poly,waypoints
say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) C146 $*" >> "$RUNS"; echo "$(TZ=America/New_York date '+%d/%m %H:%M') $*" >> "$L"; }
fail() { say "!! $*"; exit 1; }
say "armed (pid $$, YAML): after 'DONE deploy-1212' -> wheel check -> figure gate (YAML caches) -> shape reads"
# 'DONE deploy-1212' = complete; 'STOPPED after the restart' = the new stack is live, a later step (posts / data / push)
# needs a hand — the controller wheel is installed either way.
until grep -aqE "^[^ ]* (DONE deploy-1212|!! deploy-1212 STOPPED after the restart)" "$DEPLOY_LOG" 2>/dev/null; do
	grep -aq "deploy-1212 ABORTED" "$DEPLOY_LOG" 2>/dev/null && fail "deploy-1212 was ABORTED (old stack restored) — path reads not run"
	sleep 120
done
while pgrep -f "wnn.control_bench.scoring.trac[k]" > /dev/null || pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" > /dev/null \
	|| pgrep -f "wnn.control_bench.experimen[t]" > /dev/null || pgrep -f "wnn.control_bench.scoring.alli[n]" > /dev/null; do sleep 60; done
abi=$("$V" -c 'import ram_controller as c, wnn.control._accel as g; print(c.ABI_VERSION, g.EXPECTED_ABI)' 2>&1 | tail -1)
set -- $abi
{ [ "${1:-0}" = "${2:-x}" ] && [ "${1:-0}" -ge 90 ] 2>/dev/null; } || fail "controller wheel / facade ABI '$abi' (need equal and >= 90)"
say "controller ABI $1 ($(git rev-parse --short HEAD)); figure-8 gate"
# FIGURE GATE: the cached figure-8 rows re-score bit-identical under the installed wheel (scratch TRACK_DATA; the live
# caches are untouched). The live cache is read with ry.load, so a cache not yet converted (.json) reads the same.
rm -rf "$GATE"
for k in mpcofA l2bnmp_mocap_trpl2h5otb10_s1; do
	TRACK_DATA="$GATE" nice -n 15 "$V" -m wnn.control_bench.scoring.track score "$k" --T 5.5 >> "$L" 2>&1 || fail "figure gate: score $k"
done
"$V" - "$GATE" >> "$L" 2>&1 <<'EOF' || fail "figure gate: a figure-8 cache did not re-score bit-identical (or no YAML cache was found)"
import os, sys
from wnn.control_bench.scoring.track import reproduce_diff
from wnn.io import research_yaml as ry
gate = sys.argv[1]
live = "/Users/lacg/wnn/logs/controller/ctrl101/data"
caches = sorted(p for p in os.listdir(gate) if p.endswith(".yaml")) if os.path.isdir(gate) else []
if len(caches) < 2:   # one per controller scored above; zero = nothing was compared -> FAIL, never a vacuous pass
	print(f"figure gate: {len(caches)} YAML caches in {gate} (expected 2) — FAIL")
	sys.exit(1)
bad = 0
for name in caches:
	ref = os.path.join(live, name)
	if not ry.exists(ref):
		print(name, "no live cache to compare (yaml nor legacy json) — FAIL")
		bad += 1
		continue
	old = ry.load(ref)
	old.pop("trk_fail_abi", None)   # the backfill's provenance key, not a score
	d = reproduce_diff(old, ry.load(os.path.join(gate, name)))
	print(name, "OK" if not d else d)
	bad += bool(d)
print(f"figure gate: {len(caches)} caches compared, {bad} differ")
sys.exit(1 if bad else 0)
EOF
say "figure gate OK (mpcofA + TRPL2H5OTB10 s1 at T=5.5 re-score bit-identical under controller ABI $1); shape reads"
run() { nice -n 15 "$V" -m wnn.control_bench.scoring.track run --shape "$SHAPES" --controllers "$1" >> "$L" 2>&1 \
	&& say "shapes $1 OK" || say "!! shapes $1 rc=$? (see $L)"; }
for k in mpcofA pid lqi mpcofB; do run "$k"; done
# CTRL-148 (Luiz 13/12 07:00): the classical rows of the standard tables are their pi altitude-integral re-scores
# ('+ai-pi' caches; ctrl_seed_table prefers them) — fly them too, rivals first (mpcofB's row-A gate reads mpcofA's).
runai() { nice -n 15 "$V" -m wnn.control_bench.scoring.track run --shape "$SHAPES" --controllers "$1" --alt-integral pi >> "$L" 2>&1 \
	&& say "shapes $1 +ai-pi OK" || say "!! shapes $1 +ai-pi rc=$? (see $L)"; }
for k in mpcofA pid lqi mpcofB; do runai "$k"; done
for k in l2bnmp_mocap_trpl2h5otb10twtm_s1 l2bnmp_mocap_trpl2h5otb10twtm_s2 l2bnmp_mocap_trpl2h5otb10twtm_s3 \
	l2bnmp_mocap_trpl2h5otb10_s1 l2bnmp_mocap_trpl2h5otb10_s2 l2bnmp_mocap_trpl2h5otb10_s3 \
	l2bnmp_mocap_trpl2h5otb10twt_s1 l2bnmp_mocap_trpl2h5otb10twt_s2 l2bnmp_mocap_trpl2h5otb10twt_s3; do run "$k"; done
say "rivals + WNN shape reads done; MLP s1 next (~3.8 h)"
run mlptrc5_s1
say "DONE"
