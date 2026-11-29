#!/bin/zsh
# CTRL-84: train + VAL-select + TEST-score ONE (arm, seed) MLP baseline (docs/ctrl84_mlp_baseline_prereg.md).
#
#   run_mlp.sh <a|b|c> <seed> [--dry-run]      (CTRL84_ALLIN_H overrides the all-in horizon)
#
# 1. mlp_baseline.py: DAgger (Rust rollouts, MLP forward in Rust; PyTorch fit) under the paired l2bnm sN
#    run's argv and training conditions (nominal-mass anchor, NO training spread), the 8-config HP grid,
#    selection on the 20 VAL units                                   -> <mlp_ids.DATA>/mlp<arm>_s<N>.npz
# 2. the selected head scored ONCE per read, through the WNN's own scorer call and gates:
#      all-in (PRIMARY): ctrl83/allin.py score -> ctrl93/long_score.py (G1, G2 plant identity with the
#        rivals, G5 T/W floor, steps reached)  -> <shared>/ctrl83/data/mlp<arm>_s<N>__all__<H>s.{npz,json}
#        (= what scripts/ctrl_seed_table.py --experiment all-in reads). H = 10 s = THE standard (Luiz 28/11 ~22:00 EST)
#        for arm c and anything new; arms a / b keep the 120 s read their 28/11 campaign was LAUNCHED with (Luiz: keep the
#        in-flight a/b runs identical) — their 10 s standard read is a separate allin.py score (default horizon 10),
#        done by ctrl84/after_ab_then_c.sh once the a/b campaign is DONE.
#      nom 2 s (reference): ctrl83/score_cell.py   -> <shared>/ctrl83/data/mlp<arm>_s<N>__nom.npz
# 3. one line per read in ctrl48/runs.log: "N84 MLP <id> ..." (TEST whole vector; report-only).
#
# Env: WNN_PY (python, default the wnn venv), CTRL84_SITE (PREPENDED to PYTHONPATH — optional, an UNPACKED
# wheel; never installed by this script). The src tree is ALWAYS this checkout's ($REPO/src). nice 15, CPU
# scorer. Never runs wnn.control.phased_ga as a process (argv); the run is a plain python driver.
set -euo pipefail
ARM=${1:?arm a|b|c}; SEED=${2:?seed 1..5}; DRY=${3:-}
H=${CTRL84_ALLIN_H:-10}   # all-in 10 s = THE standard for every arm (29/11 00:05 EST: the 120 s read for b was single-threaded, hours per seed, and no longer reported)
HERE=${0:A:h}
REPO=${HERE:h:h:h}
SHARED=/Users/lacg/wnn/logs/controller
PY=${WNN_PY:-/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python}
export PYTHONPATH="${CTRL84_SITE:+$CTRL84_SITE:}$REPO/src"
export WNN_CONTROLLER_GPU_EVAL=0
export ALLIN_DATA="$SHARED/ctrl83/data"
ID="mlp${ARM}_s${SEED}"
DATA=$(cd /tmp && $PY -c "import sys; sys.path.insert(0, '$HERE'); import mlp_ids; print(mlp_ids.DATA)")
LOG="$DATA/${ID}.log"
mkdir -p "$DATA" "$ALLIN_DATA"
# The facade (this tree's wnn.control._accel) must accept the wheel it imports (CTRL84_SITE first, else the venv's);
# importing _accel already asserts ABI_VERSION == EXPECTED_ABI (73 on ctrl-v73), so a stale wheel fails here.
ABI=$(cd /tmp && $PY -c "import ram_controller as c, wnn.control._accel as A; print(c.ABI_VERSION, A.EXPECTED_ABI, c.__file__)")
echo "[ctrl84] ram_controller ABI / facade EXPECTED_ABI / module: $ABI"
if [[ "${ABI%% *}" -lt 73 ]]; then echo "[ctrl84] ram_controller ABI ${ABI%% *} < 73 (the MLP + privileged ctrl-v73 build) on PYTHONPATH=$PYTHONPATH" >&2; exit 2; fi
ABI=${ABI%% *}
if [[ "$DRY" == "--dry-run" ]]; then
	nice -n 15 $PY "$HERE/mlp_baseline.py" --arm "$ARM" --seed "$SEED" --dry-run
	echo "[ctrl84] dry run (ABI $ABI): would then score $ID on all-in ${H} s (PRIMARY, ctrl83/allin.py -> $ALLIN_DATA) and nom 2 s (reference, ctrl83/score_cell.py)"
	exit 0
fi
nice -n 15 $PY "$HERE/mlp_baseline.py" --arm "$ARM" --seed "$SEED" 2>&1 | tee "$LOG"
# PRIMARY: all-in at $H s. allin.py skips a cached score; a gate failure exits non-zero (set -e stops here).
LINE=$(RAYON_NUM_THREADS=1 nice -n 15 $PY "$REPO/logs/controller/ctrl83/allin.py" score "$ID" --horizon $H 2>&1 | tee -a "$LOG" | tail -1)
echo "$LINE"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) N84 MLP $ID all-in ${H}s (PRIMARY; TEST, report-only, ABI $ABI): $LINE" >> "$SHARED/ctrl48/runs.log"
# Reference: nom (in-range TEST, 2 s).
OUT="$ALLIN_DATA/${ID}__nom.npz"
LINE=$(nice -n 15 $PY "$REPO/logs/controller/ctrl83/score_cell.py" "$ID" nom "$OUT" 2>&1 | tee -a "$LOG" | tail -1)
echo "$LINE"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) N84 MLP $ID cell nom (reference; TEST, report-only, ABI $ABI): $LINE" >> "$SHARED/ctrl48/runs.log"
