#!/bin/zsh
# CTRL-84: train + VAL-select + TEST-score ONE (arm, seed) MLP baseline (docs/ctrl84_mlp_baseline_prereg.md).
#
#   run_mlp.sh <a|b> <seed> [--dry-run]
#
# 1. mlp_baseline.py: DAgger (Rust rollouts, MLP forward in Rust; PyTorch fit) under the paired
#    l2bnmw sN run's argv AND its training spread (wear +-30 %, lag U(0.15, 0.30) s, nominal-mass
#    anchor), the 8-config HP grid, selection on the 20 VAL units  -> data/mlp<arm>_s<N>.npz
# 2. ctrl83/score_cell.py, the selected head ONCE per cell (G1 re-issue, G2 plant identity with the
#    rivals, G3 stress reached, + the joint cell's lag-range / inertia / latency gates):
#      all  (PRIMARY, the golden joint-OOD cell: Zhang + inertia + latency) -> ctrl83/data/mlp<arm>_s<N>__all.npz
#      nom  (reference: the 35 in-range TEST units)                          -> ctrl83/data/mlp<arm>_s<N>__nom.npz
# 3. one line per cell in ctrl48/runs.log: "N84 MLP <id> cell <c> ..." (TEST whole vector; report-only).
#
# Env: WNN_PY (python, default the wnn venv), WNN_SRC (src tree, default this checkout's), CTRL84_SITE
# (prepend to PYTHONPATH — e.g. an UNPACKED ABI-71 wheel; never installed by this script). nice 15, CPU scorer.
# Never touches wnn.control.phased_ga as a process (argv); the run is a plain python driver.
set -euo pipefail
ARM=${1:?arm a|b}; SEED=${2:?seed 1..5}; DRY=${3:-}
HERE=${0:A:h}
REPO=${HERE:h:h:h}
PY=${WNN_PY:-/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python}
SRC=${WNN_SRC:-$REPO/src}
export PYTHONPATH="${CTRL84_SITE:+$CTRL84_SITE:}$SRC"
export WNN_CONTROLLER_GPU_EVAL=0
ID="mlp${ARM}_s${SEED}"
LOG="$HERE/data/${ID}.log"
mkdir -p "$HERE/data"
ABI=$(cd /tmp && $PY -c "import ram_controller as c; print(c.ABI_VERSION)")
if [[ "$ABI" -lt 71 ]]; then echo "[ctrl84] ram_controller ABI $ABI < 71 on PYTHONPATH=$PYTHONPATH — set CTRL84_SITE to an ABI-71 build" >&2; exit 2; fi
# The primary cell must exist (Luiz 28/11: arms are judged on `all`).
$PY -c "import sys; sys.path.insert(0, '$REPO/logs/controller/ctrl83'); import cells; sys.exit(0 if 'all' in cells.CELL else 1)" \
	|| { echo "[ctrl84] ctrl83/cells.py defines no cell 'all' — the primary read" >&2; exit 2; }
CELLS=(all nom)
if [[ "$DRY" == "--dry-run" ]]; then
	nice -n 15 $PY "$HERE/mlp_baseline.py" --arm "$ARM" --seed "$SEED" --dry-run
	echo "[ctrl84] dry run (ABI $ABI): would then score $ID on cells ${CELLS[*]} (all = PRIMARY, nom = reference) via ctrl83/score_cell.py"
	exit 0
fi
nice -n 15 $PY "$HERE/mlp_baseline.py" --arm "$ARM" --seed "$SEED" 2>&1 | tee "$LOG"
for CELL in $CELLS; do
	OUT="$REPO/logs/controller/ctrl83/data/${ID}__${CELL}.npz"
	ROLE=$([[ "$CELL" == all ]] && echo PRIMARY || echo reference)
	LINE=$(nice -n 15 $PY "$REPO/logs/controller/ctrl83/score_cell.py" "$ID" "$CELL" "$OUT" 2>&1 | tail -1)
	echo "$LINE" | tee -a "$LOG"
	echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) N84 MLP $ID cell $CELL ($ROLE; TEST, report-only, ABI $ABI): $LINE" >> /Users/lacg/wnn/logs/controller/ctrl48/runs.log
done
