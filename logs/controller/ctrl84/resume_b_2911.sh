#!/bin/zsh
# 29/11/2026: resume the CTRL-84 a/b campaign after switching (b) scoring to all-in 10 s. mlpb_s1 is already trained
# (mlpb_s1.npz): score it at 10 s + nom, then run b 2 and b 3 normally, then write the DONE line the (c) waiter needs.
set -euo pipefail
cd /Users/lacg/wnn
PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
export PYTHONPATH=/Users/lacg/wnn/src WNN_CONTROLLER_GPU_EVAL=0 ALLIN_DATA=/Users/lacg/wnn/logs/controller/ctrl83/data
L=logs/controller/ctrl84/data/mlpb_s1.log
LINE=$(nice -n 15 $PY logs/controller/ctrl83/allin.py score mlpb_s1 --horizon 10 2>&1 | tee -a $L | tail -1)
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) N84 MLP mlpb_s1 all-in 10s (PRIMARY; TEST, report-only, ABI 73): $LINE" >> logs/controller/ctrl48/runs.log
LINE=$(nice -n 15 $PY logs/controller/ctrl83/score_cell.py mlpb_s1 nom $ALLIN_DATA/mlpb_s1__nom.npz 2>&1 | tee -a $L | tail -1)
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) N84 MLP mlpb_s1 cell nom (reference; TEST, report-only, ABI 73): $LINE" >> logs/controller/ctrl48/runs.log
for S in 2 3; do zsh logs/controller/ctrl84/run_mlp.sh b $S; done
echo "$(date -u +%FT%TZ) CTRL-84 MLP campaign DONE" >> logs/controller/ctrl48/runs.log
