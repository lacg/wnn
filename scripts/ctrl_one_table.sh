#!/bin/bash
# THE one controller table of the hourly tick (Luiz 28/12/2026), two sets of flight conditions, never mixed:
#   scripts/ctrl_one_table.sh                    the ordinary day (CTRL-219): wnn/control_bench/tables/day_table.py, rows in day_constants.py
#   scripts/ctrl_one_table.sh --old-conditions   the conditions before it: one_table.py on the ABI 117+ re-score caches (CTRL-176), rows in constants.py (ONE_*)
# The older two-table view stays in scripts/ctrl_tick_table.sh (all columns).
cd "$(dirname "$0")/.." || exit 1
case ${1:-} in '') TABLE=day_table ;; --old-conditions) TABLE=one_table ;; *) echo "nothing, or --old-conditions" >&2; exit 2 ;; esac
export ALLIN_DATA="${ALLIN_DATA:-/Users/lacg/wnn/logs/controller/ctrl176/allin}" TRACK_DATA="${TRACK_DATA:-/Users/lacg/wnn/logs/controller/ctrl176/track}"
export CTRL114_LIT_DATA="${CTRL114_LIT_DATA:-/Volumes/20260401-WDBlack-SN850X-2TB/ctrl114-rescore/data2}" PYTHONPATH="$PWD/src"
exec /Users/lacg/wnn/wnn/bin/python -m "wnn.control_bench.tables.$TABLE"
