#!/bin/bash
# THE one controller table of the hourly tick (Luiz 28/12/2026): wnn/control_bench/tables/one_table.py on the ABI 117+ re-score caches (CTRL-176).
# The arms are constants.py's ONE_TEST_ARMS; the older two-table view stays in scripts/ctrl_tick_table.sh (all columns).
cd "$(dirname "$0")/.." || exit 1
export ALLIN_DATA="${ALLIN_DATA:-/Users/lacg/wnn/logs/controller/ctrl176/allin}" TRACK_DATA="${TRACK_DATA:-/Users/lacg/wnn/logs/controller/ctrl176/track}"
export CTRL114_LIT_DATA="${CTRL114_LIT_DATA:-/Volumes/20260401-WDBlack-SN850X-2TB/ctrl114-rescore/data2}" PYTHONPATH="$PWD/src"
exec /Users/lacg/wnn/wnn/bin/python -m wnn.control_bench.tables.one_table
