#!/bin/bash
# The two usual controller tables (all-in hold SUMMARY; figure-8 LITERATURE and ATTITUDE blocks) with the ordinary day's TEST reads (CTRL-219). Columns and printers are the usual ones:
# wnn/control_bench/tables/day_usual.py. The same tables on the conditions before it: scripts/ctrl_tick_table.sh --pos-sensor mocap. No column changes without Luiz's yes (30/12/2026).
cd "$(dirname "$0")/.." || exit 1
# --colour: every number coloured against MPCOF tuned, the goal (Luiz 30/12/2026); --html FILE (absolute path): the same as a page.
export PYTHONPATH="$PWD/src"
exec /Users/lacg/wnn/wnn/bin/python -m wnn.control_bench.tables.day_usual "$@"
