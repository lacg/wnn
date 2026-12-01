#!/bin/bash
# Compact controller table for the hourly tick (Luiz 30/11/2026):
# the all-in SUMMARY only — no PER SEED block, and of the MLP rows only the one
# with the highest stable %. Extra args go to ctrl_seed_table.py
# (e.g. --pos-sensor mocap).
cd "$(dirname "$0")/.." || exit 1
python3 scripts/ctrl_seed_table.py --experiment all-in "$@" | awk '
/^PER SEED/ { stop = 1 }
stop { next }
/^MLP/ { n = split($0, f, / {2,}/); s = f[3] + 0; if (s > bs) { bs = s; bl = $0 }; mlp = 1; next }
{ if (mlp && !done) { print bl; done = 1 } print }
END { if (mlp && !done) print bl }'
