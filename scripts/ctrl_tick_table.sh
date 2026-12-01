#!/bin/bash
# Compact controller table for the hourly tick (Luiz 30/11/2026):
# the all-in SUMMARY only — no PER SEED block; of the WNN arms only the ones in
# the current read (TICK_ARMS, the arms going to s10 in CTRL-99); of the MLP rows
# only the one with the highest stable %. Reference + est-fed/PID/LQI always kept.
# Extra args go to ctrl_seed_table.py (e.g. --pos-sensor mocap).
cd "$(dirname "$0")/.." || exit 1
TICK_ARMS="${TICK_ARMS:-l2bnmi (base)|l2bnmp|l2bnmiz (DR)}"
python3 scripts/ctrl_seed_table.py --experiment all-in "$@" | awk -v arms="$TICK_ARMS" '
BEGIN { n = split(arms, a, "|"); for (i = 1; i <= n; i++) keep[a[i]] = 1 }
/^PER SEED/ { stop = 1 }
stop { next }
/^─/ { sep++ }
/^MLP/ { split($0, f, / {2,}/); s = f[3] + 0; if (s > bs) { bs = s; bl = $0 }; mlp = 1; next }
sep == 2 && !/^─/ { split($0, f, / {2,}/); lab = f[1]; sub(/ +[0-9]+(\+f)?$/, "", lab); if (!(lab in keep)) next }
{ if (mlp && !done) { print bl; done = 1 } print }
END { if (mlp && !done) print bl }'
