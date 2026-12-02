#!/bin/bash
# Compact controller table for the hourly tick (Luiz 30/11/2026):
# the all-in SUMMARY only — no PER SEED block; of the WNN arms only the ones in
# the current read (TICK_ARMS, the arms going to s10 in CTRL-99); of the MLP rows
# only the one with the highest stable %. Reference + est-fed/PID/LQI always kept.
# Extra args go to ctrl_seed_table.py (e.g. --pos-sensor mocap).
#
# 01/12/2026 (Luiz: "why are we showing this table? aren't we running a different experiment?"):
# the mocap read shows the CURRENTLY FLYING experiment's arms (CURRENT_ARMS below) plus its PER SEED
# block (the pairing), not a closed block. UPDATE CURRENT_ARMS / CURRENT_SEEDS WHENEVER THE LIVE
# EXPERIMENT CHANGES. Now: CTRL-102 training-horizon ladder (base h2 a75 | h2 control a76 | h10).
cd "$(dirname "$0")/.." || exit 1
CURRENT_SEEDS="1-3"
CURRENT_ARMS=(
	--arm 'l2bnmp mocap h2 base a75=_a75_.*_gt_l2bnmp_mocap_full_s{s}$'
	--arm 'h2 control (a76)=_gt_l2bnmp_mocap_h2_full_s{s}$'
	--arm 'h10=_gt_l2bnmp_mocap_h10_full_s{s}$'
)
# CTRL-101 (docs/ctrl101_trajectory_tracking_prereg.md, driver logs/controller/ctrl101/queue_track.sh) — NOT ACTIVE.
# When C101Q flies: replace the CURRENT_ARMS block above with this one, swap the --focus below for
# 'T0 base (hold),TR,TR-a', and append the tracking read after the hold table:
#   python3 scripts/ctrl_seed_table.py --experiment track --pos-sensor mocap          (THE read: all-in tracking)
#   python3 scripts/ctrl_seed_table.py --experiment track --pos-sensor mocap --cell nom   (literature table)
# CURRENT_SEEDS="1-3"
# CURRENT_ARMS=(
# 	--arm 'T0 base (hold)=_a75_.*_gt_l2bnmp_mocap_full_s{s}$'
# 	--arm 'TR=_a78_.*_gt_l2bnmp_mocap_tr_full_s{s}$'
# 	--arm 'TR-a=_a78_.*_gt_l2bnmp_mocap_trna_full_s{s}$'
# )
case " $* " in
	*" --pos-sensor "*)
		exec python3 scripts/ctrl_seed_table.py --experiment all-in "$@" --seeds "$CURRENT_SEEDS" "${CURRENT_ARMS[@]}" \
			--focus 'l2bnmp mocap h2 base a75,h10' ;;
esac
TICK_ARMS="${TICK_ARMS:-l2bnmp (base)|l2bnmi|l2bnmiz (DR)}"
python3 scripts/ctrl_seed_table.py --experiment all-in "$@" | awk -v arms="$TICK_ARMS" '
BEGIN { all = (arms == "*"); n = split(arms, a, "|"); for (i = 1; i <= n; i++) keep[a[i]] = 1 }
/^PER SEED/ { stop = 1 }
stop { next }
/^─/ { sep++ }
/^MLP/ { split($0, f, / {2,}/); s = f[3] + 0; if (s > bs) { bs = s; bl = $0 }; mlp = 1; next }
sep == 2 && !/^─/ { split($0, f, / {2,}/); lab = f[1]; sub(/ +[0-9]+(\+f)?$/, "", lab); if (!all && !(lab in keep)) next }
{ if (mlp && !done) { print bl; done = 1 } print }
END { if (mlp && !done) print bl }'
