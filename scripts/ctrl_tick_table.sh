#!/bin/bash
# Compact controller table for the hourly tick (Luiz 30/11/2026):
# the all-in SUMMARY only — no PER SEED block (Luiz 20/12 15:10: means only, as the report always had); of the WNN arms only the ones in
# the current read (TICK_ARMS, the arms going to s10 in CTRL-99); of the MLP rows
# only the one with the lowest att-fail % (CTRL-114; was: highest stable %). Reference + est-fed/PID/LQI always kept.
# Extra args go to ctrl_seed_table.py (e.g. --pos-sensor mocap).
# CTRL-110 (04/12/2026): the SUMMARY carries the track-fail % column for every row.
# CTRL-114 (04/12/2026, Luiz): the SUMMARY is TWO blocks side by side, OURS (strict: att-fail %, err, steady, pos over all
# episodes, fails) | LITERATURE (track-fail %, pos and tilt over the successful episodes), with a group line above the
# header and one caption line per block. The 3rd field is now att-fail % (= 100 - the old stable %), so the MLP row kept
# is the one with the LOWEST att-fail %. The track read prints its two blocks as two stacked tables.
#
# 01/12/2026 (Luiz: "why are we showing this table? aren't we running a different experiment?"):
# the mocap read shows the CURRENTLY FLYING experiment's arms (CURRENT_ARMS below) plus its PER SEED
# block (the pairing), not a closed block. UPDATE CURRENT_ARMS / CURRENT_SEEDS WHENEVER THE LIVE
# EXPERIMENT CHANGES. Now: CTRL-102 training-horizon ladder (base h2 a75 | h2 control a76 | h10).
cd "$(dirname "$0")/.." || exit 1
CURRENT_SEEDS="${CTRL_TICK_SEEDS:-1-5}"
# CTRL-114 (05/12/2026): the literature columns of the hold all-in come from the re-score overlay (20 + 6 rows, identity-gated).
export CTRL114_LIT_DATA="${CTRL114_LIT_DATA:-/Volumes/20260401-WDBlack-SN850X-2TB/ctrl114-rescore/data2}"
# LIVE since 02/12 09:10 EST: CTRL-101 figure-8 tracking (prereg docs/ctrl101_trajectory_tracking_prereg.md, FROZEN b25ce876;
# driver logs/controller/ctrl101/queue_track.sh, 'C101Q' lines). The hold table below is the R2 no-regression read; the
# tracking read (R1, THE decision) is appended after it. Previous block (CTRL-102, closed 02/12): base a75 | h2 control | h10.
# LIVE since 02/12 20:51 EST: CTRL-103 TRI = TR + --alt-integral pole3 (prereg docs/ctrl103_tr_alt_integral_prereg.md,
# FROZEN a24a5c91; controller ABI 80; driver logs/controller/ctrl103/queue_tri.sh, 'C103Q' lines). Pair = TRI sN vs TR sN.
# READY 03/12 (not flying until Luiz freezes + go): CTRL-106 TRP = TR + --alt-integral pi (prereg
# docs/ctrl106_tr_alt_integral_pi_prereg.md; controller ABI 81; driver logs/controller/ctrl106/queue_trp.sh, 'C106Q' lines).
# Pair = TRP sN vs TR sN; TRP vs TRI = secondary.
# LIVE since 03/12: the n=5 extension of TR / TRI / TRP (Luiz 03/12; ctrl106 prereg Amendment 1; driver
# logs/controller/ctrl106/queue_n5.sh, 'N5Q' lines): s4/s5 of all three arms fly on ABI 82 (TR / TRI s1-s3 stay a78 / a80,
# flag-off identical by gate), hence the a82 alternatives below and seeds 1-5 (CTRL_TICK_SEEDS=1-3 = the n=3 view).
# READY 03/12 (not flying until Luiz freezes + 'N5Q DONE'): CTRL-107 lever 1 (prereg docs/ctrl107_t35_track_input_range_prereg.md;
# driver logs/controller/ctrl107/queue_trl.sh, 'C107Q' lines): TRL = TR + --track-input-range, TRPL = TRP + the same flag
# (Python-only, controller ABI 82). Pairs: TRL sN vs TR sN, TRPL sN vs TRP sN. Rows stay empty until they fly.
# + TRL2 amendment (Luiz 03/12 ~14:20 EST): TRL2 = TRL + --track-T-dist fastmix:0.3:3.5:4.5 (lever 2, controller ABI 83,
# the queue re-pins to 83 via ctrl107/install_abi83_after_c107.sh). Pair: TRL2 sN vs TRL sN (combined: vs TR sN).
# LIVE since 04/12 (Luiz approved): CTRL-109 on the adopted tracking base TRL2 (prereg docs/ctrl109_trl2_levers_prereg.md;
# driver logs/controller/ctrl109/queue_trl2_levers.sh until WNN-7, now python -m wnn.control_bench.experiment
# experiments/controller/ctrl109.toml, 'C109Q' lines; ABI 83, the remaining seeds ABI 84, n=3): TRL2R = TRL2 with
# --track-input-range ar=0.1:17,ev=0.01:2, TRPL2 = TRL2 + --alt-integral pi. Pairs: TRL2R sN vs TRL2 sN, TRPL2 sN vs TRL2 sN.
# LIVE since 05/12 00:24 EST: CTRL-116 TRPL2H5 = TRPL2 + --steps 5000 (prereg docs/ctrl116_trpl2h5_prereg.md; spec
# experiments/controller/ctrl116.toml, 'C116Q' lines; ABI 84, n=3). TRPL2 = the adopted tracking base (Luiz 04/12, CTRL-109).
# Pair: TRPL2H5 sN vs TRPL2 sN. TRL2 kept as the previous base for context.
# 05/12 (Luiz): TRPL2H5 ADOPTED as the tracking base (CTRL-116 n=3). Next: CTRL-121 T=3.5-aware stage-select on TRPL2H5.
# LIVE since 05/12: CTRL-121 TRPL2H5V = TRPL2H5 + --track-val-T 3.5,5.5 (stage-select VAL flies T=3.5 and 5.5, pooled;
# prereg docs/ctrl121_t35_select_prereg.md; spec experiments/controller/ctrl121.toml, 'C121Q' lines; ABI 85, n=3).
# Pair: TRPL2H5V sN vs TRPL2H5 sN.
# 06/12 (Luiz): CTRL-128 TRPL2H5O (L1, --input-outer-range) ADOPTED as the tracking base at n=3 (CTRL-127).
# 07/12: CTRL-130 TRPL2H5OF done (reads NOT ADOPTED); LIVE CTRL-131/132 (C131Q, ABI 86): OI = O + --obs-pos-err-xy-i 0.9995,
# OT = O + --obs-outer-twins (no memory stage). Pairs: OI sN / OT sN / OF sN vs TRPL2H5O sN.
# 09/12 18:20 (Luiz): + OTB10AZFC = arm B with FIXED fz_err cuts above the IMU noise, flown beside OTB10AZF.
# 09/12 17:40 (Luiz): queued after C144Q — C144B arm B OTB10AZF (A + --obs-thrust-err, ABI 88), then W11Q FSN arms
#   OTB10FSM12 / OTB10FSDF / OTB10FS (ABI 88); rows show once they fly.
# 09/12 17:10 (Luiz): only TRPL2H5OTB10 (base) as the WNN comparison + the live arms + the classical rivals;
#   TRPL2H5OT and TRPL2H5O (prev base) dropped from the tick (hold + track).
# 09/12 (Luiz): + CTRL-144 arm A OTB10AZ = OTB10 + --obs-accz-twin + vz twin reach 1.2 (C144Q, after C142Q).
# 09/12 16:50 (Luiz): CTRL-143 N384B26 NOT ADOPTED (n=3: T=3.5 tracking worse 2/3) -> dropped from the tick.
# 09/12 15:10 (Luiz): CTRL-142 N512 NOT ADOPTED (n=3) -> dropped from the tick.
# 09/12 07:05 (Luiz): CTRL-137 N384 / CTRL-138 B26 NOT ADOPTED (n=3) -> dropped from the tick.
# 08/12 17:10 (Luiz): + CTRL-142 N512 / CTRL-143 N384B26 (C142Q, after C137Q).
# 08/12 11:45 (Luiz): OTB10 ADOPTED base; live CTRL-137 N384 / CTRL-138 B26 (C137Q); OTB28 + TRPL2H5 dropped.
# 08/12 (Luiz): only live / adopted arms in the tick; discarded (OI, OF, B10, TRPL2, H5V, H5A, TRL2*) dropped.
# 12/12 (CTRL-145 ruling, Luiz): OTB10TWTM (2b) ADOPTED = THE base; TRPL2H5OTB10 = the previous base (kept beside it).
# 16/12 13:00 (Luiz): CTRL-157 TWTMM ADOPTED = THE base at n=5; OTB10TWTM = the previous base; TRPL2H5OTB10 out of the tick.
#   CTRL-156 / 158 / 159 fly on TWTMM (TWTMMV / P / G / F instead of TWTMV / P / G / F); W2P stays on TWTMW2.
# 16/12 20:20 (Luiz: "too many wnn experiments, decrease to the ones still contending"): base TWTMM + contender TWTMW2 + the
#   arms flying or scored and not ruled on; the previous base and every NOT ADOPTED arm out; a queued arm (n = 0, not
#   flying) has no row until it starts (awk below).
CURRENT_ARMS=(
	# 19/12 ~17:15 (Luiz): CTRL-159 A1 TWTMMG ADOPTED = THE base at n=5; TWTMM (prev base) out of the tick.
	# 13/12 07:00 (Luiz): the CTRL-148 arms (A1 / A2) and CTRL-149 TWTMC in the standard tables, ABI 94.
	# 13/12 22:10 (Luiz): CTRL-148 TWTMD/TWTMI and CTRL-151 TWTMH NOT ADOPTED -> out of the tick.
	# 14/12 07:10 (Luiz): CTRL-149 TWTMC NOT ADOPTED at n=5 -> out of the tick.
	# 14/12 14:10 (Luiz): CTRL-150 A2 TWTMS (twin share, C150Q) flying; CTRL-152 n=5 (C152X) after it.
	# 15/12 (Luiz 14/12 19:30 "let's try all of these"): CTRL-155..158 hold levers, ABI 101, C155Q -> C157Q -> C156Q -> C158Q.
	# 17/12 09:29 (Luiz): CTRL-156 TWTMMV NOT ADOPTED at n=5 -> out of the tick.
	# 17/12 (Luiz): CTRL-158 W2P NOT ADOPTED at n=3 -> out of the tick. Same day: TWTMMP (same lever on TWTMM) NOT ADOPTED at n=3 -> out too.
	# 17/12 (Luiz): CTRL-161 TWTMMW2 (stiff teacher on TWTMM), C161Q after C158R, before C159Q.
	# 18/12 07:00 (Luiz): TWTMMW2 replaces TWTMW2 as the contender; base ruling deferred to n=5 (C161X s4/s5 after C159Q).
	# 18/12 07:30 (Luiz: "as it is a contender, please remove the old one from the table"): TWTMW2 out of the tick (hold + track).
	--arm 'TWTMMG (base)=_a10[0-9]_.*_gt_l2bnmp_mocap_trpl2h5otb10twtmmg_full_s{s}$'
	# 19/12 ~18:30 (Luiz): CTRL-164 TWTMMGW2 (the CTRL-161 W2 delta on the base TWTMMG), C164Q after the macOS restart.
	--arm 'TWTMMGW2 (CTRL-164 base + W2)=_a10[0-9]_.*_gt_l2bnmp_mocap_trpl2h5otb10twtmmgw2_full_s{s}$'
	# 19/12 ~20:00 (Luiz): CTRL-166 hold-precision levers on TWTMMG, C166Q after C164Q (hidden until flying: n=0 rows dropped).
	--arm 'TWTMMGH (CTRL-166 A1 hover)=_a10[0-9]_.*_gt_l2bnmp_mocap_trpl2h5otb10twtmmgh_full_s{s}$'
	--arm 'TWTMMGA (CTRL-166 A2 att twins)=_a10[0-9]_.*_gt_l2bnmp_mocap_trpl2h5otb10twtmmga_full_s{s}$'
	--arm 'TWTMMGY (CTRL-166 A3 yaw cap)=_a10[0-9]_.*_gt_l2bnmp_mocap_trpl2h5otb10twtmmgy_full_s{s}$'
	--arm 'TWTMMW2 (CTRL-161 W2 + mid twins; contender)=_a10[0-9]_.*_gt_l2bnmp_mocap_trpl2h5otb10twtmmw2_full_s{s}$'
	# 19/12 ~10:30 (Luiz): CTRL-159 A2 TWTMMF NOT ADOPTED at n=3 -> out of the tick (hold + track).
)
case " $* " in
	*" --pos-sensor "*)
		# Luiz 04/12 15:10 EST: only the WNN arms that matter (the base TRL2 + the arms flying now),
		# no PER SEED block (it repeats the summary; Luiz 04/12, restated 20/12 15:10 "let's just have the mean"), no history rows (MPCOF untuned, closed levers TR/TRI/TRP/TRL/TRPL/T0, the +pole3/+pi
		# rival variants), and no LITERATURE footer in the tick (the full read keeps it: ctrl_seed_table.py --experiment track).
		# CTRL-148 (Luiz 13/12 07:00): every classical row (MPCOF TUNED / B88, est-fed, PID, LQI) is its pi altitude-integral
		# re-score under the plain label; the no-integral rows left the tables ('(no alt-I)' marks a read not re-scored yet).
		{
			python3 scripts/ctrl_seed_table.py --experiment all-in "$@" --seeds "$CURRENT_SEEDS" "${CURRENT_ARMS[@]}" \
				--focus 'TWTMMG (base),TWTMMGW2 (CTRL-164 base + W2),TWTMMGH (CTRL-166 A1 hover),TWTMMGA (CTRL-166 A2 att twins),TWTMMGY (CTRL-166 A3 yaw cap),TWTMMW2 (CTRL-161 W2 + mid twins; contender)'
			echo
			python3 scripts/ctrl_seed_table.py --experiment track "$@"
		} | awk '
/^PER SEED/ { skip = 1 }
skip && /^experiment:/ { skip = 0 }
/^LITERATURE \(real flight/ { exit }
skip { next }
/^MPCOF untuned/ { next }
/^(W2P|TWTMM[A-Z0-9]*) \(.*\) +0 +–/ { next }   # queued, not flying yet (19/12: [A-Z0-9]* so TWTMMGW2 matches)
/│ (OTB10TWTM \(|OTB10TWT \(|TWTMS \(|TWTMA \(|TWTMU \(|TWTML \(|TWTMMV \(|W2P \(|TWTMMP \(|TWTMW2 \(|TWTMMF \(|TWTMM \(prev base)/ { next }   # 16/12 (Luiz): only contending arms; 18/12: TWTMW2 (prev contender) out; 19/12: TWTMMF out
/│ (T0 hold|TR \(|TR-a |TRP \(|TRI \(|TRL \(|TRPL \(|TRL2 \(|TRL2R |TRPL2 \(|TRPL2H5V |TRPL2H5B10 |TRPL2H5OF |TRPL2H5OI |TRPL2H5OTB28 |OTB10N384 \(|OTB10N512 \(|OTB10B26 \(|OTB10N384B26 \(|TRPL2H5O \(|TRPL2H5OT \(|TRPL2H5OTB10 \(|TRPL2H5 \(|l2bnmp_mocap_trpl2h5a |OTB10AZ \(|OTB10AZF \(|OTB10AZFC \(|OTB10FS \(|OTB10FSDF \(|OTB10FSM12 \(|TWTMD \(|TWTMI \(|TWTMH \(|TWTMC \()/ { next }   # 08/12 + 11/12 (Luiz): discarded arms out of the tick (CTRL-144 A/B, W11Q FSN NOT ADOPTED)
/\+pole3|\+pi / { next }
{ print }'
		# CTRL-146 (optional, never changes the tables above): TICK_TRACK_SHAPES=pentagram:0.5,pentagram:1,zigzag,poly,waypoints
		# appends the PATH TASKS block (success % only) after the figure tables; unset = no block (the tick as before).
		if [ -n "${TICK_TRACK_SHAPES:-}" ]; then
			echo
			python3 scripts/ctrl_seed_table.py --experiment track "$@" --track-shapes "$TICK_TRACK_SHAPES" | sed -n '/^PATH TASKS/,$p'
		fi
		exit ;;
esac
TICK_ARMS="${TICK_ARMS:-l2bnmp (base)|l2bnmi|l2bnmiz (DR)}"
python3 scripts/ctrl_seed_table.py --experiment all-in "$@" | awk -v arms="$TICK_ARMS" '
BEGIN { all = (arms == "*"); n = split(arms, a, "|"); for (i = 1; i <= n; i++) keep[a[i]] = 1 }
/^PER SEED/ { stop = 1 }
stop { next }
/^─/ { sep++ }
/^MLP/ { split($0, f, / {2,}/); if (f[3] == "–") next; s = f[3] + 0; if (!mlp || s < bs) { bs = s; bl = $0 }; mlp = 1; next }
sep == 2 && !/^─/ { split($0, f, / {2,}/); lab = f[1]; sub(/ +[0-9]+(\+f)?$/, "", lab); if (!all && !(lab in keep)) next }
{ if (mlp && !done) { print bl; done = 1 } print }
END { if (mlp && !done) print bl }'
