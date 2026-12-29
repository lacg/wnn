#!/usr/bin/env bash
# CTRL-202: the replay must notice a wrong controller. Each mutant is a copy of the C with one line changed; every one must
# report mismatches. BINS, HDRS, OUT as host_replay.sh.
set -eu
S="$(cd "$(dirname "$0")/.." && pwd)"
missed=0
mutant() {  # $1 name, $2 file, $3 sed expression, $4 replay case
	local d="$OUT/mutant_$1"
	rm -rf "$d"; mkdir -p "$d/hdrs"; cp -R "$S"/*.c "$S"/*.h "$S/ctrl202" "$d/"; cp "$HDRS"/r3b187s1_rank*.h "$d/hdrs/"
	sed -i.orig "$3" "$d/$2"
	if cmp -s "$d/$2" "$d/$2.orig"; then echo "NOT APPLIED $1"; missed=1; return; fi
	local got
	got="$(HDRS="$d/hdrs" OUT="$d/out" ONLY=" $4 " bash "$d/ctrl202/host_replay.sh")"
	case "$got" in
		*BAD_PWM_TICKS=0\ *) echo "MISSED $1: $got"; missed=1 ;;
		*BAD_PWM_TICKS=*) echo "caught $1: $(echo "$got" | grep -o 'BAD_PWM_TICKS=[0-9]*')" ;;
		*) echo "NO RESULT $1"; missed=1 ;;
	esac
}
mutant hash_probe wnn_rank.h 's/p = rank \* 0x1E3A5u/p = rank * 0x1E3A7u/' r3b187_rank_hold
mutant bank_sum wnn_rank.h 's/? step : -step;/? step : step;/' r3b187_rank_hold
mutant block_end wnn_rank.h 's/i < WNN_RANK_BLOCK/i < WNN_RANK_BLOCK - 1u/' r3b187_rank_small_hold
mutant weight_split wnn_rank.h 's/&wnn_rk_weights\[256\]/\&wnn_rk_weights[255]/' r3b187_rank_small_hold
mutant level_edge wnn_rank.h 's/x >= cut\[l\])/x > cut[l] + 0.001f)/' r3b187_rank_hold
mutant mpcof_bias rival_rows.c 's/r->tgt\[1\] += bias\[1\];/r->tgt[1] -= bias[1];/' mpcof_f64_hold
mutant pid_integral rival_rows.c 's/r->tick % r->decimation == 0/r->tick % r->decimation == 1/' pid_f64_hold
mutant fair_bias fair_rows.c 's/r->tgt\[1\] + bias\[1\]/r->tgt[1] - bias[1]/' pidabp_f64_hold
mutant fair_path_rate fair_rows.c 's/r->path_rate\[1\] = dp \* F_COS(now\[0\])/r->path_rate[1] = dp/' fpid_f64_fig8_3.5
mutant fair_windup fair_rows.c 's/F_ABS(tilt\[0\]) < r->outer.max_tilt/F_ABS(tilt[0]) < 2 * r->outer.max_tilt/' fpid_f64_upset
mutant geo_thrust fair_rows.c 's/along += m\[i\]\[2\]/along += d[i][2]/' fgeo_f64_upset
mutant geo_integral fair_rows.c 's/within(\*s + r->att.geo.ki/within(*s - r->att.geo.ki/' fgeo_f64_hold
exit $missed
