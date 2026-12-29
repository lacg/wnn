#!/usr/bin/env bash
# CTRL-202 host parity: every recorded flight through every C controller. BINS = packed ticks (pack_ticks.py), HDRS =
# the R3-B headers (r3b_model.py), OUT = binaries and logs. ONLY = substring of the case names (" name " = that case). EXTRA = more C flags (mutants).
set -eu
S="$(cd "$(dirname "$0")/.." && pwd)"
: "${BINS:?}" "${HDRS:?}" "${OUT:?}"
mkdir -p "$OUT"
CF="-O2 -std=c11 -ffp-contract=off -Wall -Wextra -Werror -I$S ${EXTRA:-}"
F32="-DMPCOF_F32 -DOUTER_F32"
RIVALS="$S/wnn_ratefw.c $S/outer_laws.c $S/rival_rows.c $S/mpcof_cascade.c $S/cascade_dhat.c"
FAIR="$S/wnn_ratefw.c $S/outer_laws.c $S/fair_rows.c"
case_() {  # $1 name, $2 defines, $3 sources, $4 ticks
	case " $1 " in *"${ONLY:-}"*) ;; *) return 0 ;; esac
	# shellcheck disable=SC2086
	cc $CF $2 "-DTRAJ_PATH=\"$BINS/$4.bin\"" "$S/ctrl202/replay.c" $3 -lm -o "$OUT/$1"
	timeout 120 "$OUT/$1" > "$OUT/$1.log" || echo "NO TICKS $1"
	echo "$1: $(tr '\n\t' ' =' < "$OUT/$1.log")"
}
M='-DMPCOF_MODEL_HEADER="ctrl202/mpcof_tuned_model.h"'
for c in hold fig8_3.5 flip; do
	if [ "$c" != flip ]; then
	case_ "pid_f64_$c" "-DREPLAY_PID $M" "$RIVALS" "pid_$c"
	case_ "pid_f32_$c" "-DREPLAY_PID $M $F32" "$RIVALS" "pid_$c"
	case_ "mpcof_f64_$c" "-DREPLAY_MPCOF $M" "$RIVALS" "mpcof_$c"
	case_ "mpcof_f32_$c" "-DREPLAY_MPCOF $M $F32" "$RIVALS" "mpcof_$c"
	fi
	for m in 187 190 196; do for f in uint32 pef64 rank rank_small; do
		case_ "r3b${m}_${f}_$c" "-DREPLAY_WNN -DWNN_MODEL_HEADER=\"$HDRS/r3b${m}s1_$f.h\"" "$S/wnn_ratefw.c $S/outer_laws.c $S/cascade_dhat.c" "r3b${m}s1_$c"
	done; done
done
for c in nominal upset; do
	case_ "mpcof_f64_$c" "-DREPLAY_MPCOF -DOUTER_REGIME $M" "$RIVALS" "mpcof_$c"
	case_ "mpcof_f32_$c" "-DREPLAY_MPCOF -DOUTER_REGIME $M $F32" "$RIVALS" "mpcof_$c"
	case_ "mpcofest_f64_$c" "-DREPLAY_MPCOF $M" "$RIVALS" "mpcofest_$c"
	case_ "mpcofest_f32_$c" "-DREPLAY_MPCOF $M $F32" "$RIVALS" "mpcofest_$c"
	for m in 187 190 196; do for f in uint32 pef64 rank rank_small; do
		case_ "r3b${m}_${f}_$c" "-DREPLAY_WNN -DWNN_MODEL_HEADER=\"$HDRS/r3b${m}s1_$f.h\"" "$S/wnn_ratefw.c $S/outer_laws.c $S/cascade_dhat.c" "r3b${m}s1_$c"
	done; done
done
for k in pidabp fpid fgeo; do for c in hold fig8_3.5 nominal upset; do
	case_ "${k}_f64_$c" "-DREPLAY_FAIR=fair_$k" "$FAIR" "${k}_$c"
	case_ "${k}_f32_$c" "-DREPLAY_FAIR=fair_$k $F32" "$FAIR" "${k}_$c"
done; done
