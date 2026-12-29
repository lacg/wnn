#!/usr/bin/env bash
# CTRL-202: the same replays (mcu/ctrl202/replay.c) on the Cortex-M4F bench of CTRL-51 (QEMU mps2-an386), one run at a
# time, instructions per tick through insnmark.c. ARM_TC = Arm GNU toolchain bin/, PLUGIN = insnmark.dylib; BINS, HDRS,
# OUT, ONLY as host_replay.sh. Writes $OUT/<case>.{regions,log,size,map}; summarize_bench.py prints the tables.
set -eu
S="$(cd "$(dirname "$0")/.." && pwd)"
: "${ARM_TC:?}" "${PLUGIN:?}" "${BINS:?}" "${HDRS:?}" "${OUT:?}"
mkdir -p "$OUT"
CC="$ARM_TC/arm-none-eabi-gcc"
CF="-mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16 -O2 -std=c11 -ffp-contract=off -ffreestanding -nostartfiles
 --specs=nano.specs --specs=nosys.specs -ffunction-sections -fdata-sections -Wl,--gc-sections -T $S/link.ld -I$S"
SOFT=' __aeabi_(dadd|dsub|drsub|dmul|ddiv|drdiv|dcmp(eq|lt|le|ge|gt|un)|f2d|d2f|i2d|ui2d|l2d|ul2d|d2iz|d2uiz|d2lz|d2ulz)$'
LIBM=' (atan2|asin|sqrt|tan|sin|cos|atan2f|asinf|sinf|cosf|sqrtf|powf|fmaxf)$'
F32="-DMPCOF_F32 -DOUTER_F32"
RIVALS="wnn_ratefw outer_laws rival_rows mpcof_cascade cascade_dhat"
FAIR="wnn_ratefw outer_laws fair_rows"
fn_args() {  # $1 elf, $2 regex, $3 plugin argument
	"$ARM_TC/arm-none-eabi-nm" "$1" | grep -E "$2" | while read -r a _ _; do printf '%x\n' $(( 16#$a & ~1 )); done | sort -u |
		while read -r a; do printf ',%s=0x%s' "$3" "$a"; done
}
case_() {  # $1 name, $2 defines, $3 sources, $4 ticks
	case " $1 " in *"${ONLY:-}"*) ;; *) return 0 ;; esac
	local o="$OUT/obj_$1" objs="" src
	mkdir -p "$o"
	for src in ctrl202/replay $3; do
		# shellcheck disable=SC2086
		"$CC" $CF $2 "-DTRAJ_PATH=\"$BINS/$4.bin\"" -c -o "$o/$(basename "$src").o" "$S/$src.c"
		objs="$objs $o/$(basename "$src").o"
	done
	# shellcheck disable=SC2086
	"$CC" $CF -o "$OUT/$1.elf" $objs -lm -lc -lgcc -Wl,-Map,"$OUT/$1.map"
	"$ARM_TC/arm-none-eabi-readelf" -sW "$OUT/$1.elf" > "$OUT/$1.syms"
	timeout 1800 qemu-system-arm -M mps2-an386 -cpu cortex-m4 -nographic -semihosting-config enable=on,target=native \
		-kernel "$OUT/$1.elf" -d plugin \
		-plugin "$PLUGIN,out=$OUT/$1.regions$(fn_args "$OUT/$1.elf" "$SOFT" soft)$(fn_args "$OUT/$1.elf" "$LIBM" lm)" \
		> "$OUT/$1.log" 2>&1 || echo "QEMU ended with $?"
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
		case_ "r3b${m}_${f}_$c" "-DREPLAY_WNN -DWNN_MODEL_HEADER=\"$HDRS/r3b${m}s1_$f.h\"" "wnn_ratefw outer_laws cascade_dhat" "r3b${m}s1_$c"
	done; done
done
for c in nominal upset; do
	case_ "mpcof_f64_$c" "-DREPLAY_MPCOF -DOUTER_REGIME $M" "$RIVALS" "mpcof_$c"
	case_ "mpcof_f32_$c" "-DREPLAY_MPCOF -DOUTER_REGIME $M $F32" "$RIVALS" "mpcof_$c"
	case_ "mpcofest_f64_$c" "-DREPLAY_MPCOF $M" "$RIVALS" "mpcofest_$c"
	case_ "mpcofest_f32_$c" "-DREPLAY_MPCOF $M $F32" "$RIVALS" "mpcofest_$c"
	for m in 187 190 196; do for f in uint32 pef64 rank rank_small; do
		case_ "r3b${m}_${f}_$c" "-DREPLAY_WNN -DWNN_MODEL_HEADER=\"$HDRS/r3b${m}s1_$f.h\"" "wnn_ratefw outer_laws cascade_dhat" "r3b${m}s1_$c"
	done; done
done
for k in pidabp fpid fgeo; do for c in hold fig8_3.5 nominal upset; do
	case_ "${k}_f64_$c" "-DREPLAY_FAIR=fair_$k" "$FAIR" "${k}_$c"
	case_ "${k}_f32_$c" "-DREPLAY_FAIR=fair_$k $F32" "$FAIR" "${k}_$c"
done; done
