#!/bin/bash
# CTRL-99 (Luiz 30/11/2026): l2bnmi (pairing base), l2bnmp, l2bnmiz to n = 10 (read at n = 7), seeds 6-10, seed-major,
# one at a time, controller ABI 74. Prereg docs/ctrl99_n10_extension_prereg.md. Derived from ctrl98/queue_n5.sh.
# No l2b sN exists past s5, so: s5 twin (l2b s5 + arm flags + a73 s5 save paths) == the FLOWN <arm>_s5 argv byte for
# byte; sN argv = that twin with ONLY --base-seed and the save-path tag moved (exactly 3 tokens); ABI-74 resolver equal
# to the twin's except the seed. Stop after a seed: touch logs/controller/ctrl99/stop_after_sN. Drop an arm:
# touch logs/controller/ctrl99/skip_<arm>. 'Q99' lines in runs.log; ends 'Q99 DONE queue [...]'; abort 'Q99 ABORT: why'.
# After each END rc=0 (background, nice 15): ctrl83/allin_after_end.sh -> 'Q99 ALLIN'; l2bnmiz also the latency curve.
# Dry run: Q99_DRY=1.
ROOT=/Users/lacg/wnn
cd $ROOT || exit 1
SAVE=logs/controller/ctrl48
L=$SAVE
RUNS=$L/runs.log
VENV=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv
ABI=74
QUEUE=${Q99_QUEUE:-l2bnmi:6 l2bnmp:6 l2bnmiz:6 l2bnmi:7 l2bnmp:7 l2bnmiz:7 l2bnmi:8 l2bnmp:8 l2bnmiz:8 l2bnmi:9 l2bnmp:9 l2bnmiz:9 l2bnmi:10 l2bnmp:10 l2bnmiz:10}
DRY=${Q99_DRY:-0}
CTL=$ROOT/logs/controller/ctrl99
PREREG=docs/ctrl99_n10_extension_prereg.md
PINS="tests/controller_ctrl83_flag_off.py tests/controller_ctrl87_flag_off.py tests/controller_ctrl89_flag_off.py tests/controller_ctrl84_flag_off.py tests/controller_ctrl92_flag_off.py"
UNITS="--test-seeds $(seq -f %.0f 99990101 99990135 | tr "\n" " ")"
DR_FLAGS="--train-motor-asym-range 0.64 1.00 --train-mass-jitter 0.38 --train-noise-scale 1.2 --train-motor-lag-range 0.16 0.24 --train-inertia-jitter 0.20 --train-latency-range 8 12"
PFX=C-S2-d_wposx2
MID=rf_c200_dc_biasin_ms01_P_both_L1_yld
PP=$ROOT/src
log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
abort() { [ "$DRY" = 1 ] || log "Q99 ABORT: $1"; echo "Q99 ABORT: $1" >&2; exit 1; }
row()
{
	local g r
	g=$(grep -a 'stage-select\] HEADLINE stage' $1 | grep -oE 'genome=[^ ]+' | cut -d= -f2)
	r=$(grep -a "HEADLINE-$g MULTI-SEED" $1 | tail -1)
	[ -z "$r" ] && r=$(grep -aE "\[(test|report)-seeds\] ${g%%#*} MULTI-SEED" $1 | tail -1)
	echo "genome=$g $(echo "$r" | grep -oE 'stable=[^ ]+  err=[^ ]+  steady=[^ ]+|alt=[^ ]+|pos=[^ ]+|pos_hold=[^ ]+|dz_hold=[^ ]+|stable_fail=[^ ]+' | tr '\n' ' ')"
}
flags_of()
{
	case "$1" in
		l2bnmi) echo "--anchor-mass nominal --integral-leak 0.9995";;
		l2bnmp) echo "--anchor-mass nominal --teacher-privileged --teacher-drop-infeasible";;
		l2bnmiz) echo "--anchor-mass nominal --integral-leak 0.9995 $DR_FLAGS";;
		*) echo "";;
	esac
}
what_of()
{
	case "$1" in
		l2bnmi) echo "l2bnmi = THE base, seeds 6-10: the n=10 pairing partner of l2bnmp / l2bnmiz";;
		l2bnmp) echo "l2bnmp = l2bnm + the PRIVILEGED allocation teacher, seeds 6-10: does the best-attitude candidate hold at n=7/10";;
		l2bnmiz) echo "l2bnmiz = l2bnmi + domain randomisation, seeds 6-10: does the zero-fail candidate hold at n=7/10";;
	esac
}
tag_of() { echo ${PFX}_a74_${MID}_gt_$2_full_s$1; }
tag5_of() { echo ${PFX}_a73_${MID}_gt_$1_full_s5; }
REF5=${PFX}_a63_${MID}_gt_l2b_full_s5
count() { echo "$1" | grep -o -- "$2" | wc -l | tr -d ' '; }
ctrl_busy() { pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" >/dev/null; }
abi_ok() { (cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "import ram_controller as c, wnn.control._accel as f; assert c.ABI_VERSION == $ABI and f.EXPECTED_ABI == $ABI"); }
validate()
{
	(cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "
import hashlib, shlex, sys
from wnn.control import phased_ga as p
from wnn.control.evaluator import train_asym_token, train_lag_token, train_plant_token, train_jitter_token, teacher_priv_token
a = p.build_arg_parser().parse_args(shlex.split(sys.argv[1]))
ec = p.episode_config_from_args(a); p._resolve_ctbr(a, ec); p.resolve_block10_args(a); c = a._ctbr
skip = ('save_stage_checkpoints', 'save_winner', 'base_seed')
rest = repr(sorted((k, repr(v)) for k, v in c.items())) + repr(sorted((k, repr(v)) for k, v in vars(a).items() if not k.startswith('_') and k not in skip))
print('OK', a.base_seed, '| anchor', a.anchor_mass, '| train', train_asym_token(ec), train_lag_token(ec) or 'fixed', train_plant_token(ec) or '-', train_jitter_token(ec) or '-', '| ileak', a.integral_leak, a.yaw_integral_leak, '| priv', teacher_priv_token(ec) or 'off', '|', p.calibration_from_args(a).token(), '|', a.num_eval_folds, len(a.test_seeds), a.test_seeds[0], a.test_seeds[-1], '|', hashlib.sha256(rest.encode()).hexdigest()[:16])" "$1" 2>&1 | tail -1)
}
# build(s, arm) -> sets ARGV, VAL_ARM or aborts
build()
{
	local s=$1 arm=$2 flags t5 twin flown moved ndiff v vt
	flags=$(flags_of $arm); [ -n "$flags" ] || abort "$arm: unknown arm"
	t5=$(tag5_of $arm)
	[ -f $L/$REF5.done ] || abort "l2b s5 reference missing"
	[ -f $L/$t5.done ] || abort "$arm s5 ($t5) has not finished"
	twin=$($VENV/bin/python $L/rebuild_argv.py $L/$REF5.out fly $SAVE/ckpt_$t5 $SAVE/${t5}_winner.yaml.gz $flags 2>/dev/null) || abort "$arm: s5 twin rebuild failed"
	flown=$($VENV/bin/python $L/rebuild_argv.py $L/$t5.out argv 2>/dev/null) || abort "$arm s5: flown argv dedupe failed"
	[ "$twin" = "$flown" ] || abort "$arm: l2b s5 + flags is not the FLOWN $arm s5 argv (diff: $(diff <(echo "$twin" | tr ' ' '\n') <(echo "$flown" | tr ' ' '\n') | tr '\n' ' '))"
	[ "$(count "$twin " "--base-seed 31337005 ")" = 1 ] || abort "$arm s5 twin: --base-seed 31337005 not exactly once"
	moved="$twin "; moved=${moved/--base-seed 31337005 /--base-seed $((31337000 + s)) }; moved=${moved% }
	ARGV=${moved//_a73_${MID}_gt_${arm}_full_s5/_a74_${MID}_gt_${arm}_full_s$s}
	ndiff=$(diff <(echo "$twin" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep -c '^>')
	[ "$ndiff" = 3 ] || abort "$arm s$s: expected exactly 3 moved tokens (seed + 2 save paths), got $ndiff"
	echo "$ARGV" | grep -q -- "$UNITS" || abort "$arm s$s: the 35 TEST units changed"
	echo "$ARGV" | grep -qE -- "--obs-cascade-dhat|--yaw-trim-ff|--refine-fitness" && abort "$arm s$s: a model-free / refine rule is broken"
	echo "$ARGV" | grep -q -- "--output-mode ctbr " || abort "$arm s$s: not ctbr"
	echo "$ARGV" | grep -q -- "--select-tail p99" || abort "$arm s$s: rule P missing"
	echo "$ARGV" | grep -q -- "--num-eval-folds 5 " || abort "$arm s$s: folds must be 5"
	v=$(validate "$ARGV"); vt=$(validate "$twin"); VAL_ARM=$v
	case "$v" in "OK $((31337000 + s)) | anchor nominal | "*) ;; *) abort "$arm s$s: mis-resolved: $v";; esac
	[ "${v#OK $((31337000 + s)) }" = "${vt#OK 31337005 }" ] || abort "$arm s$s: resolves differently from its s5 twin beyond the seed: '$v' vs '$vt'"
}
allin()
{
	local tag=$1 arm=$2 out rc r p
	out=$(cd $ROOT && nice -n 15 logs/controller/ctrl83/allin_after_end.sh $tag 2>&1); rc=$?
	r=$(echo "$out" | grep -E "^│ $arm( \([^)]*\))? +│" | head -1 | tr -s ' ')
	p=$(echo "$out" | grep '^\[allin-pos\]' | tail -1 | cut -c1-300)
	[ $rc -eq 0 ] && log "Q99 ALLIN $tag (all-in 10 s) rc=0: $r ${p:+| $p}" || log "Q99 ALLIN FAIL $tag rc=$rc: $(echo "$out" | tail -3 | tr '\n' ' ' | cut -c1-500)"
}
curve()
{
	local s=$1 ms out rc line=""
	for ms in 0 2 4 6 8 10 12; do
		out=$(cd /tmp && PYTHONPATH=$PP RAYON_NUM_THREADS=1 nice -n 15 $VENV/bin/python $ROOT/logs/controller/ctrl97/score97.py curve l2bnmiz_s$s $ms 2>&1); rc=$?
		[ $rc -eq 0 ] || { log "Q99 CURVE FAIL l2bnmiz_s$s ${ms} ms rc=$rc: $(echo "$out" | tail -2 | tr '\n' ' ' | cut -c1-300)"; continue; }
		line="$line ${ms}ms:$(echo "$out" | grep '^\[ctrl97\]' | tail -1 | grep -oE 'fails [0-9]+' | cut -d' ' -f2)f/$(echo "$out" | grep '^\[ctrl97\]' | tail -1 | grep -oE 'err [0-9.]+' | cut -d' ' -f2)"
	done
	log "Q99 CURVE l2bnmiz_s$s (fails/err deg per fixed latency, all-in levels, 10 s):$line"
}
# --- preflight ---
git -C $ROOT ls-files --error-unmatch $PREREG >/dev/null 2>&1 || abort "prereg $PREREG is not committed"
git -C $ROOT diff --quiet HEAD -- $PREREG || abort "prereg has uncommitted edits"
for p in $PINS; do git -C $ROOT ls-files --error-unmatch $p >/dev/null 2>&1 || abort "pin $p not committed"; done
git -C $ROOT diff --quiet HEAD -- src/wnn/control || abort "src/wnn/control has uncommitted edits"
abi_ok || abort "ram_controller / facade is not ABI $ABI"
N=0
for e in $QUEUE; do
	arm=${e%%:*}; s=${e##*:}
	case "$s" in 6|7|8|9|10) ;; *) abort "bad seed $s (CTRL-99 flies s6-s10)";; esac
	(cd $ROOT/logs/controller/ctrl83 && $VENV/bin/python -c "import cells as C; assert C.wnn_tag('${arm}_s$s') == '$(tag_of $s $arm)'") || abort "cells.py does not map ${arm}_s$s"
	tag=$(tag_of $s $arm)
	[ -f $L/$tag.done ] && continue
	[ -e $L/$tag.out ] && [ "$DRY" != 1 ] && abort "$tag.out already exists"
	build $s $arm; N=$((N + 1))
	[ "$DRY" = 1 ] && echo "DRY $tag  $VAL_ARM"
done
[ "$DRY" = 1 ] && { echo "DRY OK (Q99): $N runs validated"; exit 0; }
LOCK=/tmp/queue_n10.pid
[ -f $LOCK ] && kill -0 "$(cat $LOCK)" 2>/dev/null && abort "another Q99 driver is running"
echo $$ > $LOCK
log "Q99 armed (pid $$, ctrl99/queue_n10.sh): CTRL-99 n=10 extension (l2bnmi / l2bnmp / l2bnmiz s6-s10, read at n=7) = $N runs, ABI $ABI, prereg $PREREG"
while ctrl_busy; do sleep 30; done
log "Q99 START queue [$QUEUE]"
for e in $QUEUE; do
	arm=${e%%:*}; s=${e##*:}
	tag=$(tag_of $s $arm)
	[ -f $L/$tag.done ] && continue
	for st in $CTL/stop_after_s*; do [ -e "$st" ] || continue; n=${st##*_s}; [ "$s" -gt "$n" ] && { wait; rm -f $LOCK; log "Q99 STOPPED after s$n (stop file); queue [$QUEUE]"; exit 0; }; done
	[ -f $CTL/skip_$arm ] && { log "Q99 SKIP $tag (skip_$arm)"; continue; }
	git diff --quiet HEAD -- src/wnn/control || abort "src/wnn/control changed under the queue (before $tag)"
	build $s $arm
	while ctrl_busy; do sleep 30; done
	abi_ok || abort "not ABI $ABI (before $tag)"
	log "START $tag [Q99 $arm = $(what_of $arm)] (ABI $ABI, seed $((31337000 + s)), 35 units; recipe = flown $(tag5_of $arm) with the seed moved)"
	eval "set -- $ARGV"
	PYTHONPATH=src/wnn nice -n 5 /usr/bin/time -l $VENV/bin/python -u -m wnn.control.phased_ga "$@" > $L/$tag.out 2>&1
	rc=$?
	log "END $tag rc=$rc $(row $L/$tag.out)"
	if [ $rc -eq 0 ]; then
		touch $L/$tag.done
		if [ "$arm" = l2bnmiz ]; then { allin $tag $arm; curve $s; } & else allin $tag $arm & fi
	fi
done
wait
rm -f $LOCK
log "Q99 DONE queue [$QUEUE]"
