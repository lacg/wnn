#!/bin/bash
# CTRL-97 (Luiz 29/11/2026, MLP fairness): l2bnmiz = l2bnmi (THE base) + domain randomisation over the all-in ranges
# through the ABI-70 TRAINING-ONLY flags (the SAME ranges the DR MLPs train on, ctrl97/common97.py DR_FLAGS):
#   --train-motor-asym-range 0.64 1.00 --train-mass-jitter 0.38 --train-noise-scale 1.2
#   --train-motor-lag-range 0.16 0.24 --train-inertia-jitter 0.20 --train-latency-range 8 12
# s1-s3, paired vs l2bnmi sN. Prereg docs/ctrl97_mlp_fairness_prereg.md. Derived from ctrl95/queue_pi.sh (same checks).
# Reference of every argv = the FLOWN l2bnmi sN run (s1/s2 ABI 70, s3 ABI 73; v73 flag-off identical). Arm argv = that
# run's DEDUPED [argv] + ONLY the six training flags appended + the two save paths (tag ..._a73_..._gt_l2bnmiz_full_sN).
# Fixed-text check: arm argv minus its flags, tag -> l2bnmi tag == the l2bnmi DEDUPED [argv] byte for byte.
# Resolver check (ABI-73 phased_ga's own parser): the arm moves ONLY the 'train' tokens and the training-range keys
# ('new66 off' -> 'new66 MOVED <the six keys>'); lever tokens, calibration token and the digest of everything else
# (training-range keys + save paths excluded) equal l2bnmi's.
# After each END rc=0 (background, nice 15, CPU, report-only): ctrl83/allin_after_end.sh <tag> (all-in 10 s) ->
# 'Q97 ALLIN ...', then the latency curve (ctrl97/score97.py curve <id> 0..12) -> 'Q97 CURVE ...'.
# Waits for no phased_ga running; started by ctrl97/wait_then_q97.sh once CTRL-95 is DONE. START/END in runs.log;
# block lines 'Q97 ...'; ends 'Q97 DONE' (abort 'Q97 ABORT: why'). Dry run: Q97_DRY=1 (flies nothing).
ROOT=${Q97_ROOT:-/Users/lacg/wnn}
cd $ROOT || exit 1
SAVE=logs/controller/ctrl48  # the save paths phased_ga writes (relative to ROOT, as every flown argv carries)
L=${Q97_L:-$SAVE}
RUNS=$L/runs.log
VENV=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv
ABI=73
ALL_ARMS="l2bnmiz l2bnmpiz"
QUEUE=${Q97_QUEUE:-l2bnmiz:1 l2bnmiz:2 l2bnmiz:3}
DRY=${Q97_DRY:-0}
PREREG=docs/ctrl97_mlp_fairness_prereg.md
PREREG_HDR="^## Read"
PINS="tests/controller_ctrl83_flag_off.py tests/controller_ctrl87_flag_off.py tests/controller_ctrl89_flag_off.py tests/controller_ctrl84_flag_off.py tests/controller_ctrl92_flag_off.py"
UNITS="--test-seeds $(seq -f %.0f 99990101 99990135 | tr "\n" " ")"
CALIB="eps:200,regime:flown,ladder:quantile,yaw:dense,tilt:dense,gyroz:dense,gyroxy:dense_hold"
# Resolved lever tokens: ileak <integral_leak> <yaw_integral_leak> | rerr <tau> <axes mask> | priv <teacher token>
REF_TOK="ileak 0.9995 0.9995 rerr None 7 priv off"
DR_FLAGS="--train-motor-asym-range 0.64 1.00 --train-mass-jitter 0.38 --train-noise-scale 1.2 --train-motor-lag-range 0.16 0.24 --train-inertia-jitter 0.20 --train-latency-range 8 12"
# The l2bnmi reference's train / new66 tokens and what the arm must resolve them to (set from the Q97_DRY=1 output of
# the ABI-73 parser, checked by hand against the six flags).
REF_TRAIN="| train per_episode:0.2 fixed - - |"
REF_NEW="| new66 off |"
ARM_TRAIN="| train per_episode:0.219512 uniform:0.16,0.24 mass:0.38+noise:x1.2+asym:0.64,1 inertia:0.2+latency:8,12ms |"
ARM_NEW="| new66 MOVED train_motor_asym_range,train_motor_lag_range,train_mass_jitter,train_noise_scale,train_inertia_jitter,train_latency_range |"
PFX=C-S2-d_wposx2
MID=rf_c200_dc_biasin_ms01_P_both_L1_yld
PP=${Q97_PP:-$ROOT/src}
log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
abort() { [ "$DRY" = 1 ] || log "Q97 ABORT: $1"; echo "Q97 ABORT: $1" >&2; exit 1; }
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
		l2bnmiz) echo "$DR_FLAGS";;
		l2bnmpiz) echo "$DR_FLAGS --teacher-privileged --teacher-drop-infeasible";;
		*) echo "";;
	esac
}
tok_of()
{
	case "$1" in
		l2bnmiz) echo "$REF_TOK";;
		l2bnmpiz) echo "ileak 0.9995 0.9995 rerr None 7 priv privileged+drop_infeasible";;
	esac
}
what_of()
{
	case "$1" in
		l2bnmpiz) echo "l2bnmi + domain randomisation (the six l2bnmiz flags) + the PRIVILEGED allocation teacher (the two l2bnmpi flags): do the two routes to the position gain stack (CTRL-97 Amendment 3; all-in 10 s vs l2bnmi, auto-continue to s4-s5 only if no worse than the worse parent on every column)";;
		l2bnmiz) echo "l2bnmi (THE base) + domain randomisation over the all-in ranges (the six ABI-70 training-only flags, latency 8-12 ms included; identical to the DR MLPs): the WNN counterpart of the DR-trained MLP, so both learners get the same treatment (CTRL-97; all-in 10 s vs l2bnmi + the latency curve)";;
	esac
}
tag_of() { echo ${PFX}_a73_${MID}_gt_$2_full_s$1; }
# s1/s2 references flew on ABI 70, s3 and the CTRL-98 s4/s5 on ABI 73 (v73 is flag-off identical to ABI 70).
ref_of() { [ "$1" -ge 3 ] && echo ${PFX}_a73_${MID}_gt_l2bnmi_full_s$1 || echo ${PFX}_a70_${MID}_gt_l2bnmi_full_s$1; }
count() { echo "$1" | grep -o -- "$2" | wc -l | tr -d ' '; }
ctrl_busy() { pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" >/dev/null; }
abi_ok()
{
	(cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "import ram_controller as c, wnn.control._accel as f; assert c.ABI_VERSION == $ABI and f.EXPECTED_ABI == $ABI")
}
validate()
{
	(cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "
import hashlib, shlex, sys
from wnn.control import phased_ga as p
from wnn.control.evaluator import train_asym_token, train_lag_token, train_plant_token, train_jitter_token, teacher_priv_token
a = p.build_arg_parser().parse_args(shlex.split(sys.argv[1]))
ec = p.episode_config_from_args(a); p._resolve_ctbr(a, ec); p.resolve_block10_args(a); c = a._ctbr
skip = ('integral_leak', 'obs_rate_err', 'teacher_privileged', 'teacher_drop_infeasible', 'save_stage_checkpoints', 'save_winner', 'train_motor_asym_mag', 'train_motor_asym_range', 'train_motor_lag_range', 'train_mass_jitter', 'train_noise_scale', 'train_inertia_jitter', 'train_latency_range')
new = ('train_motor_asym_mag', 'train_motor_asym_range', 'train_motor_lag_range', 'train_mass_jitter', 'train_noise_scale', 'train_inertia_jitter', 'train_latency_range')
P = p.build_arg_parser(); bad = [k for k in new if getattr(a, k) != P.get_default(k) or getattr(a, k) not in (None, 0, 0.0, False)]
nt = 'new66 off' if not bad else 'new66 MOVED ' + ','.join(bad)
cskip = ('obs_rate_err_tau', 'obs_rate_err_axes')
rest = repr(sorted((k, repr(v)) for k, v in c.items() if k not in cskip)) + repr(sorted((k, repr(v)) for k, v in vars(a).items() if not k.startswith('_') and k not in skip))
print('OK', a.base_seed, a.delta_max_yaw, a.delta_leak_yaw, a.gyro_xy_ladder, 'lag', ec.motor_lag_s, ec.model_motor_lag_s, 'test-wear', ec.disturbance.motor_asym_mag, '| anchor', a.anchor_mass, ec.anchor_mass, '| train', train_asym_token(ec), train_lag_token(ec) or 'fixed', train_plant_token(ec) or '-', train_jitter_token(ec) or '-', '|', 'ileak', a.integral_leak, a.yaw_integral_leak, 'rerr', c.get('obs_rate_err_tau'), c.get('obs_rate_err_axes', 7), 'priv', teacher_priv_token(ec) or 'off', '|', p.calibration_from_args(a).token(), '|', nt, '|', a.num_eval_folds, len(a.test_seeds), a.test_seeds[0], a.test_seeds[-1], '|', hashlib.sha256(rest.encode()).hexdigest()[:16])" "$1" 2>&1 | tail -1)
}
# build(s, arm) -> sets ARGV, CLINE, VAL_REF, VAL_ARM, or aborts
build()
{
	local s=$1 arm=$2 tag ref flags back v vr want
	tag=$(tag_of $s $arm); ref=$(ref_of $s); flags=$(flags_of $arm)
	[ -n "$flags" ] || abort "$arm: no flags (unknown arm)"
	[ -f $L/$ref.done ] || abort "s$s: the l2bnmi reference $ref has not finished"
	RAWLINE=$(grep -a '^\[argv\] ' $L/$ref.out | cut -c8-)
	[ "$(echo "$RAWLINE" | grep -c .)" = 1 ] || abort "$ref: expected exactly one [argv] line"
	CLINE=$($VENV/bin/python $L/rebuild_argv.py $L/$ref.out argv 2>/dev/null) || abort "$ref: argv dedupe failed"
	[ "$(validate "$RAWLINE")" = "$(validate "$CLINE")" ] || abort "$ref: the deduped l2bnmi argv does not resolve like the flown one"
	[ "$(count "$CLINE" "--base-seed $((31337000 + s)) ")" = 1 ] || abort "$ref: does not carry --base-seed $((31337000 + s)) once"
	[ "$(count "$CLINE" "--anchor-mass nominal ")" = 1 ] || abort "$ref: not the l2bnm(i) base (--anchor-mass nominal)"
	[ "$(count "$CLINE" "--yaw-integral-leak 0.9995 ")" = 1 ] || abort "$ref: l2bnmi must pin the yaw leak (--yaw-integral-leak 0.9995) so --integral-leak moves roll/pitch only"
	[ "$(count "$CLINE" "--teacher mpcof ")" = 1 ] || abort "$ref: the privileged teacher needs --teacher mpcof in the base"
	[ "$(count "$CLINE" "--integral-leak 0.9995 ")" = 1 ] || abort "$ref: not l2bnmi (--integral-leak 0.9995 exactly once)"
	echo "$CLINE" | grep -qE -- "--obs-rate-err|--obs-rate-i|--obs-tilt-i|--train-|--obs-yaw-lead|--teacher-privileged|--teacher-drop|--expert-drives" && abort "$ref: the reference carries an arm / unexpected flag"
	ARGV=$($VENV/bin/python $L/rebuild_argv.py $L/$ref.out fly $SAVE/ckpt_$tag $SAVE/${tag}_winner.yaml.gz $flags 2>/dev/null) \
		|| abort "argv rebuild failed for $tag"
	[ "$(count "$ARGV " " $flags ")" = 1 ] || abort "$tag: the arm flags '$flags' not in the argv exactly once"
	back="$ARGV "; back=${back/ $flags / }; back=${back% }
	back=${back//$tag/$ref}
	[ "$back" = "$CLINE" ] || abort "$tag: argv minus flags+tag is not the l2bnmi s$s argv (diff: $(diff <(echo "$back" | tr ' ' '\n') <(echo "$CLINE" | tr ' ' '\n') | tr '\n' ' '))"
	echo "$ARGV" | grep -q -- "$UNITS" || abort "$tag: the 35 TEST units 99990101..135 changed"
	echo "$ARGV" | grep -q -- "--obs-cascade-dhat" && abort "$tag: an MPCOF observer flag is in the argv (model-free rule)"
	echo "$ARGV" | grep -q -- "--yaw-trim-ff" && abort "$tag: --yaw-trim-ff is in the argv (model-free rule)"
	echo "$ARGV" | grep -q -- "--refine-fitness" && abort "$tag: refine fitness must be off"
	echo "$ARGV" | grep -q -- "--output-mode ctbr " || abort "$tag: not --output-mode ctbr"
	echo "$ARGV" | grep -q -- "--obs-peraxis-i " || abort "$tag: --obs-peraxis-i missing (the roll/pitch integrals the leak acts on)"
	[ "$(count "$ARGV" "--gyro-xy-ladder dense_hold ")" = 1 ] || abort "$tag: the l2b gyro_x/y dense_hold ladder missing"
	[ "$(count "$ARGV" "--disturbance L4C ")" = 1 ] || abort "$tag: not --disturbance L4C"
	[ "$(count "$ARGV" "--motor-lag-s 0.20 ")" = 1 ] || abort "$tag: not --motor-lag-s 0.20"
	echo "$ARGV" | grep -q -- "--select-tail p99" || abort "$tag: rule P missing"
	echo "$ARGV" | grep -q -- "--num-eval-folds 5 " || abort "$tag: folds must be 5"
	vr=$(validate "$CLINE"); v=$(validate "$ARGV")
	VAL_REF=$vr; VAL_ARM=$v
	case "$vr" in "OK $((31337000 + s)) "*" dense_hold lag 0.2 None test-wear 0.2 | anchor nominal nominal | train per_episode:0.2 fixed - - | $REF_TOK | $CALIB | new66 off | 5 35 99990101 99990135 | "*) ;;
		*) abort "$ref: l2bnmi s$s does not resolve to the l2bnmi base: $vr";; esac
	want=${vr/| $REF_TOK |/| $(tok_of $arm) |}
	case "$vr" in *"| $REF_TOK |"*) ;; *) abort "$ref: the reference lever tokens are not '$REF_TOK'";; esac
	case "$want" in *"$REF_TRAIN"*"$REF_NEW"*) ;; *) abort "$ref: the reference train / new66 tokens are not '$REF_TRAIN' / '$REF_NEW'";; esac
	want=${want/"$REF_TRAIN"/"$ARM_TRAIN"}; want=${want/"$REF_NEW"/"$ARM_NEW"}
	[ "$v" = "$want" ] || abort "$tag: phased_ga refuses / mis-resolves the arm (want '$want'): $v"
}
allin()
{
	local tag=$1 arm=$2 out rc r p
	out=$(cd $ROOT && nice -n 15 logs/controller/ctrl83/allin_after_end.sh $tag 2>&1)
	rc=$?
	r=$(echo "$out" | grep -E "^│ $arm( \([^)]*\))? +│" | head -1 | tr -s ' ')
	p=$(echo "$out" | grep '^\[allin-pos\]' | tail -1 | cut -c1-300)
	if [ $rc -eq 0 ]; then
		log "Q97 ALLIN $tag (all-in 10 s) rc=0: $r ${p:+| $p}"
	else
		log "Q97 ALLIN FAIL $tag rc=$rc: $(echo "$out" | grep -v '^[│┌├└╞]' | tail -3 | tr '\n' ' ' | cut -c1-600) | row: $r"
	fi
}
curve()
{
	local tag=$1 s=$2 ms out rc line="" a
	a=${tag##*_gt_}; a=${a%_full_s*}
	for ms in 0 2 4 6 8 10 12; do
		out=$(cd /tmp && PYTHONPATH=$PP RAYON_NUM_THREADS=1 nice -n 15 $VENV/bin/python $ROOT/logs/controller/ctrl97/score97.py curve ${a}_s$s $ms 2>&1)
		rc=$?
		[ $rc -eq 0 ] || { log "Q97 CURVE FAIL ${a}_s$s ${ms} ms rc=$rc: $(echo "$out" | tail -2 | tr '\n' ' ' | cut -c1-400)"; continue; }
		line="$line ${ms}ms:$(echo "$out" | grep '^\[ctrl97\]' | tail -1 | grep -oE 'fails [0-9]+' | cut -d' ' -f2)f/$(echo "$out" | grep '^\[ctrl97\]' | tail -1 | grep -oE 'err [0-9.]+' | cut -d' ' -f2)"
	done
	log "Q97 CURVE ${a}_s$s (fails/err deg per fixed latency, all-in levels, 10 s):$line"
}
# --- preflight ---
for e in $QUEUE; do
	a=${e%%:*}; s=${e##*:}
	case " $ALL_ARMS " in *" $a "*) ;; *) abort "unknown arm '$a' in the queue";; esac
	case "$s" in 1|2|3|4|5) ;; *) abort "bad seed '$s' in the queue";; esac
done
git -C $ROOT ls-files --error-unmatch $PREREG >/dev/null 2>&1 || abort "prereg $PREREG is not committed"
git -C $ROOT diff --quiet HEAD -- $PREREG || abort "prereg $PREREG has uncommitted edits"
grep -q "$PREREG_HDR" $ROOT/$PREREG || abort "prereg rule section missing in $PREREG"
for p in $PINS; do git -C $ROOT ls-files --error-unmatch $p >/dev/null 2>&1 || abort "the flag-off pin $p is not committed"; done
git -C $ROOT diff --quiet HEAD -- src/wnn/control || abort "src/wnn/control has uncommitted edits"
abi_ok || abort "ram_controller / facade is not ABI $ABI"
for e in $QUEUE; do
	a=${e%%:*}; s=${e##*:}
	(cd $ROOT/logs/controller/ctrl83 && $VENV/bin/python -c "import cells as C; assert C.is_wnn('${a}_s$s') and C.wnn_tag('${a}_s$s') == '$(tag_of $s $a)'") \
		|| abort "ctrl83/cells.py does not map ${a}_s$s to $(tag_of $s $a) (the all-in readout would fail)"
	python3 -c "import re, sys; sys.path.insert(0, '$ROOT/scripts'); import ctrl_seed_table as T; d = {k.split()[0]: v for k, v in T.DEFAULT_ARMS}; assert re.search(d['$a'].replace('{s}', '$s'), '$(tag_of $s $a)')" \
		|| abort "scripts/ctrl_seed_table.py DEFAULT_ARMS does not show $(tag_of $s $a) as $a s$s"
done
N=0
for e in $QUEUE; do
	arm=${e%%:*}; s=${e##*:}
	tag=$(tag_of $s $arm)
	[ -f $L/$tag.done ] && continue
	[ -e $L/$tag.out ] && [ "$DRY" != 1 ] && abort "$tag.out already exists (never repeat a recipe on a seed / reuse a tag)"
	build $s $arm; N=$((N + 1))
	if [ "$DRY" = 1 ]; then
		echo "DRY $tag  (reference $(ref_of $s))"
		diff <(echo "$CLINE" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep '^[<>]' | grep -v -- "_full_s$s" | tr '\n' ' '; echo
		echo "  validate ref (l2bnmi): $VAL_REF"
		echo "  validate arm: $VAL_ARM"
	fi
done
[ "$DRY" = 1 ] && { echo "DRY OK (Q97): $N runs validated (queue: $QUEUE)"; exit 0; }

LOCK=/tmp/queue_iz.pid
[ -f $LOCK ] && kill -0 "$(cat $LOCK)" 2>/dev/null && abort "another Q97 driver is already running (pid $(cat $LOCK))"
echo $$ > $LOCK
log "Q97 armed (pid $$, ctrl97/queue_iz.sh): CTRL-97 l2bnmiz (l2bnmi base + all-in-range DR, training-only) = $N runs, one at a time, ABI $ABI; every argv validated vs its flown l2bnmi sN (prereg $PREREG); waiting for no phased_ga running"
while ctrl_busy; do sleep 30; done
log "Q97 START queue [$QUEUE]"
for e in $QUEUE; do
	arm=${e%%:*}; s=${e##*:}
	tag=$(tag_of $s $arm)
	[ -f $L/$tag.done ] && continue
	[ -e $L/$tag.out ] && abort "$tag.out exists without .done (void flight) — never reuse a tag"
	git diff --quiet HEAD -- src/wnn/control || abort "src/wnn/control changed under the queue (before $tag)"
	git diff --quiet HEAD -- $PREREG || abort "prereg edited under the queue (before $tag)"
	build $s $arm
	while ctrl_busy; do sleep 30; done
	abi_ok || abort "ram_controller / facade is not ABI $ABI (before $tag)"
	log "START $tag [Q97 $arm = $(what_of $arm)] (ABI $ABI, seed $((31337000 + s)), 35 units; reference $(ref_of $s))"
	eval "set -- $ARGV"
	PYTHONPATH=src/wnn nice -n 5 /usr/bin/time -l $VENV/bin/python -u -m wnn.control.phased_ga "$@" > $L/$tag.out 2>&1
	rc=$?
	log "END $tag rc=$rc $(row $L/$tag.out)"
	[ $rc -eq 0 ] && { touch $L/$tag.done; { allin $tag $arm; curve $tag $s; } & }
done
wait
rm -f $LOCK
log "Q97 DONE queue [$QUEUE]"
