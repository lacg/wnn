#!/bin/bash
# CTRL-95 (Luiz 29/11/2026): l2bnmpi = l2bnmi (THE base, adopted 29/11: l2bnm + --integral-leak 0.9995) + the CTRL-92
# privileged allocation teacher (--teacher-privileged --teacher-drop-infeasible), s1-s3, paired vs l2bnmi sN.
# Prereg docs/ctrl95_privileged_on_integrals_prereg.md. Derived from ctrl94/queue_v73.sh (same checks).
# Reference of every argv = the FLOWN l2bnmi sN run: s1/s2 on ABI 70 (..._a70_..._gt_l2bnmi_full_s{1,2}), s3 on ABI 73
# (..._a73_..._gt_l2bnmi_full_s3); v73 is flag-off identical to ABI 70. Arm argv = that run's DEDUPED [argv] + ONLY
# the two teacher flags appended + the two save paths (tag ..._a73_..._gt_l2bnmpi_full_sN).
# Fixed-text check: arm argv minus its flags, tag -> l2bnmi tag == the l2bnmi DEDUPED [argv] byte for byte.
# Resolver check (ABI-73 phased_ga's own parser): l2bnmi resolves to 'ileak 0.9995 0.9995 rerr None 7 priv off'; the
# arm moves ONLY the priv token; calibration token + digest of everything else (teacher keys + save paths excluded)
# equal; the seven ABI-70 training-range keys stay off ('new66 off').
# Pairing: l2bnmpi sN vs l2bnmi sN, rules A-D (C proportional, +5 % total fails) on THE experiment all-in at 10 s.
# MPCOF eq-info is THE comparator row. Waits for no phased_ga running.
# Wheel ram_controller + facade ABI $ABI (73) asserted before every flight; src/wnn/control must be clean; the prereg
# must be committed. A tag whose .out exists is never reused.
# START/END in runs.log; block lines 'Q95 ...'; ends 'Q95 DONE' (abort 'Q95 ABORT: why').
# After each END rc=0 (background, nice 15, CPU, report-only): logs/controller/ctrl83/allin_after_end.sh <tag> (all-in
# at 10 s + pos over the non-failed eps) -> 'Q95 ALLIN <tag> rc=..: <the arm's table row>'. A readout failure is
# logged and does NOT stop the queue.
# Dry run: Q95_DRY=1 prints per run the token diff vs its l2bnmi argv + both resolver lines; flies nothing.
# Started by ctrl95/wait_then_queue.sh (detached) once the l2bnmp s1 re-fly has ENDed, its all-in 10 s score landed
# and no controller runs.
ROOT=${Q95_ROOT:-/Users/lacg/wnn}
cd $ROOT || exit 1
SAVE=logs/controller/ctrl48  # the save paths phased_ga writes (relative to ROOT, as every flown argv carries)
L=${Q95_L:-$SAVE}
RUNS=$L/runs.log
VENV=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv
ABI=73
ALL_ARMS="l2bnmpi"
QUEUE=${Q95_QUEUE:-l2bnmpi:1 l2bnmpi:2 l2bnmpi:3}
DRY=${Q95_DRY:-0}
PREREG=docs/ctrl95_privileged_on_integrals_prereg.md
PREREG_HDR="^## Rule"
PINS="tests/controller_ctrl83_flag_off.py tests/controller_ctrl87_flag_off.py tests/controller_ctrl89_flag_off.py tests/controller_ctrl84_flag_off.py tests/controller_ctrl92_flag_off.py"
UNITS="--test-seeds $(seq -f %.0f 99990101 99990135 | tr "\n" " ")"
CALIB="eps:200,regime:flown,ladder:quantile,yaw:dense,tilt:dense,gyroz:dense,gyroxy:dense_hold"
# Resolved lever tokens: ileak <integral_leak> <yaw_integral_leak> | rerr <tau> <axes mask> | priv <teacher token>
REF_TOK="ileak 0.9995 0.9995 rerr None 7 priv off"
PFX=C-S2-d_wposx2
MID=rf_c200_dc_biasin_ms01_P_both_L1_yld
PP=${Q95_PP:-$ROOT/src}
log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
abort() { [ "$DRY" = 1 ] || log "Q95 ABORT: $1"; echo "Q95 ABORT: $1" >&2; exit 1; }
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
		l2bnmpi) echo "--teacher-privileged --teacher-drop-infeasible";;
		*) echo "";;
	esac
}
tok_of()
{
	case "$1" in
		l2bnmpi) echo "ileak 0.9995 0.9995 rerr None 7 priv privileged+drop_infeasible";;
	esac
}
what_of()
{
	case "$1" in
		l2bnmpi) echo "l2bnmi (THE base) + the PRIVILEGED allocation teacher (true plant, roll/pitch > collective > yaw under saturation, infeasible eps dropped; training-only): better labels on top of the real roll/pitch integrals close the steady/fails gap to MPCOF eq-info on all-in 10 s vs l2bnmi (rules A-D, C +5 %)";;
	esac
}
tag_of() { echo ${PFX}_a73_${MID}_gt_$2_full_s$1; }
ref_of() { [ "$1" = 3 ] && echo ${PFX}_a73_${MID}_gt_l2bnmi_full_s3 || echo ${PFX}_a70_${MID}_gt_l2bnmi_full_s$1; }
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
skip = ('integral_leak', 'obs_rate_err', 'teacher_privileged', 'teacher_drop_infeasible', 'save_stage_checkpoints', 'save_winner')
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
	[ "$want" != "$vr" ] || abort "$ref: the reference lever tokens are not '$REF_TOK'"
	[ "$v" = "$want" ] || abort "$tag: phased_ga refuses / mis-resolves the arm (want '$want'): $v"
}
allin()
{
	local tag=$1 arm=$2 out rc r p
	out=$(cd $ROOT && nice -n 15 logs/controller/ctrl83/allin_after_end.sh $tag 2>&1)
	rc=$?
	r=$(echo "$out" | grep -E "^│ $arm +│" | head -1 | tr -s ' ')
	p=$(echo "$out" | grep '^\[allin-pos\]' | tail -1 | cut -c1-300)
	if [ $rc -eq 0 ]; then
		log "Q95 ALLIN $tag (all-in 10 s) rc=0: $r ${p:+| $p}"
	else
		log "Q95 ALLIN FAIL $tag rc=$rc: $(echo "$out" | grep -v '^[│┌├└╞]' | tail -3 | tr '\n' ' ' | cut -c1-600) | row: $r"
	fi
}
# --- preflight ---
for e in $QUEUE; do
	a=${e%%:*}; s=${e##*:}
	case " $ALL_ARMS " in *" $a "*) ;; *) abort "unknown arm '$a' in the queue";; esac
	case "$s" in 1|2|3) ;; *) abort "bad seed '$s' in the queue";; esac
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
	python3 -c "import re, sys; sys.path.insert(0, '$ROOT/scripts'); import ctrl_seed_table as T; d = dict(T.DEFAULT_ARMS); assert re.search(d['$a'].replace('{s}', '$s'), '$(tag_of $s $a)')" \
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
[ "$DRY" = 1 ] && { echo "DRY OK (Q95): $N runs validated (queue: $QUEUE)"; exit 0; }

LOCK=/tmp/queue_pi.pid
[ -f $LOCK ] && kill -0 "$(cat $LOCK)" 2>/dev/null && abort "another Q95 driver is already running (pid $(cat $LOCK))"
echo $$ > $LOCK
log "Q95 armed (pid $$, ctrl95/queue_pi.sh): CTRL-95 l2bnmpi (l2bnmi base + privileged teacher) = $N runs, one at a time, ABI $ABI; every argv validated vs its flown l2bnmi sN (prereg $PREREG); waiting for no phased_ga running"
while ctrl_busy; do sleep 30; done
log "Q95 START queue [$QUEUE]"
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
	log "START $tag [Q95 $arm = $(what_of $arm)] (ABI $ABI, seed $((31337000 + s)), 35 units; reference $(ref_of $s))"
	eval "set -- $ARGV"
	PYTHONPATH=src/wnn nice -n 5 /usr/bin/time -l $VENV/bin/python -u -m wnn.control.phased_ga "$@" > $L/$tag.out 2>&1
	rc=$?
	log "END $tag rc=$rc $(row $L/$tag.out)"
	[ $rc -eq 0 ] && { touch $L/$tag.done; allin $tag $arm & }
done
wait
rm -f $LOCK
log "Q95 DONE queue [$QUEUE]"
