#!/bin/bash
# CTRL-94 (Luiz 28/11/2026): THE controller queue on controller v73 (ABI 73 = MLP head + privileged teacher, installed
# 21:10 EST, merge cbc27839). Prereg docs/ctrl94_v73_queue_prereg.md. Derived from ctrl91/ab_lev91b.sh (same checks).
#   1. CTRL-91b remainder (the ABI-70 l2bnmi s1/s2 + l2bnmr s1 stay valid: v73 is flag-off identical):
#        l2bnmr s2, l2bnmi s3, l2bnmr s3
#   2. l2bnmri = l2bnm + --integral-leak 0.9995 --obs-rate-err            (both CTRL-91 levers)
#   3. l2bnmp  = l2bnm + --teacher-privileged --teacher-drop-infeasible  (CTRL-92 privileged allocation teacher;
#                TRAINING-only DAgger teacher; the student, TEST units and rivals are unchanged)
#   order: 1, then 2 and 3 interleaved seed-major (ri s1, p s1, ri s2, p s2, ri s3, p s3) = 9 runs, one at a time.
# Reference of every argv = the FLOWN l2bnm sN run (..._a66_..._gt_l2bnm_full_sN). Arm argv = that run's DEDUPED
# [argv] + ONLY the arm's flags appended + the two save paths (tag ..._a73_..._gt_<arm>_full_sN).
# Fixed-text check: arm argv minus its flags, tag -> l2bnm tag == the l2bnm DEDUPED [argv] byte for byte.
# Resolver check (ABI-73 phased_ga's own parser + episode_config + _resolve_ctbr + resolve_block10_args + calibration
# token): l2bnm resolves to 'ileak 0.99 0.9995 rerr None 7 priv off'; the arm moves ONLY its tokens; calibration
# token + digest of everything else (every parsed key minus the lever keys, the resolved ctbr) equal. The seven
# ABI-70 training-range keys must stay flag-off ('new66 off'); the two ABI-72 teacher keys are in the priv token.
# Flag-off == the previous build is pinned by tests/controller_ctrl84_flag_off.py + controller_ctrl92_flag_off.py
# (+ ctrl83/87/89 for the earlier ABIs).
# Pairing: <arm> sN vs l2bnm sN, rules A-D (C proportional, +5 % total fails) on THE experiment all-in at 120 s.
# MPCOF eq-info is THE comparator row. Waits for no phased_ga running (the CTRL-84 MLP campaign is a plain python
# driver, not phased_ga: it runs beside this queue by design).
# Wheel ram_controller + facade ABI $ABI (73) asserted before every flight; src/wnn/control must be clean; the prereg
# must be committed. A tag whose .out exists is never reused.
# START/END in runs.log; block lines 'Q94 ...'; ends 'Q94 DONE' (abort 'Q94 ABORT: why').
# After each END rc=0 (background, nice 15, CPU, report-only): logs/controller/ctrl83/allin_after_end.sh <tag> (all-in
# at 120 s + pos over the non-failed eps) -> 'Q94 ALLIN <tag> rc=..: <the arm's table row>'. A readout failure is
# logged and does NOT stop the queue.
# Dry run: Q94_DRY=1 prints per run the token diff vs its l2bnm argv + both resolver lines; flies nothing.
ROOT=${Q94_ROOT:-/Users/lacg/wnn}
cd $ROOT || exit 1
SAVE=logs/controller/ctrl48  # the save paths phased_ga writes (relative to ROOT, as every flown argv carries)
L=${Q94_L:-$SAVE}
RUNS=$L/runs.log
VENV=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv
ABI=73
ALL_ARMS="l2bnmi l2bnmr l2bnmri l2bnmp"
QUEUE=${Q94_QUEUE:-l2bnmr:2 l2bnmi:3 l2bnmr:3 l2bnmri:1 l2bnmp:1 l2bnmri:2 l2bnmp:2 l2bnmri:3 l2bnmp:3}
DRY=${Q94_DRY:-0}
PREREG=docs/ctrl94_v73_queue_prereg.md
PREREG_HDR="^## Rule"
PINS="tests/controller_ctrl83_flag_off.py tests/controller_ctrl87_flag_off.py tests/controller_ctrl89_flag_off.py tests/controller_ctrl84_flag_off.py tests/controller_ctrl92_flag_off.py"
UNITS="--test-seeds $(seq -f %.0f 99990101 99990135 | tr "\n" " ")"
CALIB="eps:200,regime:flown,ladder:quantile,yaw:dense,tilt:dense,gyroz:dense,gyroxy:dense_hold"
# Resolved lever tokens: ileak <integral_leak> <yaw_integral_leak> | rerr <tau> <axes mask> | priv <teacher token>
REF_TOK="ileak 0.99 0.9995 rerr None 7 priv off"
PFX=C-S2-d_wposx2
MID=rf_c200_dc_biasin_ms01_P_both_L1_yld
PP=${Q94_PP:-$ROOT/src}
log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
abort() { [ "$DRY" = 1 ] || log "Q94 ABORT: $1"; echo "Q94 ABORT: $1" >&2; exit 1; }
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
		l2bnmi) echo "--integral-leak 0.9995";;
		l2bnmr) echo "--obs-rate-err";;
		l2bnmri) echo "--integral-leak 0.9995 --obs-rate-err";;
		l2bnmp) echo "--teacher-privileged --teacher-drop-infeasible";;
		*) echo "";;
	esac
}
tok_of()
{
	case "$1" in
		l2bnmi) echo "ileak 0.9995 0.9995 rerr None 7 priv off";;
		l2bnmr) echo "ileak 0.99 0.9995 rerr 0.05 7 priv off";;
		l2bnmri) echo "ileak 0.9995 0.9995 rerr 0.05 7 priv off";;
		l2bnmp) echo "ileak 0.99 0.9995 rerr None 7 priv privileged+drop_infeasible";;
	esac
}
what_of()
{
	case "$1" in
		l2bnmi) echo "l2bnm + roll/pitch integral leak 0.99 -> 0.9995 (~2 s, like yaw): a TRUE integrator for the sustained wear torque on all-in vs l2bnm (rules A-D, C +5 %)";;
		l2bnmr) echo "l2bnm + --obs-rate-err (measured rate-loop error, tau 0.05 s, roll/pitch/yaw): the lag-driven transient + yaw hold on all-in vs l2bnm (rules A-D, C +5 %)";;
		l2bnmri) echo "l2bnm + BOTH CTRL-91 levers (integral leak 0.9995 + --obs-rate-err): do the integrator and the rate-error input compose on all-in vs l2bnm (rules A-D, C +5 %)";;
		l2bnmp) echo "l2bnm + the PRIVILEGED allocation teacher (true plant, roll/pitch > collective > yaw under saturation, infeasible eps dropped; training-only): better labels under wear/saturation close the steady/fails gap on all-in vs l2bnm (rules A-D, C +5 %)";;
	esac
}
tag_of() { echo ${PFX}_a73_${MID}_gt_$2_full_s$1; }
ref_of() { echo ${PFX}_a66_${MID}_gt_l2bnm_full_s$1; }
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
	[ -f $L/$ref.done ] || abort "s$s: the l2bnm reference $ref has not finished"
	RAWLINE=$(grep -a '^\[argv\] ' $L/$ref.out | cut -c8-)
	[ "$(echo "$RAWLINE" | grep -c .)" = 1 ] || abort "$ref: expected exactly one [argv] line"
	CLINE=$($VENV/bin/python $L/rebuild_argv.py $L/$ref.out argv 2>/dev/null) || abort "$ref: argv dedupe failed"
	[ "$(validate "$RAWLINE")" = "$(validate "$CLINE")" ] || abort "$ref: the deduped l2bnm argv does not resolve like the flown one"
	[ "$(count "$CLINE" "--base-seed $((31337000 + s)) ")" = 1 ] || abort "$ref: does not carry --base-seed $((31337000 + s)) once"
	[ "$(count "$CLINE" "--anchor-mass nominal ")" = 1 ] || abort "$ref: not the l2bnm base (--anchor-mass nominal)"
	[ "$(count "$CLINE" "--yaw-integral-leak 0.9995 ")" = 1 ] || abort "$ref: l2bnm must pin the yaw leak (--yaw-integral-leak 0.9995) so --integral-leak moves roll/pitch only"
	[ "$(count "$CLINE" "--teacher mpcof ")" = 1 ] || abort "$ref: the privileged teacher needs --teacher mpcof in the base"
	echo "$CLINE" | grep -qE -- "--integral-leak |--obs-rate-err|--obs-rate-i|--obs-tilt-i|--train-|--obs-yaw-lead|--teacher-privileged|--teacher-drop|--expert-drives" && abort "$ref: the reference carries an arm / unexpected flag"
	ARGV=$($VENV/bin/python $L/rebuild_argv.py $L/$ref.out fly $SAVE/ckpt_$tag $SAVE/${tag}_winner.yaml.gz $flags 2>/dev/null) \
		|| abort "argv rebuild failed for $tag"
	[ "$(count "$ARGV " " $flags ")" = 1 ] || abort "$tag: the arm flags '$flags' not in the argv exactly once"
	back="$ARGV "; back=${back/ $flags / }; back=${back% }
	back=${back//$tag/$ref}
	[ "$back" = "$CLINE" ] || abort "$tag: argv minus flags+tag is not the l2bnm s$s argv (diff: $(diff <(echo "$back" | tr ' ' '\n') <(echo "$CLINE" | tr ' ' '\n') | tr '\n' ' '))"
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
		*) abort "$ref: l2bnm s$s does not resolve to the l2bnm base: $vr";; esac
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
		log "Q94 ALLIN $tag (all-in 120 s) rc=0: $r ${p:+| $p}"
	else
		log "Q94 ALLIN FAIL $tag rc=$rc: $(echo "$out" | grep -v '^[│┌├└╞]' | tail -3 | tr '\n' ' ' | cut -c1-600) | row: $r"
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
		echo "  validate ref (l2bnm): $VAL_REF"
		echo "  validate arm: $VAL_ARM"
	fi
done
[ "$DRY" = 1 ] && { echo "DRY OK (Q94): $N runs validated (queue: $QUEUE)"; exit 0; }

LOCK=/tmp/queue_v73.pid
[ -f $LOCK ] && kill -0 "$(cat $LOCK)" 2>/dev/null && abort "another Q94 driver is already running (pid $(cat $LOCK))"
echo $$ > $LOCK
log "Q94 armed (pid $$, ctrl94/queue_v73.sh): controller v73 queue = CTRL-91b remainder (l2bnmr s2, l2bnmi s3, l2bnmr s3) + l2bnmri (both levers) + l2bnmp (privileged teacher) s1-s3 interleaved = $N runs, one at a time, ABI $ABI; every argv validated vs its flown l2bnm sN (prereg $PREREG); waiting for no phased_ga running"
while ctrl_busy; do sleep 30; done
log "Q94 START queue [$QUEUE]"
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
	log "START $tag [Q94 $arm = $(what_of $arm)] (ABI $ABI, seed $((31337000 + s)), 35 units; reference $(ref_of $s))"
	eval "set -- $ARGV"
	PYTHONPATH=src/wnn nice -n 5 /usr/bin/time -l $VENV/bin/python -u -m wnn.control.phased_ga "$@" > $L/$tag.out 2>&1
	rc=$?
	log "END $tag rc=$rc $(row $L/$tag.out)"
	[ $rc -eq 0 ] && { touch $L/$tag.done; allin $tag $arm & }
done
wait
rm -f $LOCK
log "Q94 DONE queue [$QUEUE]"
