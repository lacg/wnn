#!/bin/bash
# CTRL-98 (Luiz 29/11/2026): l2bnmi (THE base), l2bnmp, l2bnmpi to n = 5 — s4 and s5, seed-major, one at a time.
# Prereg docs/ctrl98_n5_extension_prereg.md. Derived from ctrl95/queue_pi.sh (same checks) + two new ones.
# No l2bnm/l2bnmi s4-s5 exists, so the reference of every argv = the FLOWN l2b sN (ABI 63, ..._a63_..._gt_l2b_full_sN).
# Arm argv = that run's DEDUPED [argv] + ONLY the arm's flags appended + the two save paths (tag ..._a73_..._gt_<arm>_full_sN).
# Checks (dry run and before every flight; any failure aborts):
#   1 fixed text   : arm argv minus flags, tag -> l2b tag == the l2b sN deduped argv byte for byte
#   2 flown twin   : the same construction on l2b s3 == the FLOWN <arm>_s3 deduped argv byte for byte
#   3 seed transport: arm sN argv with --base-seed 3133700N -> 31337003 and _full_sN -> _full_s3 == the s3 twin
#   4 resolver     : ABI-73 phased_ga resolves the arm to seed 3133700N + its lever tokens + anchor nominal + the
#                    calibration token + new66 off + 5 folds / 35 units; every resolved field but seed+digest == twin's
# Skip an arm: touch logs/controller/ctrl98/skip_<arm> (checked before each of its runs; a flying run is never killed).
# START/END in runs.log; block lines 'Q98 ...'; ends 'Q98 DONE' (abort 'Q98 ABORT: why').
# After each END rc=0 (background, nice 15): ctrl83/allin_after_end.sh <tag> -> 'Q98 ALLIN <tag> ...: <row>'.
# Dry run: Q98_DRY=1 (flies nothing; a twin whose s3 has not finished is reported 'twin pending', not an abort).
ROOT=${Q98_ROOT:-/Users/lacg/wnn}
cd $ROOT || exit 1
SAVE=logs/controller/ctrl48
L=${Q98_L:-$SAVE}
RUNS=$L/runs.log
VENV=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv
ABI=73
ALL_ARMS="l2bnmi l2bnmp l2bnmpi"
QUEUE=${Q98_QUEUE:-l2bnmi:4 l2bnmp:4 l2bnmpi:4 l2bnmi:5 l2bnmp:5 l2bnmpi:5}
DRY=${Q98_DRY:-0}
SKIPD=$ROOT/logs/controller/ctrl98
PREREG=docs/ctrl98_n5_extension_prereg.md
PREREG_HDR="^## Read"
PINS="tests/controller_ctrl83_flag_off.py tests/controller_ctrl87_flag_off.py tests/controller_ctrl89_flag_off.py tests/controller_ctrl84_flag_off.py tests/controller_ctrl92_flag_off.py"
UNITS="--test-seeds $(seq -f %.0f 99990101 99990135 | tr "\n" " ")"
CALIB="eps:200,regime:flown,ladder:quantile,yaw:dense,tilt:dense,gyroz:dense,gyroxy:dense_hold"
PFX=C-S2-d_wposx2
MID=rf_c200_dc_biasin_ms01_P_both_L1_yld
PP=${Q98_PP:-$ROOT/src}
log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
abort() { [ "$DRY" = 1 ] || log "Q98 ABORT: $1"; echo "Q98 ABORT: $1" >&2; exit 1; }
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
		l2bnmpi) echo "--anchor-mass nominal --integral-leak 0.9995 --teacher-privileged --teacher-drop-infeasible";;
		*) echo "";;
	esac
}
tok_of()
{
	case "$1" in
		l2bnmi) echo "ileak 0.9995 0.9995 rerr None 7 priv off";;
		l2bnmp) echo "ileak 0.99 0.9995 rerr None 7 priv privileged+drop_infeasible";;
		l2bnmpi) echo "ileak 0.9995 0.9995 rerr None 7 priv privileged+drop_infeasible";;
	esac
}
what_of()
{
	case "$1" in
		l2bnmi) echo "l2bnmi = THE base (l2bnm + --integral-leak 0.9995), seeds 4-5: the n=5 pairing partner of l2bnmpi / l2bnmp";;
		l2bnmp) echo "l2bnmp = l2bnm + the PRIVILEGED allocation teacher (no leak), seeds 4-5: context arm at n=5 vs l2bnmi";;
		l2bnmpi) echo "l2bnmpi = l2bnmi + the PRIVILEGED allocation teacher, seeds 4-5: do better labels on the real integrals hold up at n=5 (rules A-D vs l2bnmi, C +5 %)";;
	esac
}
tag_of() { echo ${PFX}_a73_${MID}_gt_$2_full_s$1; }
ref_of() { echo ${PFX}_a63_${MID}_gt_l2b_full_s$1; }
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
skip = ('integral_leak', 'obs_rate_err', 'teacher_privileged', 'teacher_drop_infeasible', 'save_stage_checkpoints', 'save_winner', 'base_seed')
new = ('train_motor_asym_mag', 'train_motor_asym_range', 'train_motor_lag_range', 'train_mass_jitter', 'train_noise_scale', 'train_inertia_jitter', 'train_latency_range')
P = p.build_arg_parser(); bad = [k for k in new if getattr(a, k) != P.get_default(k) or getattr(a, k) not in (None, 0, 0.0, False)]
nt = 'new66 off' if not bad else 'new66 MOVED ' + ','.join(bad)
cskip = ('obs_rate_err_tau', 'obs_rate_err_axes')
rest = repr(sorted((k, repr(v)) for k, v in c.items() if k not in cskip)) + repr(sorted((k, repr(v)) for k, v in vars(a).items() if not k.startswith('_') and k not in skip))
print('OK', a.base_seed, a.delta_max_yaw, a.delta_leak_yaw, a.gyro_xy_ladder, 'lag', ec.motor_lag_s, ec.model_motor_lag_s, 'test-wear', ec.disturbance.motor_asym_mag, '| anchor', a.anchor_mass, ec.anchor_mass, '| train', train_asym_token(ec), train_lag_token(ec) or 'fixed', train_plant_token(ec) or '-', train_jitter_token(ec) or '-', '|', 'ileak', a.integral_leak, a.yaw_integral_leak, 'rerr', c.get('obs_rate_err_tau'), c.get('obs_rate_err_axes', 7), 'priv', teacher_priv_token(ec) or 'off', '|', p.calibration_from_args(a).token(), '|', nt, '|', a.num_eval_folds, len(a.test_seeds), a.test_seeds[0], a.test_seeds[-1], '|', hashlib.sha256(rest.encode()).hexdigest()[:16])" "$1" 2>&1 | tail -1)
}
# arm_argv(s, arm) -> the arm's fly argv on l2b sN (stdout), or empty
arm_argv()
{
	local tag=$(tag_of $1 $2)
	$VENV/bin/python $L/rebuild_argv.py $L/$(ref_of $1).out fly $SAVE/ckpt_$tag $SAVE/${tag}_winner.yaml.gz $(flags_of $2) 2>/dev/null
}
# build(s, arm) -> sets ARGV, CLINE, VAL_ARM, TWIN_NOTE, or aborts
build()
{
	local s=$1 arm=$2 tag ref flags back v vt twin flown moved
	tag=$(tag_of $s $arm); ref=$(ref_of $s); flags=$(flags_of $arm)
	[ -n "$flags" ] || abort "$arm: no flags (unknown arm)"
	[ -f $L/$ref.done ] || abort "s$s: the l2b reference $ref has not finished"
	[ -f $L/$(ref_of 3).done ] || abort "the l2b s3 reference has not finished"
	RAWLINE=$(grep -a '^\[argv\] ' $L/$ref.out | cut -c8-)
	[ "$(echo "$RAWLINE" | grep -c .)" = 1 ] || abort "$ref: expected exactly one [argv] line"
	CLINE=$($VENV/bin/python $L/rebuild_argv.py $L/$ref.out argv 2>/dev/null) || abort "$ref: argv dedupe failed"
	[ "$(validate "$RAWLINE")" = "$(validate "$CLINE")" ] || abort "$ref: the deduped l2b argv does not resolve like the flown one"
	[ "$(count "$CLINE" "--base-seed $((31337000 + s)) ")" = 1 ] || abort "$ref: does not carry --base-seed $((31337000 + s)) once"
	[ "$(count "$CLINE" "--yaw-integral-leak 0.9995 ")" = 1 ] || abort "$ref: l2b must pin the yaw leak (--yaw-integral-leak 0.9995)"
	[ "$(count "$CLINE" "--teacher mpcof ")" = 1 ] || abort "$ref: the privileged teacher needs --teacher mpcof in the base"
	echo "$CLINE" | grep -qE -- "--anchor-mass |--integral-leak |--obs-rate-err|--obs-rate-i|--obs-tilt-i|--train-|--obs-yaw-lead|--teacher-privileged|--teacher-drop|--expert-drives" && abort "$ref: the l2b reference carries an arm / unexpected flag"
	ARGV=$(arm_argv $s $arm) || abort "argv rebuild failed for $tag"
	[ -n "$ARGV" ] || abort "argv rebuild empty for $tag"
	# 1 fixed text
	[ "$(count "$ARGV " " $flags ")" = 1 ] || abort "$tag: the arm flags '$flags' not in the argv exactly once"
	back="$ARGV "; back=${back/ $flags / }; back=${back% }
	back=${back//$tag/$ref}
	[ "$back" = "$CLINE" ] || abort "$tag: argv minus flags+tag is not the l2b s$s argv (diff: $(diff <(echo "$back" | tr ' ' '\n') <(echo "$CLINE" | tr ' ' '\n') | tr '\n' ' '))"
	# 2 flown twin (s3)
	twin=$(arm_argv 3 $arm) || abort "$arm: s3 twin rebuild failed"
	if [ -f $L/$(tag_of 3 $arm).done ]; then
		flown=$($VENV/bin/python $L/rebuild_argv.py $L/$(tag_of 3 $arm).out argv 2>/dev/null) || abort "$arm s3: flown argv dedupe failed"
		[ "$twin" = "$flown" ] || abort "$arm: l2b s3 + '$flags' is not the FLOWN $arm s3 argv (diff: $(diff <(echo "$twin" | tr ' ' '\n') <(echo "$flown" | tr ' ' '\n') | tr '\n' ' '))"
		TWIN_NOTE="twin = flown $arm s3 byte for byte"
	else
		[ "$DRY" = 1 ] || abort "$arm s3 has not finished: the flown-twin check cannot run"
		TWIN_NOTE="twin pending ($arm s3 not finished)"
	fi
	# 3 seed transport
	moved="$ARGV"; moved=${moved//--base-seed $((31337000 + s)) /--base-seed 31337003 }; moved=${moved//_full_s$s/_full_s3}
	[ "$moved" = "$twin" ] || abort "$tag: moving seed $s -> 3 does not give the s3 twin (diff: $(diff <(echo "$moved" | tr ' ' '\n') <(echo "$twin" | tr ' ' '\n') | tr '\n' ' '))"
	# standing checks
	echo "$ARGV" | grep -q -- "$UNITS" || abort "$tag: the 35 TEST units 99990101..135 changed"
	echo "$ARGV" | grep -q -- "--obs-cascade-dhat" && abort "$tag: an MPCOF observer flag is in the argv (model-free rule)"
	echo "$ARGV" | grep -q -- "--yaw-trim-ff" && abort "$tag: --yaw-trim-ff is in the argv (model-free rule)"
	echo "$ARGV" | grep -q -- "--refine-fitness" && abort "$tag: refine fitness must be off"
	echo "$ARGV" | grep -q -- "--output-mode ctbr " || abort "$tag: not --output-mode ctbr"
	echo "$ARGV" | grep -q -- "--obs-peraxis-i " || abort "$tag: --obs-peraxis-i missing"
	[ "$(count "$ARGV" "--gyro-xy-ladder dense_hold ")" = 1 ] || abort "$tag: the l2b gyro_x/y dense_hold ladder missing"
	[ "$(count "$ARGV" "--disturbance L4C ")" = 1 ] || abort "$tag: not --disturbance L4C"
	[ "$(count "$ARGV" "--motor-lag-s 0.20 ")" = 1 ] || abort "$tag: not --motor-lag-s 0.20"
	echo "$ARGV" | grep -q -- "--select-tail p99" || abort "$tag: rule P missing"
	echo "$ARGV" | grep -q -- "--num-eval-folds 5 " || abort "$tag: folds must be 5"
	# 4 resolver
	v=$(validate "$ARGV"); vt=$(validate "$twin")
	VAL_ARM=$v
	case "$v" in "OK $((31337000 + s)) "*" dense_hold lag 0.2 None test-wear 0.2 | anchor nominal nominal | train per_episode:0.2 fixed - - | $(tok_of $arm) | $CALIB | new66 off | 5 35 99990101 99990135 | "*) ;;
		*) abort "$tag: phased_ga mis-resolves the arm: $v";; esac
	[ "${v#OK $((31337000 + s)) }" = "${vt#OK 31337003 }" ] || abort "$tag: resolves differently from its s3 twin beyond the seed: '$v' vs '$vt'"
}
allin()
{
	local tag=$1 arm=$2 out rc r p
	out=$(cd $ROOT && nice -n 15 logs/controller/ctrl83/allin_after_end.sh $tag 2>&1)
	rc=$?
	r=$(echo "$out" | grep -E "^│ $arm( \(base\))? +│" | head -1 | tr -s ' ')
	p=$(echo "$out" | grep '^\[allin-pos\]' | tail -1 | cut -c1-300)
	if [ $rc -eq 0 ]; then
		log "Q98 ALLIN $tag (all-in 10 s) rc=0: $r ${p:+| $p}"
	else
		log "Q98 ALLIN FAIL $tag rc=$rc: $(echo "$out" | grep -v '^[│┌├└╞]' | tail -3 | tr '\n' ' ' | cut -c1-600) | row: $r"
	fi
}
# --- preflight ---
for e in $QUEUE; do
	a=${e%%:*}; s=${e##*:}
	case " $ALL_ARMS " in *" $a "*) ;; *) abort "unknown arm '$a' in the queue";; esac
	case "$s" in 4|5) ;; *) abort "bad seed '$s' in the queue (CTRL-98 flies s4/s5 only)";; esac
done
git -C $ROOT ls-files --error-unmatch $PREREG >/dev/null 2>&1 || abort "prereg $PREREG is not committed"
git -C $ROOT diff --quiet HEAD -- $PREREG || abort "prereg $PREREG has uncommitted edits"
grep -q "$PREREG_HDR" $ROOT/$PREREG || abort "prereg read section missing in $PREREG"
for p in $PINS; do git -C $ROOT ls-files --error-unmatch $p >/dev/null 2>&1 || abort "the flag-off pin $p is not committed"; done
git -C $ROOT diff --quiet HEAD -- src/wnn/control || abort "src/wnn/control has uncommitted edits"
abi_ok || abort "ram_controller / facade is not ABI $ABI"
for e in $QUEUE; do
	a=${e%%:*}; s=${e##*:}
	(cd $ROOT/logs/controller/ctrl83 && $VENV/bin/python -c "import cells as C; assert C.is_wnn('${a}_s$s') and C.wnn_tag('${a}_s$s') == '$(tag_of $s $a)'") \
		|| abort "ctrl83/cells.py does not map ${a}_s$s to $(tag_of $s $a) (the all-in readout would fail)"
	python3 -c "import re, sys; sys.path.insert(0, '$ROOT/scripts'); import ctrl_seed_table as T; d = {k.split(' (')[0]: v for k, v in T.DEFAULT_ARMS}; assert re.search(d['$a'].replace('{s}', '$s'), '$(tag_of $s $a)')" \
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
		echo "DRY $tag  (reference $(ref_of $s)) — $TWIN_NOTE"
		diff <(echo "$CLINE" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep '^[<>]' | grep -v -- "_full_s$s" | tr '\n' ' '; echo
		echo "  validate arm: $VAL_ARM"
	fi
done
[ "$DRY" = 1 ] && { echo "DRY OK (Q98): $N runs validated (queue: $QUEUE)"; exit 0; }

LOCK=/tmp/queue_n5.pid
[ -f $LOCK ] && kill -0 "$(cat $LOCK)" 2>/dev/null && abort "another Q98 driver is already running (pid $(cat $LOCK))"
echo $$ > $LOCK
log "Q98 armed (pid $$, ctrl98/queue_n5.sh): CTRL-98 n=5 extension (l2bnmi / l2bnmp / l2bnmpi s4-s5) = $N runs, one at a time, ABI $ABI; every argv validated vs l2b sN + its flown s3 twin (prereg $PREREG); waiting for no phased_ga running"
while ctrl_busy; do sleep 30; done
log "Q98 START queue [$QUEUE]"
for e in $QUEUE; do
	arm=${e%%:*}; s=${e##*:}
	tag=$(tag_of $s $arm)
	[ -f $L/$tag.done ] && continue
	[ -f $SKIPD/skip_$arm ] && { log "Q98 SKIP $tag (skip_$arm present)"; continue; }
	[ -e $L/$tag.out ] && abort "$tag.out exists without .done (void flight) — never reuse a tag"
	git diff --quiet HEAD -- src/wnn/control || abort "src/wnn/control changed under the queue (before $tag)"
	git diff --quiet HEAD -- $PREREG || abort "prereg edited under the queue (before $tag)"
	build $s $arm
	while ctrl_busy; do sleep 30; done
	abi_ok || abort "ram_controller / facade is not ABI $ABI (before $tag)"
	log "START $tag [Q98 $arm = $(what_of $arm)] (ABI $ABI, seed $((31337000 + s)), 35 units; reference $(ref_of $s))"
	eval "set -- $ARGV"
	PYTHONPATH=src/wnn nice -n 5 /usr/bin/time -l $VENV/bin/python -u -m wnn.control.phased_ga "$@" > $L/$tag.out 2>&1
	rc=$?
	log "END $tag rc=$rc $(row $L/$tag.out)"
	[ $rc -eq 0 ] && { touch $L/$tag.done; allin $tag $arm & }
done
wait
rm -f $LOCK
log "Q98 DONE queue [$QUEUE]"
