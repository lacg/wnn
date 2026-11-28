#!/bin/bash
# CTRL-91 (Luiz 28/11/2026): two one-flag levers on the adopted base l2bnmw, prereg
# docs/ctrl91_integral_rateerr_prereg.md. Derived from ctrl90/ab_z90.sh + ctrl87/ab_nm87.sh (same checks).
#   l2bnmwi = l2bnmw + --integral-leak 0.9995   (roll_i / pitch_i: 0.99 -> 0.9995, ~2 s at 1 kHz, like yaw; the
#             yaw integral is pinned by l2bnmw's own --yaw-integral-leak 0.9995, so yaw does NOT move; tilt_i is
#             the only other reader of --integral-leak and l2bnmw does not carry --obs-tilt-i)
#   l2bnmwr = l2bnmw + --obs-rate-err           (ABI 62 measured rate-loop error e = rate_sp - gyro / bank range,
#             one-pole LPF tau 0.05 s default, all three axes default)
# Reference of every argv = the FLOWN l2bnmw sN run (..._a68_..._gt_l2bnmw_full_sN). Arm argv = that run's DEDUPED
# [argv] + ONLY the arm's flag(s) appended + the two save paths (tag ..._a70_..._gt_<arm>_full_sN).
# Fixed-text check: arm argv minus its flags, tag -> l2bnmw tag == the l2bnmw DEDUPED [argv] byte for byte.
# Resolver check (phased_ga's own parser + episode_config + _resolve_ctbr + resolve_block10_args + calibration
# token): l2bnmw resolves to ileak 0.99/0.9995, rate-err off; the arm moves ONLY its token; calibration token +
# digest of everything else equal.
# Pairing: <arm> sN vs l2bnmw sN, rule A-D (C proportional, +5 %) read on the golden cell `all` (prereg).
# Seed-major (s1: i, r; s2: i, r; s3: i, r), one run at a time. WAITS for the CTRL-90 block: 'Z90 DONE' in runs.log
# AND no controller running (L91_WAIT=0 skips the Z90 wait; the no-controller wait always holds).
# Wheel ram_controller + facade ABI $ABI (70) asserted before every flight; src/wnn/control must be clean; the prereg
# must be committed. A tag whose .out exists is never reused.
# START/END in runs.log; block lines 'L91 ...'; ends 'L91 DONE' (abort 'L91 ABORT: why').
# After each END (CPU, nice 15, report-only): ctrl83 cells nom + all on the new winner (nom = gate G4 vs the logged
# END). The l2bnmw sN `all` / `nom` rows already exist (ctrl83/data/l2bnmw_sN__{all,nom}.npz, ABI 70 grid).
# A readout failure is logged ('L91 STRESS FAIL') and does NOT stop the block.
# Dry run: L91_DRY=1 prints per run the token diff vs its l2bnmw argv + both resolver lines; flies nothing.
# L91_ROOT / L91_PP / L91_L (dry runs only) default to the live checkout.
ROOT=${L91_ROOT:-/Users/lacg/wnn}
cd $ROOT || exit 1
SAVE=logs/controller/ctrl48  # the save paths phased_ga writes (relative to ROOT, as every flown argv carries)
L=${L91_L:-$SAVE}
RUNS=$L/runs.log
VENV=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv
ABI=70
ALL_ARMS="l2bnmwi l2bnmwr"
SEEDS=${L91_SEEDS:-1 2 3}
ARMS=${L91_ARMS:-l2bnmwi l2bnmwr}
DRY=${L91_DRY:-0}
WAIT_Z90=${L91_WAIT:-1}
PREREG=docs/ctrl91_integral_rateerr_prereg.md
PREREG_HDR="^## Rule"
PINS="tests/controller_ctrl83_flag_off.py tests/controller_ctrl87_flag_off.py"
UNITS="--test-seeds $(seq -f %.0f 99990101 99990135 | tr "\n" " ")"
CALIB="eps:200,regime:flown,ladder:quantile,yaw:dense,tilt:dense,gyroz:dense,gyroxy:dense_hold"
# Resolved lever tokens: ileak <integral_leak> <yaw_integral_leak> | rerr <tau> <axes mask>
REF_TOK="ileak 0.99 0.9995 rerr None 7"
PRIMARY=nom,all
PFX=C-S2-d_wposx2
MID=rf_c200_dc_biasin_ms01_P_both_L1_yld
PP=${L91_PP:-$ROOT/src}
log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
abort() { [ "$DRY" = 1 ] || log "L91 ABORT: $1"; echo "L91 ABORT: $1" >&2; exit 1; }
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
	[ "$1" = l2bnmwi ] && { echo "--integral-leak 0.9995"; return; }
	[ "$1" = l2bnmwr ] && { echo "--obs-rate-err"; return; }
	echo ""
}
tok_of()
{
	[ "$1" = l2bnmwi ] && { echo "ileak 0.9995 0.9995 rerr None 7"; return; }
	[ "$1" = l2bnmwr ] && { echo "ileak 0.99 0.9995 rerr 0.05 7"; return; }
}
what_of()
{
	[ "$1" = l2bnmwi ] && echo "l2bnmw + roll/pitch integral leak 0.99 -> 0.9995 (~0.1 s -> ~2 s, like yaw): a TRUE integrator for the sustained wear torque on \`all\` vs l2bnmw (rule A-D, C +5 %)"
	[ "$1" = l2bnmwr ] && echo "l2bnmw + --obs-rate-err (measured rate-loop error, tau 0.05 s, roll/pitch/yaw): the lag-driven transient + yaw hold on \`all\` vs l2bnmw (rule A-D, C +5 %)"
}
tag_of() { echo ${PFX}_a70_${MID}_gt_$2_full_s$1; }
ref_of() { echo ${PFX}_a68_${MID}_gt_l2bnmw_full_s$1; }
count() { echo "$1" | grep -o -- "$2" | wc -l | tr -d ' '; }
ctrl_busy() { pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" >/dev/null; }
z90_done() { grep -aq "Z90 DONE" $RUNS; }
abi_ok()
{
	(cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "import ram_controller as c, wnn.control._accel as f; assert c.ABI_VERSION == $ABI and f.EXPECTED_ABI == $ABI")
}
validate()
{
	(cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "
import hashlib, shlex, sys
from wnn.control import phased_ga as p
from wnn.control.evaluator import train_asym_token, train_lag_token, train_plant_token, train_jitter_token
a = p.build_arg_parser().parse_args(shlex.split(sys.argv[1]))
ec = p.episode_config_from_args(a); p._resolve_ctbr(a, ec); p.resolve_block10_args(a); c = a._ctbr
skip = ('integral_leak', 'obs_rate_err', 'save_stage_checkpoints', 'save_winner')
cskip = ('obs_rate_err_tau', 'obs_rate_err_axes')
rest = repr(sorted((k, repr(v)) for k, v in c.items() if k not in cskip)) + repr(sorted((k, repr(v)) for k, v in vars(a).items() if not k.startswith('_') and k not in skip))
print('OK', a.base_seed, a.delta_max_yaw, a.delta_leak_yaw, a.gyro_xy_ladder, 'lag', ec.motor_lag_s, ec.model_motor_lag_s, 'test-wear', ec.disturbance.motor_asym_mag, '| anchor', a.anchor_mass, ec.anchor_mass, '| train', train_asym_token(ec), train_lag_token(ec) or 'fixed', train_plant_token(ec) or '-', train_jitter_token(ec) or '-', '|', 'ileak', a.integral_leak, a.yaw_integral_leak, 'rerr', c.get('obs_rate_err_tau'), c.get('obs_rate_err_axes', 7), '|', p.calibration_from_args(a).token(), '|', a.num_eval_folds, len(a.test_seeds), a.test_seeds[0], a.test_seeds[-1], '|', hashlib.sha256(rest.encode()).hexdigest()[:16])" "$1" 2>&1 | tail -1)
}
# build(s, arm) -> sets ARGV, CLINE, VAL_REF, VAL_ARM, or aborts
build()
{
	local s=$1 arm=$2 tag ref flags back v vr want
	tag=$(tag_of $s $arm); ref=$(ref_of $s); flags=$(flags_of $arm)
	[ -n "$flags" ] || abort "$arm: no flags (unknown arm)"
	[ -f $L/$ref.done ] || abort "s$s: the l2bnmw reference $ref has not finished"
	RAWLINE=$(grep -a '^\[argv\] ' $L/$ref.out | cut -c8-)
	[ "$(echo "$RAWLINE" | grep -c .)" = 1 ] || abort "$ref: expected exactly one [argv] line"
	CLINE=$($VENV/bin/python $L/rebuild_argv.py $L/$ref.out argv 2>/dev/null) || abort "$ref: argv dedupe failed"
	[ "$(validate "$RAWLINE")" = "$(validate "$CLINE")" ] || abort "$ref: the deduped l2bnmw argv does not resolve like the flown one"
	[ "$(count "$CLINE" "--base-seed $((31337000 + s)) ")" = 1 ] || abort "$ref: does not carry --base-seed $((31337000 + s)) once"
	[ "$(count "$CLINE" "--anchor-mass nominal ")" = 1 ] || abort "$ref: not the l2bnmw base (--anchor-mass nominal)"
	[ "$(count "$CLINE" "--yaw-integral-leak 0.9995 ")" = 1 ] || abort "$ref: l2bnmw must pin the yaw leak (--yaw-integral-leak 0.9995) so --integral-leak moves roll/pitch only"
	echo "$CLINE" | grep -qE -- "--integral-leak |--obs-rate-err|--obs-rate-i|--obs-tilt-i|--train-inertia-jitter|--train-latency-range|--obs-yaw-lead" && abort "$ref: the reference carries an arm / unexpected flag"
	ARGV=$($VENV/bin/python $L/rebuild_argv.py $L/$ref.out fly $SAVE/ckpt_$tag $SAVE/${tag}_winner.yaml.gz $flags 2>/dev/null) \
		|| abort "argv rebuild failed for $tag"
	[ "$(count "$ARGV " " $flags ")" = 1 ] || abort "$tag: the arm flags '$flags' not in the argv exactly once"
	back="$ARGV "; back=${back/ $flags / }; back=${back% }
	back=${back//$tag/$ref}
	[ "$back" = "$CLINE" ] || abort "$tag: argv minus flags+tag is not the l2bnmw s$s argv (diff: $(diff <(echo "$back" | tr ' ' '\n') <(echo "$CLINE" | tr ' ' '\n') | tr '\n' ' '))"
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
	case "$vr" in "OK $((31337000 + s)) "*" dense_hold lag 0.2 None test-wear 0.2 | anchor nominal nominal | train per_episode:0.3 uniform:0.15,0.3 - - | $REF_TOK | $CALIB | 5 35 99990101 99990135 | "*) ;;
		*) abort "$ref: l2bnmw s$s does not resolve to the l2bnmw base: $vr";; esac
	want=${vr/| $REF_TOK |/| $(tok_of $arm) |}
	[ "$want" != "$vr" ] || abort "$ref: the reference lever tokens are not '$REF_TOK'"
	[ "$v" = "$want" ] || abort "$tag: phased_ga refuses / mis-resolves the arm (want '$want'): $v"
}
stress()
{
	local tag=$1 k=$2 out
	out=$(cd /Users/lacg/wnn && PYTHONPATH=src/wnn nice -n 15 $VENV/bin/python logs/controller/ctrl83/run_grid.py \
		--controllers $k --cells $PRIMARY --no-row-b 2>&1)
	if [ $? -eq 0 ]; then
		log "L91 STRESS $tag ($k, cells $PRIMARY): $(echo "$out" | grep '^\[ctrl83\]' | grep -v pending | tr '\n' ' ' | cut -c1-1500)"
	else
		log "L91 STRESS FAIL $tag ($k, cells $PRIMARY): $(echo "$out" | tail -3 | tr '\n' ' ' | cut -c1-600)"
	fi
}
# --- preflight ---
for a in $ARMS; do case " $ALL_ARMS " in *" $a "*) ;; *) abort "unknown arm '$a' in L91_ARMS";; esac; done
git -C $ROOT ls-files --error-unmatch $PREREG >/dev/null 2>&1 || abort "prereg $PREREG is not committed"
git -C $ROOT diff --quiet HEAD -- $PREREG || abort "prereg $PREREG has uncommitted edits"
grep -q "$PREREG_HDR" $ROOT/$PREREG || abort "prereg rule section missing in $PREREG"
for p in $PINS; do git -C $ROOT ls-files --error-unmatch $p >/dev/null 2>&1 || abort "the flag-off pin $p is not committed"; done
git -C $ROOT diff --quiet HEAD -- src/wnn/control || abort "src/wnn/control has uncommitted edits"
abi_ok || abort "ram_controller / facade is not ABI $ABI"
for a in $ARMS; do (cd /Users/lacg/wnn && PYTHONPATH=src/wnn $VENV/bin/python -c "import sys; sys.path.insert(0, 'logs/controller/ctrl83'); import cells as C; assert C.is_wnn('${a}_s1') and C.wnn_tag('${a}_s1') == '$(tag_of 1 $a)'") \
	|| abort "ctrl83/cells.py EXTRA_WNN does not map $a to its tag (the stress readout would fail)"; done
N=0
for s in $SEEDS; do
	for arm in $ARMS; do
		tag=$(tag_of $s $arm)
		[ -f $L/$tag.done ] && continue
		[ -e $L/$tag.out ] && [ "$DRY" != 1 ] && abort "$tag.out already exists (never repeat a recipe on a seed / reuse a tag)"
		build $s $arm; N=$((N + 1))
		if [ "$DRY" = 1 ]; then
			echo "DRY $tag  (reference $(ref_of $s))"
			diff <(echo "$CLINE" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep '^[<>]' | grep -v -- "_full_s$s" | tr '\n' ' '; echo
			echo "  validate ref (l2bnmw): $VAL_REF"
			echo "  validate arm: $VAL_ARM"
		fi
	done
done
[ "$DRY" = 1 ] && { echo "DRY OK: $N runs validated (seeds: $SEEDS; arms: $ARMS)"; exit 0; }

LOCK=/tmp/ab_lev91.pid
[ -f $LOCK ] && kill -0 "$(cat $LOCK)" 2>/dev/null && abort "another L91 driver is already running (pid $(cat $LOCK))"
echo $$ > $LOCK
log "L91 armed (pid $$, ab_lev91.sh): CTRL-91 roll/pitch integral leak 0.9995 (l2bnmwi) + --obs-rate-err (l2bnmwr) on l2bnmw, seeds [$SEEDS] x arms [$ARMS] = $N runs, seed-major, ABI $ABI; every argv validated vs its flown l2bnmw sN (prereg $PREREG); waiting for 'Z90 DONE' + no controller running"
if [ "$WAIT_Z90" = 1 ]; then while ! z90_done; do sleep 60; done; fi
while ctrl_busy; do sleep 30; done
log "L91 START seeds [$SEEDS] arms [$ARMS]"
for s in $SEEDS; do
	for arm in $ARMS; do
		tag=$(tag_of $s $arm)
		[ -f $L/$tag.done ] && continue
		[ -e $L/$tag.out ] && abort "$tag.out exists without .done (void flight) — never reuse a tag"
		git diff --quiet HEAD -- src/wnn/control || abort "src/wnn/control changed under the block (before $tag)"
		git diff --quiet HEAD -- $PREREG || abort "prereg edited under the block (before $tag)"
		build $s $arm
		while ctrl_busy; do sleep 30; done
		abi_ok || abort "ram_controller / facade is not ABI $ABI (before $tag)"
		log "START $tag [L91 $arm = $(what_of $arm)] (ABI $ABI, seed $((31337000 + s)), 35 units; reference $(ref_of $s))"
		eval "set -- $ARGV"
		PYTHONPATH=src/wnn nice -n 5 /usr/bin/time -l $VENV/bin/python -u -m wnn.control.phased_ga "$@" > $L/$tag.out 2>&1
		rc=$?
		log "END $tag rc=$rc $(row $L/$tag.out)"
		[ $rc -eq 0 ] && { touch $L/$tag.done; stress $tag ${arm}_s$s; }
	done
done
rm -f $LOCK
log "L91 DONE seeds [$SEEDS] arms [$ARMS]"
