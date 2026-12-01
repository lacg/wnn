#!/bin/bash
# CTRL-100 (Luiz 30/11/2026 ~19:05 EST): the base candidates l2bnmp / l2bnmiz RETRAINED with the lab-mocap position sensor,
# seeds 1-5, seed-major, one at a time, controller ABI 75; the rivals (row B, est-fed, PID, LQI) re-scored under mocap
# first. Prereg docs/ctrl100_mocap_retrain_prereg.md. Derived from ctrl99/queue_n10.sh.
# sN argv = the FLOWN perfect-sensing <arm>_sN argv (a73, deduped) with ONLY the two save paths renamed to the
# _a75_..._<arm>_mocap_full_sN tag and the six mocap flags appended (16 tokens); the resolved config must equal the flown
# one's apart from the sensor, and the sensor must equal pos_sensor_config.PRESETS["mocap"].
# Stop after a seed: touch logs/controller/ctrl100/stop_after_sN. Drop an arm: touch logs/controller/ctrl100/skip_<arm>.
# 'C100Q' lines in runs.log; ends 'C100Q DONE'; abort 'C100Q ABORT: why'.
# After each END rc=0 (background, nice 15): all-in 10 s UNDER MOCAP (allin.py --pos-sensor mocap + allin_pos.py) ->
# 'C100Q ALLIN'. No latency curve (score97 has no pos-sensor support). Dry run: C100Q_DRY=1.
ROOT=/Users/lacg/wnn
cd $ROOT || exit 1
SAVE=logs/controller/ctrl48
L=$SAVE
RUNS=$L/runs.log
VENV=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv
ABI=75
QUEUE=${C100Q_QUEUE:-l2bnmp:1 l2bnmiz:1 l2bnmp:2 l2bnmiz:2 l2bnmp:3 l2bnmiz:3 l2bnmp:4 l2bnmiz:4 l2bnmp:5 l2bnmiz:5}
RIVALS=${C100Q_RIVALS:-mpcofB mpcofA pid lqi}
DRY=${C100Q_DRY:-0}
CTL=$ROOT/logs/controller/ctrl100
D83=$ROOT/logs/controller/ctrl83
PREREG=docs/ctrl100_mocap_retrain_prereg.md
UNITS="--test-seeds $(seq -f %.0f 99990101 99990135 | tr "\n" " ")"
DR_FLAGS="--train-motor-asym-range 0.64 1.00 --train-mass-jitter 0.38 --train-noise-scale 1.2 --train-motor-lag-range 0.16 0.24 --train-inertia-jitter 0.20 --train-latency-range 8 12"
# = pos_sensor_config.PRESETS["mocap"] (asserted in validate)
SENSOR="--pos-sensor-noise 0.001 0.01 --alt-sensor-noise 0.001 0.01 --pos-sensor-delay 10 --pos-sensor-rate 100 --alt-sensor-rate 100 --pos-sensor-drop 0.07"
SPEC=mocap
PFX=C-S2-d_wposx2
MID=rf_c200_dc_biasin_ms01_P_both_L1_yld
PP=$ROOT/src
log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
abort() { [ "$DRY" = 1 ] || log "C100Q ABORT: $1"; echo "C100Q ABORT: $1" >&2; exit 1; }
row()
{
	local g r
	g=$(grep -a 'stage-select\] HEADLINE stage' $1 | grep -oE 'genome=[^ ]+' | cut -d= -f2)
	r=$(grep -a "HEADLINE-$g MULTI-SEED" $1 | tail -1)
	[ -z "$r" ] && r=$(grep -aE "\[(test|report)-seeds\] ${g%%#*} MULTI-SEED" $1 | tail -1)
	echo "genome=$g $(echo "$r" | grep -oE 'stable=[^ ]+  err=[^ ]+  steady=[^ ]+|alt=[^ ]+|pos=[^ ]+|pos_hold=[^ ]+|dz_hold=[^ ]+|stable_fail=[^ ]+' | tr '\n' ' ')"
}
# the arm's identity flags, as they appear in the flown argv
flags_of()
{
	case "$1" in
		l2bnmp) echo "--anchor-mass nominal --teacher-privileged --teacher-drop-infeasible";;
		l2bnmiz) echo "--anchor-mass nominal --integral-leak 0.9995 $DR_FLAGS";;
		*) echo "";;
	esac
}
what_of()
{
	case "$1" in
		l2bnmp) echo "l2bnmp (privileged allocation teacher) RETRAINED under lab-mocap position sensing: what does the best-attitude candidate lose with realistic sensing";;
		l2bnmiz) echo "l2bnmiz (l2bnmi + domain randomisation) RETRAINED under lab-mocap position sensing: what does the zero-fail candidate lose with realistic sensing";;
	esac
}
tag_of() { echo ${PFX}_a75_${MID}_gt_$2_mocap_full_s$1; }
flown_of() { echo ${PFX}_a73_${MID}_gt_$2_full_s$1; }
count() { echo "$1" | grep -o -- "$2" | wc -l | tr -d ' '; }
ctrl_busy() { pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" >/dev/null; }
abi_ok() { (cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "import ram_controller as c, wnn.control._accel as f; assert c.ABI_VERSION == $ABI and f.EXPECTED_ABI == $ABI"); }
# validate(argv) -> 'OK <seed> | ... | <resolver hash without the sensor keys> || SENSOR <token|off> MOCAP=<0|1>'
validate()
{
	(cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "
import hashlib, shlex, sys
from wnn.control import phased_ga as p
from wnn.control.pos_sensor_config import PRESETS
from wnn.control.evaluator import train_asym_token, train_lag_token, train_plant_token, train_jitter_token, teacher_priv_token
a = p.build_arg_parser().parse_args(shlex.split(sys.argv[1]))
ec = p.episode_config_from_args(a); p._resolve_ctbr(a, ec); p.resolve_block10_args(a); c = a._ctbr
skip = ('save_stage_checkpoints', 'save_winner', 'pos_sensor_noise', 'alt_sensor_noise', 'pos_sensor_delay', 'pos_sensor_rate',
        'alt_sensor_rate', 'pos_sensor_mode', 'pos_sensor_vel_scale', 'alt_sensor_offset', 'pos_sensor_drop')
rest = repr(sorted((k, repr(v)) for k, v in c.items())) + repr(sorted((k, repr(v)) for k, v in vars(a).items() if not k.startswith('_') and k not in skip))
ps = ec.pos_sensor
print('OK', a.base_seed, '| anchor', a.anchor_mass, '| train', train_asym_token(ec), train_lag_token(ec) or 'fixed', train_plant_token(ec) or '-', train_jitter_token(ec) or '-', '| ileak', a.integral_leak, a.yaw_integral_leak, '| priv', teacher_priv_token(ec) or 'off', '|', p.calibration_from_args(a).token(), '|', a.num_eval_folds, len(a.test_seeds), a.test_seeds[0], a.test_seeds[-1], '|', hashlib.sha256(rest.encode()).hexdigest()[:16], '|| SENSOR', ps.token() if ps is not None else 'off', 'MOCAP=%d' % int(ps is not None and ps == PRESETS['mocap'] and ps.kwarg() == PRESETS['mocap'].kwarg()))" "$1" 2>&1 | tail -1)
}
# build(s, arm) -> sets ARGV, VAL_ARM or aborts
build()
{
	local s=$1 arm=$2 flags f flown old new ndel nadd v vf
	flags=$(flags_of $arm); [ -n "$flags" ] || abort "$arm: unknown arm"
	f=$(flown_of $s $arm)
	[ -f $L/$f.done ] || abort "$arm s$s: the flown perfect-sensing run $f has not finished"
	flown=$($VENV/bin/python $L/rebuild_argv.py $L/$f.out argv 2>/dev/null) || abort "$arm s$s: flown argv dedupe failed"
	echo "$flown " | grep -q -- "$flags " || abort "$arm s$s: the flown argv lacks the arm flags '$flags'"
	echo "$flown" | grep -qE -- "--(pos|alt)-sensor-" && abort "$arm s$s: the flown argv already carries a position sensor"
	[ "$(count "$flown " "--base-seed $((31337000 + s)) ")" = 1 ] || abort "$arm s$s: --base-seed $((31337000 + s)) not exactly once in the flown argv"
	old=_a73_${MID}_gt_${arm}_full_s$s; new=_a75_${MID}_gt_${arm}_mocap_full_s$s
	[ "$(count "$flown" "$old")" = 2 ] || abort "$arm s$s: expected the flown tag in exactly 2 save paths, got $(count "$flown" "$old")"
	ARGV="${flown//$old/$new} $SENSOR"
	ndel=$(diff <(echo "$flown" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep -c '^<')
	nadd=$(diff <(echo "$flown" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep -c '^>')
	[ "$ndel" = 2 ] && [ "$nadd" = 16 ] || abort "$arm s$s: expected exactly 16 moved tokens (2 save paths + 14 sensor), got -$ndel +$nadd"
	[ "${ARGV% $SENSOR}" = "${flown//$old/$new}" ] || abort "$arm s$s: the sensor flags are not a pure suffix"
	echo "$ARGV" | grep -q -- "$UNITS" || abort "$arm s$s: the 35 TEST units changed"
	echo "$ARGV" | grep -qE -- "--obs-cascade-dhat|--yaw-trim-ff|--refine-fitness" && abort "$arm s$s: a model-free / refine rule is broken"
	echo "$ARGV" | grep -q -- "--output-mode ctbr " || abort "$arm s$s: not ctbr"
	echo "$ARGV" | grep -q -- "--select-tail p99" || abort "$arm s$s: rule P missing"
	echo "$ARGV" | grep -q -- "--num-eval-folds 5 " || abort "$arm s$s: folds must be 5"
	v=$(validate "$ARGV"); vf=$(validate "$flown"); VAL_ARM=$v
	case "$v" in "OK $((31337000 + s)) | anchor nominal | "*"|| SENSOR pos_sensor:"*" MOCAP=1") ;; *) abort "$arm s$s: mis-resolved: $v";; esac
	case "$vf" in *"|| SENSOR off MOCAP=0") ;; *) abort "$arm s$s: the flown argv mis-resolved: $vf";; esac
	[ "${v%% || SENSOR*}" = "${vf%% || SENSOR*}" ] || abort "$arm s$s: resolves differently from the flown $f beyond the sensor: '$v' vs '$vf'"
}
# the mocap all-in (10 s) of one controller id: score + pos over the non-failed episodes; prints one summary line
allin_mocap()
{
	local k=$1 thr=$2 out rc p
	out=$(cd $D83 && RAYON_NUM_THREADS=$thr nice -n 15 $VENV/bin/python allin.py score $k --horizon 10 --pos-sensor $SPEC 2>&1); rc=$?
	p=""
	if [ $rc -eq 0 ]; then
		p=$(cd $D83 && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP RAYON_NUM_THREADS=$thr nice -n 15 $VENV/bin/python allin_pos.py $k --horizon 10 2>&1 | grep -E '^\[allin-pos\] .*pos\(non-failed\)|Error|allin_pos:' | tail -1 | cut -c1-300)
	fi
	echo "rc=$rc: $(echo "$out" | grep '^\[allin\]' | tail -1 | tr -s ' ')${p:+ | $p}$([ $rc -eq 0 ] || echo " $(echo "$out" | tail -3 | tr '\n' ' ' | cut -c1-500)")"
}
# --- preflight ---
git -C $ROOT ls-files --error-unmatch $PREREG >/dev/null 2>&1 || abort "prereg $PREREG is not committed"
git -C $ROOT diff --quiet HEAD -- $PREREG || abort "prereg has uncommitted edits"
git -C $ROOT diff --quiet HEAD -- src/wnn/control logs/controller/ctrl83/cells.py logs/controller/ctrl83/allin.py logs/controller/ctrl83/allin_pos.py logs/controller/ctrl93 || abort "src/wnn/control or the all-in scorers have uncommitted edits"
abi_ok || abort "ram_controller / facade is not ABI $ABI"
(cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "
from wnn.control.pos_sensor_config import PRESETS
assert PRESETS['mocap'].kwarg() == [0.001, 0.01, 0.001, 0.01, 10.0, 100.0, 100.0, 0.0, 0.0, 0.0, 0.07], PRESETS['mocap'].kwarg()") || abort "PRESETS['mocap'] is not the prereg sensor"
PTAG=$(cd $D83 && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP $VENV/bin/python -c "import cells as C; print(C.pos_sensor_tag())" 2>/dev/null)
case "$PTAG" in "+pos-mocap-"????????) ;; *) abort "cells.pos_sensor_tag() for $SPEC is '$PTAG'";; esac
grep -q -- '"--pos-sensor"' $D83/allin.py || abort "allin.py has no --pos-sensor"
N=0
for e in $QUEUE; do
	arm=${e%%:*}; s=${e##*:}
	case "$s" in 1|2|3|4|5) ;; *) abort "bad seed $s (CTRL-100 flies s1-s5)";; esac
	(cd $D83 && PYTHONPATH=$PP $VENV/bin/python -c "import cells as C; assert C.wnn_tag('${arm}_mocap_s$s') == '$(tag_of $s $arm)'") || abort "cells.py does not map ${arm}_mocap_s$s"
	tag=$(tag_of $s $arm)
	[ -f $L/$tag.done ] && continue
	[ -e $L/$tag.out ] && [ "$DRY" != 1 ] && abort "$tag.out already exists"
	build $s $arm; N=$((N + 1))
	[ "$DRY" = 1 ] && echo "DRY $tag  $VAL_ARM"
done
[ "$DRY" = 1 ] && { echo "DRY OK (C100Q): $N runs validated; rivals [$RIVALS] cache tag $PTAG"; exit 0; }
LOCK=/tmp/queue_mocap.pid
[ -f $LOCK ] && kill -0 "$(cat $LOCK)" 2>/dev/null && abort "another C100Q driver is running"
echo $$ > $LOCK
log "C100Q armed (pid $$, ctrl100/queue_mocap.sh): CTRL-100 mocap block = rivals [$RIVALS] re-scored under mocap, then $N retrains (l2bnmp / l2bnmiz s1-s5, --pos-sensor mocap flags), ABI $ABI, prereg $PREREG, cache tag $PTAG"
while ctrl_busy; do sleep 30; done
# --- rivals: all-in 10 s under mocap, before any WNN run (nice 15) ---
for k in $RIVALS; do
	if [ -f $D83/data/${k}__all${PTAG}__10s.json ] && grep -q '"pos_ok"' $D83/data/${k}__all${PTAG}__10s.json; then
		log "C100Q RIVAL $k cached (all-in 10 s + pos sensor $SPEC)"; continue
	fi
	log "C100Q RIVAL $k (all-in 10 s + pos sensor $SPEC) $(allin_mocap $k 3)"
done
log "C100Q START queue [$QUEUE]"
for e in $QUEUE; do
	arm=${e%%:*}; s=${e##*:}
	tag=$(tag_of $s $arm)
	[ -f $L/$tag.done ] && continue
	for st in $CTL/stop_after_s*; do [ -e "$st" ] || continue; n=${st##*_s}; [ "$s" -gt "$n" ] && { wait; rm -f $LOCK; log "C100Q STOPPED after s$n (stop file); queue [$QUEUE]"; exit 0; }; done
	[ -f $CTL/skip_$arm ] && { log "C100Q SKIP $tag (skip_$arm)"; continue; }
	git diff --quiet HEAD -- src/wnn/control || abort "src/wnn/control changed under the queue (before $tag)"
	build $s $arm
	while ctrl_busy; do sleep 30; done
	abi_ok || abort "not ABI $ABI (before $tag)"
	log "START $tag [C100Q $arm = $(what_of $arm)] (ABI $ABI, seed $((31337000 + s)), 35 units; recipe = flown $(flown_of $s $arm) + the mocap sensor flags)"
	eval "set -- $ARGV"
	PYTHONPATH=src/wnn nice -n 5 /usr/bin/time -l $VENV/bin/python -u -m wnn.control.phased_ga "$@" > $L/$tag.out 2>&1
	rc=$?
	log "END $tag rc=$rc $(row $L/$tag.out)"
	if [ $rc -eq 0 ]; then
		touch $L/$tag.done
		{ log "C100Q ALLIN $tag (all-in 10 s + pos sensor $SPEC) $(allin_mocap ${arm}_mocap_s$s 1)"; } &
	fi
done
wait
rm -f $LOCK
log "C100Q DONE queue [$QUEUE] (latency curve not run: score97 has no pos-sensor support)"
