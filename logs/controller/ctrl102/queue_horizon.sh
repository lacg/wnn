#!/bin/bash
# CTRL-102 (Luiz 01/12/2026): the TRAINING-HORIZON ladder. l2bnmp_mocap (the flown a75 CTRL-100 base, trained on
# --steps 2000 = 2 s episodes at the hard-wired dt 1 ms) re-flown with --steps H*1000 (H = 10 / 30 / 60 s; 120 s only
# with C102Q_ALLOW_120=1), seeds s1-s3, rung-major, one at a time, controller ABI 76. Prereg
# docs/ctrl102_training_horizon_ladder_prereg.md. Derived from ctrl100/queue_mocap.sh.
# sN argv = the FLOWN a75 l2bnmp_mocap_full_sN argv (deduped) with ONLY '--steps 2000' -> '--steps H000' and the two
# save paths renamed to the _a76_..._l2bnmp_mocap_h<H>_full_sN tag (3 tokens moved); the resolved config must equal the
# flown one's apart from steps + save paths, and the mocap sensor must still equal pos_sensor_config.PRESETS["mocap"].
# Stop before the next run: touch logs/controller/ctrl102/stop. Stop once rung H is done (before any run of a later
# rung): touch logs/controller/ctrl102/stop_after_h<H>. Drop a rung: touch logs/controller/ctrl102/skip_h<H>.
# 'C102Q' lines in ctrl48/runs.log; ends 'C102Q DONE'; abort 'C102Q ABORT: why'.
# After each END rc=0 (background, nice 15): all-in 10 s UNDER MOCAP (allin.py --pos-sensor mocap + allin_pos.py) ->
# 'C102Q ALLIN'. The END line carries the run's max RSS (/usr/bin/time -l) = the memory slope for the next rung.
# Dry run: C102Q_DRY=1.
ROOT=/Users/lacg/wnn
cd $ROOT || exit 1
SAVE=logs/controller/ctrl48
L=$SAVE
RUNS=$L/runs.log
VENV=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv
ABI=76
QUEUE=${C102Q_QUEUE:-10:1 10:2 10:3 30:1 30:2 30:3 60:1 60:2 60:3}
ALLOW_120=${C102Q_ALLOW_120:-0}
DRY=${C102Q_DRY:-0}
CTL=$ROOT/logs/controller/ctrl102
D83=$ROOT/logs/controller/ctrl83
PREREG=docs/ctrl102_training_horizon_ladder_prereg.md
UNITS="--test-seeds $(seq -f %.0f 99990101 99990135 | tr "\n" " ")"
# = pos_sensor_config.PRESETS["mocap"] (asserted in validate), carried over from the flown CTRL-100 argv
SENSOR="--pos-sensor-noise 0.001 0.01 --alt-sensor-noise 0.001 0.01 --pos-sensor-delay 10 --pos-sensor-rate 100 --alt-sensor-rate 100 --pos-sensor-drop 0.07"
SPEC=mocap
PFX=C-S2-d_wposx2
MID=rf_c200_dc_biasin_ms01_P_both_L1_yld
ARM=l2bnmp
ARM_FLAGS="--anchor-mass nominal --teacher-privileged --teacher-drop-infeasible"
BASE_STEPS=2000
PP=$ROOT/src
log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
abort() { [ "$DRY" = 1 ] || log "C102Q ABORT: $1"; echo "C102Q ABORT: $1" >&2; exit 1; }
row()
{
	local g r
	g=$(grep -a 'stage-select\] HEADLINE stage' $1 | grep -oE 'genome=[^ ]+' | cut -d= -f2)
	r=$(grep -a "HEADLINE-$g MULTI-SEED" $1 | tail -1)
	[ -z "$r" ] && r=$(grep -aE "\[(test|report)-seeds\] ${g%%#*} MULTI-SEED" $1 | tail -1)
	echo "genome=$g $(echo "$r" | grep -oE 'stable=[^ ]+  err=[^ ]+  steady=[^ ]+|alt=[^ ]+|pos=[^ ]+|pos_hold=[^ ]+|dz_hold=[^ ]+|stable_fail=[^ ]+' | tr '\n' ' ')"
}
# NOTE: the in-run HEADLINE above is the run's own TEST block at the TRAINING horizon (H s), not the read; the read is
# the 'C102Q ALLIN' line (all-in 10 s under mocap).
rss_of() { grep -a 'maximum resident set size' $1 | awk '{printf "%.2fGB", $1/1e9}'; }
wall_of() { grep -a 'Total wall time' $1 | grep -oE '[0-9.]+ min' | tail -1; }
tag_of() { echo ${PFX}_a76_${MID}_gt_${ARM}_mocap_h$1_full_s$2; }
flown_of() { echo ${PFX}_a75_${MID}_gt_${ARM}_mocap_full_s$1; }
cid_of() { echo ${ARM}_mocap_h$1_s$2; }
count() { echo "$1" | grep -o -- "$2" | wc -l | tr -d ' '; }
ctrl_busy() { pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" >/dev/null; }
abi_ok() { (cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "import ram_controller as c, wnn.control._accel as f; assert c.ABI_VERSION == $ABI and f.EXPECTED_ABI == $ABI"); }
avail_gb() { $VENV/bin/python -c "import psutil; print(int(psutil.virtual_memory().available / 1024 ** 3))"; }
# minimum available memory (GB) at START per rung: estimate of the run's peak (prereg 'Memory'); h10/h30 = no gate
need_gb() { case "$1" in 60) echo 24;; 120) echo 36;; *) echo 0;; esac; }
hours_of() { awk -v h=$1 'BEGIN{printf "%.1f", 55.9 * h / 2 / 60}'; }   # base mean 55.9 min at 2 s, linear in --steps
# validate(argv) -> 'OK <seed> | steps <n> dt <dt> horizon <s> | ... | <resolver hash without steps + save paths> || SENSOR <token> MOCAP=<0|1>'
validate()
{
	(cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "
import hashlib, shlex, sys
from wnn.control import phased_ga as p
from wnn.control.pos_sensor_config import PRESETS
from wnn.control.evaluator import train_asym_token, teacher_priv_token
a = p.build_arg_parser().parse_args(shlex.split(sys.argv[1]))
ec = p.episode_config_from_args(a); p._resolve_ctbr(a, ec); p.resolve_block10_args(a); c = a._ctbr
skip = ('save_stage_checkpoints', 'save_winner', 'steps')
rest = repr(sorted((k, repr(v)) for k, v in c.items())) + repr(sorted((k, repr(v)) for k, v in vars(a).items() if not k.startswith('_') and k not in skip))
ps = ec.pos_sensor
assert ec.steps_per_episode == a.steps, (ec.steps_per_episode, a.steps)
print('OK', a.base_seed, '| steps', ec.steps_per_episode, 'dt', ec.dt, 'horizon %gs' % (ec.steps_per_episode * ec.dt), 'ar', a.action_repeat, '| anchor', a.anchor_mass, '| priv', teacher_priv_token(ec) or 'off', '|', a.num_eval_folds, len(a.test_seeds), a.test_seeds[0], a.test_seeds[-1], '|', hashlib.sha256(rest.encode()).hexdigest()[:16], '|| SENSOR', ps.token() if ps is not None else 'off', 'MOCAP=%d' % int(ps is not None and ps == PRESETS['mocap'] and ps.kwarg() == PRESETS['mocap'].kwarg()))" "$1" 2>&1 | tail -1)
}
# build(h, s) -> sets ARGV, VAL_RUN or aborts
build()
{
	local h=$1 s=$2 f flown old new ndel nadd v vf hs
	f=$(flown_of $s)
	[ -f $L/$f.done ] || abort "h$h s$s: the flown 2 s base $f has not finished"
	flown=$($VENV/bin/python $L/rebuild_argv.py $L/$f.out argv 2>/dev/null) || abort "h$h s$s: flown argv dedupe failed"
	echo "$flown " | grep -q -- "$ARM_FLAGS " || abort "h$h s$s: the flown argv lacks the arm flags '$ARM_FLAGS'"
	echo "$flown" | grep -q -- "$SENSOR" || abort "h$h s$s: the flown argv lacks the mocap sensor flags"
	[ "$(count "$flown " "--steps $BASE_STEPS ")" = 1 ] || abort "h$h s$s: '--steps $BASE_STEPS' not exactly once in the flown argv"
	[ "$(count "$flown " "--steps ")" = 1 ] || abort "h$h s$s: more than one --steps in the flown argv"
	[ "$(count "$flown " "--base-seed $((31337000 + s)) ")" = 1 ] || abort "h$h s$s: --base-seed $((31337000 + s)) not exactly once in the flown argv"
	old=_a75_${MID}_gt_${ARM}_mocap_full_s$s; new=_a76_${MID}_gt_${ARM}_mocap_h${h}_full_s$s
	[ "$(count "$flown" "$old")" = 2 ] || abort "h$h s$s: expected the flown tag in exactly 2 save paths, got $(count "$flown" "$old")"
	ARGV="${flown//$old/$new} "; ARGV="${ARGV/--steps $BASE_STEPS /--steps $((h * 1000)) }"; ARGV="${ARGV% }"
	ndel=$(diff <(echo "$flown" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep -c '^<')
	nadd=$(diff <(echo "$flown" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep -c '^>')
	want=3; [ "$h" = 2 ] && want=2   # h2 = the ABI-76 CONTROL re-fly of the 2 s base (Luiz 01/12): only the 2 save paths move
	[ "$ndel" = $want ] && [ "$nadd" = $want ] || abort "h$h s$s: expected exactly $want moved tokens (2 save paths [+ --steps value]), got -$ndel +$nadd"
	echo "$ARGV" | grep -q -- "$UNITS" || abort "h$h s$s: the 35 TEST units changed"
	echo "$ARGV" | grep -qE -- "--obs-cascade-dhat|--yaw-trim-ff|--refine-fitness" && abort "h$h s$s: a model-free / refine rule is broken"
	echo "$ARGV" | grep -q -- "--output-mode ctbr " || abort "h$h s$s: not ctbr"
	echo "$ARGV" | grep -q -- "--action-repeat 10 " || abort "h$h s$s: action-repeat is not 10 (100 Hz outer loop)"
	echo "$ARGV" | grep -q -- "--select-tail p99" || abort "h$h s$s: rule P missing"
	echo "$ARGV" | grep -q -- "--num-eval-folds 5 " || abort "h$h s$s: folds must be 5"
	v=$(validate "$ARGV"); vf=$(validate "$flown"); VAL_RUN=$v
	hs=$(awk -v h=$h 'BEGIN{printf "%g", h}')
	case "$v" in "OK $((31337000 + s)) | steps $((h * 1000)) dt 0.001 horizon ${hs}s ar 10 | anchor nominal | priv "*"|| SENSOR pos_sensor:"*" MOCAP=1") ;; *) abort "h$h s$s: mis-resolved: $v";; esac
	case "$vf" in "OK $((31337000 + s)) | steps $BASE_STEPS dt 0.001 horizon 2s ar 10 | "*"|| SENSOR pos_sensor:"*" MOCAP=1") ;; *) abort "h$h s$s: the flown argv mis-resolved: $vf";; esac
	[ "${v#*horizon ${hs}s }" = "${vf#*horizon 2s }" ] || abort "h$h s$s: resolves differently from the flown $f beyond steps: '$v' vs '$vf'"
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
assert PRESETS['mocap'].kwarg() == [0.001, 0.01, 0.001, 0.01, 10.0, 100.0, 100.0, 0.0, 0.0, 0.0, 0.07], PRESETS['mocap'].kwarg()") || abort "PRESETS['mocap'] is not the CTRL-100 sensor"
PTAG=$(cd $D83 && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP $VENV/bin/python -c "import cells as C; print(C.pos_sensor_tag())" 2>/dev/null)
case "$PTAG" in "+pos-mocap-"????????) ;; *) abort "cells.pos_sensor_tag() for $SPEC is '$PTAG'";; esac
[ -f $D83/data/mpcofBt__all${PTAG}__10s.json ] || abort "the comparator (tuned MPCOF row B) has no all-in 10 s $SPEC cache"
N=0; EST=0
for e in $QUEUE; do
	h=${e%%:*}; s=${e##*:}
	case "$h" in 2|10|30|60) ;; 120) [ "$ALLOW_120" = 1 ] || abort "h120 is conditional (prereg): set C102Q_ALLOW_120=1 on Luiz's word";; *) abort "bad rung $h (10/30/60, 120 conditional)";; esac
	case "$s" in 1|2|3|4|5) ;; *) abort "bad seed $s (paired with l2bnmp_mocap s1-s5)";; esac
	[ -f $D83/data/${ARM}_mocap_s${s}__all${PTAG}__10s.json ] || abort "the paired base ${ARM}_mocap_s$s has no all-in 10 s $SPEC cache"
	(cd $D83 && PYTHONPATH=$PP $VENV/bin/python -c "import cells as C; assert C.wnn_tag('$(cid_of $h $s)') == '$(tag_of $h $s)'") || abort "cells.py does not map $(cid_of $h $s)"
	tag=$(tag_of $h $s)
	[ -f $L/$tag.done ] && continue
	[ -e $L/$tag.out ] && [ "$DRY" != 1 ] && abort "$tag.out already exists"
	build $h $s; N=$((N + 1)); EST=$(awk -v a=$EST -v b=$(hours_of $h) 'BEGIN{printf "%.1f", a + b}')
	[ "$DRY" = 1 ] && echo "DRY $tag  ~$(hours_of $h) h  $VAL_RUN"
done
[ "$DRY" = 1 ] && { echo "DRY OK (C102Q): $N runs validated, ~$EST h of training (linear-in-steps estimate); comparator + paired-base caches present (tag $PTAG); avail now $(avail_gb) GB"; exit 0; }
LOCK=/tmp/queue_horizon.pid
[ -f $LOCK ] && kill -0 "$(cat $LOCK)" 2>/dev/null && abort "another C102Q driver is running"
echo $$ > $LOCK
log "C102Q armed (pid $$, ctrl102/queue_horizon.sh): CTRL-102 training-horizon ladder = $N runs of $ARM mocap at --steps H*1000 (dt 1 ms; base = 2 s), queue [$QUEUE], ABI $ABI, prereg $PREREG, cache tag $PTAG, ~$EST h"
log "C102Q START queue [$QUEUE]"
for e in $QUEUE; do
	h=${e%%:*}; s=${e##*:}
	tag=$(tag_of $h $s)
	[ -f $L/$tag.done ] && continue
	[ -e $CTL/stop ] && { wait; rm -f $LOCK; log "C102Q STOPPED before $tag (stop file); queue [$QUEUE]"; exit 0; }
	for st in $CTL/stop_after_h*; do [ -e "$st" ] || continue; n=${st##*_h}; [ "$h" -gt "$n" ] && { wait; rm -f $LOCK; log "C102Q STOPPED after rung h$n (stop file); queue [$QUEUE]"; exit 0; }; done
	[ -f $CTL/skip_h$h ] && { log "C102Q SKIP $tag (skip_h$h)"; continue; }
	git diff --quiet HEAD -- src/wnn/control || abort "src/wnn/control changed under the queue (before $tag)"
	build $h $s
	while ctrl_busy; do sleep 30; done
	need=$(need_gb $h); warned=0
	while [ "$need" -gt 0 ] && [ "$(avail_gb)" -lt "$need" ]; do
		[ $warned = 1 ] || { log "C102Q WAIT-MEM $tag: available $(avail_gb) GB < $need GB (h$h estimate); the controller yields to the IDS worker"; warned=1; }
		sleep 300
	done
	abi_ok || abort "not ABI $ABI (before $tag)"
	log "START $tag [C102Q h$h = $ARM mocap trained on ${h} s episodes (--steps $((h * 1000)), base 2 s): does a training horizon >= the 10 s report horizon lower steady / pos on the all-in] (ABI $ABI, seed $((31337000 + s)), 35 units, ~$(hours_of $h) h, avail $(avail_gb) GB; recipe = flown $(flown_of $s) with --steps $((h * 1000)))"
	eval "set -- $ARGV"
	PYTHONPATH=src/wnn nice -n 5 /usr/bin/time -l $VENV/bin/python -u -m wnn.control.phased_ga "$@" > $L/$tag.out 2>&1
	rc=$?
	log "END $tag rc=$rc maxrss=$(rss_of $L/$tag.out) wall=$(wall_of $L/$tag.out) [in-run TEST at ${h} s, NOT the read] $(row $L/$tag.out)"
	if [ $rc -eq 0 ]; then
		touch $L/$tag.done
		{ log "C102Q ALLIN $tag (all-in 10 s + pos sensor $SPEC) $(allin_mocap $(cid_of $h $s) 1)"; } &
	fi
done
wait
rm -f $LOCK
log "C102Q DONE queue [$QUEUE]"
