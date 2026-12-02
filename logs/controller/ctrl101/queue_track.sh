#!/bin/bash
# CTRL-101 (prereg docs/ctrl101_trajectory_tracking_prereg.md): figure-8 TRAJECTORY TRACKING arms on the l2bnmp_mocap
# base, controller ABI 78. Derived from ctrl102/queue_horizon.sh.
#   TR   = the FLOWN a75 l2bnmp_mocap_full_sN argv (deduped; h2 = the 2 s training horizon, CTRL-102 closed) + the
#          tracking training mix (D3) + ev rows (v_ref - v) + ar rows (a_ref(t+0.15), Amendment 1) -> tag ..._tr_full_sN
#   TR-a = TR without --obs-acc-ref-xy (the observability ablation: does the feed-forward input carry the gain)
#          -> tag ..._trna_full_sN
#   T0   = the hold-trained base l2bnmp_mocap sN itself (NOT re-flown), re-scored on the figure with the Amendment-2
#          test-time clamp override --track-tilt-clamp-deg 40.
# sN argv = flown argv with the two save paths renamed (2 tokens moved) + the arm's tracking flags appended; the
# resolved config must equal the flown one's apart from the tracking keys + save paths (resolver hash), the mocap
# sensor must equal pos_sensor_config.PRESETS["mocap"].
# Order: SEED-MAJOR (TR s1, TR-a s1, TR s2, ...), one run at a time, nice 5, idle-gated.
# Stop before the next run: touch logs/controller/ctrl101/stop. Stop once seed N is done (both arms): touch
# logs/controller/ctrl101/stop_after_s<N>. Drop an arm: touch logs/controller/ctrl101/skip_<tr|trna>.
# 'C101Q' lines in ctrl48/runs.log; ends 'C101Q DONE'; abort 'C101Q ABORT: why'.
# Scoring (background, nice 15, serialized by /tmp/c101q_score.lock, ALLIN_POS_SENSOR=mocap for EVERY row):
#   at arm: T0 s1-s3 (clamp 40) + rivals mpcofB (rows A/B/B88 probe) / mpcofA / pid (derived-outer diagnostic) / lqi
#           on the tracking all-in + nominal, T in {15, 5.5, 3.5}  -> 'C101Q BASELINE' lines
#   after each END rc=0: the arm sN on the tracking all-in + nominal -> 'C101Q TRACK', then the 10 s HOLD all-in under
#           mocap (allin.py + allin_pos.py) -> 'C101Q ALLIN'.
# Dry run: C101Q_DRY=1 (validates every argv through phased_ga's parser + resolvers + refusals; trains nothing).
ROOT=/Users/lacg/wnn
cd $ROOT || exit 1
SAVE=logs/controller/ctrl48
L=$SAVE
RUNS=$L/runs.log
VENV=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv
ABI=78
QUEUE=${C101Q_QUEUE:-tr:1 trna:1 tr:2 trna:2 tr:3 trna:3}
DRY=${C101Q_DRY:-0}
CTL=$ROOT/logs/controller/ctrl101
D83=$ROOT/logs/controller/ctrl83
PREREG=docs/ctrl101_trajectory_tracking_prereg.md
UNITS="--test-seeds $(seq -f %.0f 99990101 99990135 | tr "\n" " ")"
# = pos_sensor_config.PRESETS["mocap"] (asserted in validate), carried over from the flown CTRL-100 argv
SENSOR="--pos-sensor-noise 0.001 0.01 --alt-sensor-noise 0.001 0.01 --pos-sensor-delay 10 --pos-sensor-rate 100 --alt-sensor-rate 100 --pos-sensor-drop 0.07"
SPEC=mocap
PFX=C-S2-d_wposx2
MID=rf_c200_dc_biasin_ms01_P_both_L1_yld
ARM=l2bnmp
ARM_FLAGS="--anchor-mass nominal --teacher-privileged --teacher-drop-infeasible"
BASE_STEPS=2000
# VAL (D6 as built): the 20 VAL units fly ONE fixed figure at the training horizon (2 s = 1 s ramp + 1 s of figure);
# a 10 s / three-T VAL is not built. Frozen value: T = 5.5 s (prereg §VAL).
VAL_T=5.5
# The tracking TRAIN mix (D3) + D5 clamp + D7 crash + Amendment-1 lead, every value explicit (= the CLI defaults).
TRACK_FLAGS="--track fig8 --track-T-range 3.5 20 --track-hold-frac 0.25 --track-ramp-frac 0.25 --track-ramp-s 1.0 --track-rotate --track-lead-s 0.15 --track-max-tilt-deg 40 --track-crash-m 1.0 --track-teacher ff --track-eval-T $VAL_T --track-test fig8:15,5.5,3.5 --track-laps 4 --obs-vel-err-xy"
arm_flags() { case "$1" in tr) echo "$TRACK_FLAGS --obs-acc-ref-xy";; trna) echo "$TRACK_FLAGS";; esac; }
arm_rows() { case "$1" in tr) echo "ev+ar";; trna) echo "ev";; esac; }
arm_what() { case "$1" in tr) echo "TR = tracking mix + ev + ar rows: does tracking training with velocity-error + feed-forward inputs track the figure better than the hold base, without a hold cost";; trna) echo "TR-a = TR without the ar rows: does the feed-forward input carry the tracking gain (observability ablation)";; esac; }
PERIODS=15,5.5,3.5
PP=$ROOT/src
log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
abort() { [ "$DRY" = 1 ] || log "C101Q ABORT: $1"; echo "C101Q ABORT: $1" >&2; exit 1; }
row()
{
	local g r
	g=$(grep -a 'stage-select\] HEADLINE stage' $1 | grep -oE 'genome=[^ ]+' | cut -d= -f2)
	r=$(grep -a "HEADLINE-$g MULTI-SEED" $1 | tail -1)
	[ -z "$r" ] && r=$(grep -aE "\[(test|report)-seeds\] ${g%%#*} MULTI-SEED" $1 | tail -1)
	echo "genome=$g $(echo "$r" | grep -oE 'stable=[^ ]+  err=[^ ]+  steady=[^ ]+|alt=[^ ]+|pos=[^ ]+|pos_hold=[^ ]+|dz_hold=[^ ]+|stable_fail=[^ ]+' | tr '\n' ' ')"
}
# NOTE: the in-run HEADLINE is the run's own TEST block at the TRAINING horizon (2 s) on the VAL figure (T = $VAL_T),
# not the read; the read is the 'C101Q TRACK' (tracking all-in) + 'C101Q ALLIN' (10 s hold all-in) lines.
rss_of() { grep -a 'maximum resident set size' $1 | awk '{printf "%.2fGB", $1/1e9}'; }
wall_of() { grep -a 'Total wall time' $1 | grep -oE '[0-9.]+ min' | tail -1; }
tag_of() { echo ${PFX}_a78_${MID}_gt_${ARM}_mocap_$1_full_s$2; }
flown_of() { echo ${PFX}_a75_${MID}_gt_${ARM}_mocap_full_s$1; }
cid_of() { echo ${ARM}_mocap_$1_s$2; }
t0_of() { echo ${ARM}_mocap_s$1; }
count() { echo "$1" | grep -o -- "$2" | wc -l | tr -d ' '; }
ctrl_busy() { pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" >/dev/null; }
abi_ok() { (cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "import ram_controller as c, wnn.control._accel as f; assert c.ABI_VERSION == $ABI and f.EXPECTED_ABI == $ABI"); }
avail_gb() { $VENV/bin/python -c "import psutil; print(int(psutil.virtual_memory().available / 1024 ** 3))"; }
NEED_GB=10      # base peak RSS 6.0-8.4 GB (CTRL-102); the tracking fold tables add ~5 MB per pool call at 2 s
HOURS=1.1       # base mean 55.9 min at 2 s + ~10-20 % (tracking rows, fold tables); prereg §Compute
# validate(argv) -> 'OK <seed> | steps <n> dt <dt> horizon <s> ar <ar> | anchor .. | priv .. | <folds> <units> <u0> <u1>
#   | val <n> <tail> | <resolver hash WITHOUT the tracking keys + save paths> | TRACK <provenance> | tilt <deg>
#   | HOLD-REF <zero|T> || SENSOR <token> MOCAP=<0|1>'
validate()
{
	(cd /tmp && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP:$D83 $VENV/bin/python -c "
import dataclasses as dc, hashlib, math, shlex, sys
from wnn.control import phased_ga as p
from wnn.control.pos_sensor_config import PRESETS
from wnn.control.evaluator import teacher_priv_token
import cells as C
a = p.build_arg_parser().parse_args(shlex.split(sys.argv[1]))
ec = p.episode_config_from_args(a); p._resolve_ctbr(a, ec); p.resolve_block10_args(a); c = a._ctbr
trk = ('track', 'track_T_range', 'track_hold_frac', 'track_ramp_frac', 'track_ramp_s', 'track_rotate', 'track_lead_s',
       'track_max_tilt_deg', 'track_crash_m', 'track_eval_T', 'track_teacher', 'track_test', 'track_laps',
       'obs_vel_err_xy', 'obs_acc_ref_xy')
skip = ('save_stage_checkpoints', 'save_winner') + trk
rest = repr(sorted((k, repr(v)) for k, v in c.items())) + repr(sorted((k, repr(v)) for k, v in vars(a).items() if not k.startswith('_') and k not in skip))
rest += repr([(f.name, repr(getattr(ec, f.name))) for f in dc.fields(ec) if f.name not in ('track', 'pos_max_tilt_rad')])
ps = ec.pos_sensor
assert ec.steps_per_episode == a.steps, (ec.steps_per_episode, a.steps)
hold = C.apply('all', ec)
href = 'n/a' if hold.track is None else ('zero' if hold.track.eval_period_s is None else '%g' % hold.track.eval_period_s)
print('OK', a.base_seed, '| steps', ec.steps_per_episode, 'dt', ec.dt, 'horizon %gs' % (ec.steps_per_episode * ec.dt), 'ar', a.action_repeat,
      '| anchor', a.anchor_mass, '| priv', teacher_priv_token(ec) or 'off', '|', a.num_eval_folds, len(a.test_seeds), a.test_seeds[0], a.test_seeds[-1],
      '| val', a.val_units, a.select_tail, '|', hashlib.sha256(rest.encode()).hexdigest()[:16],
      '| TRACK', p.track_token(a, ec) or 'off', '| tilt %.1f' % math.degrees(ec.pos_max_tilt_rad), '| HOLD-REF', href,
      '|| SENSOR', ps.token() if ps is not None else 'off', 'MOCAP=%d' % int(ps is not None and ps == PRESETS['mocap'] and ps.kwarg() == PRESETS['mocap'].kwarg()))" "$1" 2>&1 | tail -1)
}
# refused(argv) -> the SystemExit message of an argv the resolvers must REFUSE, or 'ACCEPTED' (a bug)
refused()
{
	(cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "
import shlex, sys
from wnn.control import phased_ga as p
a = p.build_arg_parser().parse_args(shlex.split(sys.argv[1]))
try:
	ec = p.episode_config_from_args(a); p._resolve_ctbr(a, ec); p.resolve_block10_args(a)
except SystemExit as e:
	print('REFUSED:', str(e)[:150]); sys.exit(0)
print('ACCEPTED')" "$1" 2>&1 | tail -1)
}
# build(arm, s) -> sets ARGV, VAL_RUN or aborts
build()
{
	local arm=$1 s=$2 f flown old new ndel nadd v vf flags nf
	f=$(flown_of $s)
	[ -f $L/$f.done ] || abort "$arm s$s: the flown 2 s base $f has not finished"
	flown=$($VENV/bin/python $L/rebuild_argv.py $L/$f.out argv 2>/dev/null) || abort "$arm s$s: flown argv dedupe failed"
	echo "$flown " | grep -q -- "$ARM_FLAGS " || abort "$arm s$s: the flown argv lacks the arm flags '$ARM_FLAGS'"
	echo "$flown" | grep -q -- "$SENSOR" || abort "$arm s$s: the flown argv lacks the mocap sensor flags"
	echo "$flown " | grep -qE -- "--track|--obs-vel-err-xy|--obs-acc-ref-xy" && abort "$arm s$s: the flown argv already carries tracking flags"
	[ "$(count "$flown " "--steps $BASE_STEPS ")" = 1 ] || abort "$arm s$s: '--steps $BASE_STEPS' not exactly once in the flown argv (h2 = CTRL-102 verdict)"
	[ "$(count "$flown " "--steps ")" = 1 ] || abort "$arm s$s: more than one --steps in the flown argv"
	[ "$(count "$flown " "--base-seed $((31337000 + s)) ")" = 1 ] || abort "$arm s$s: --base-seed $((31337000 + s)) not exactly once in the flown argv"
	old=_a75_${MID}_gt_${ARM}_mocap_full_s$s; new=_a78_${MID}_gt_${ARM}_mocap_${arm}_full_s$s
	[ "$(count "$flown" "$old")" = 2 ] || abort "$arm s$s: expected the flown tag in exactly 2 save paths, got $(count "$flown" "$old")"
	flags=$(arm_flags $arm); [ -n "$flags" ] || abort "bad arm $arm (tr | trna)"
	nf=$(echo $flags | wc -w | tr -d ' ')
	ARGV="${flown//$old/$new} $flags"
	ndel=$(diff <(echo "$flown" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep -c '^<')
	nadd=$(diff <(echo "$flown" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep -c '^>')
	[ "$ndel" = 2 ] && [ "$nadd" = $((2 + nf)) ] || abort "$arm s$s: expected -2 +$((2 + nf)) tokens (2 save paths + the $nf tracking tokens), got -$ndel +$nadd"
	echo "$ARGV" | grep -q -- "$UNITS" || abort "$arm s$s: the 35 TEST units changed"
	echo "$ARGV" | grep -qE -- "--obs-cascade-dhat|--yaw-trim-ff|--refine-fitness" && abort "$arm s$s: a model-free / refine rule is broken"
	echo "$ARGV" | grep -q -- "--output-mode ctbr " || abort "$arm s$s: not ctbr"
	echo "$ARGV" | grep -q -- "--action-repeat 10 " || abort "$arm s$s: action-repeat is not 10 (100 Hz outer loop)"
	echo "$ARGV" | grep -q -- "--val-units 20 " || abort "$arm s$s: --val-units 20 missing"
	echo "$ARGV" | grep -q -- "--select-tail p99" || abort "$arm s$s: rule P missing"
	echo "$ARGV" | grep -q -- "--num-eval-folds 5 " || abort "$arm s$s: folds must be 5"
	echo "$ARGV" | grep -q -- "--memory-mode BINARY " || abort "$arm s$s: the base's memory mode (BINARY E/I pairs) changed"
	v=$(validate "$ARGV"); vf=$(validate "$flown"); VAL_RUN=$v
	case "$v" in "OK $((31337000 + s)) | steps $BASE_STEPS dt 0.001 horizon 2s ar 10 | anchor nominal | priv "*"| 5 35 99990101 99990135 | val 20 p99 | "*"| TRACK track:fig8:T[3.5,20],hold=0.25,ramp=0.25/1s,rot,lead=0.15s,tilt=40,crash=1m,eval=$VAL_T+rows:$(arm_rows $arm) | tilt 40.0 | HOLD-REF zero || SENSOR pos_sensor:"*" MOCAP=1") ;; *) abort "$arm s$s: mis-resolved: $v";; esac
	case "$vf" in "OK $((31337000 + s)) | steps $BASE_STEPS dt 0.001 horizon 2s ar 10 | "*"| TRACK off | tilt 30.0 | HOLD-REF n/a || SENSOR pos_sensor:"*" MOCAP=1") ;; *) abort "$arm s$s: the flown argv mis-resolved: $vf";; esac
	[ "${v%% | TRACK *}" = "${vf%% | TRACK *}" ] || abort "$arm s$s: resolves differently from the flown $f beyond the tracking keys: '$v' vs '$vf'"
}
# score_track(cid, cell[, clamp]) -> one condensed line of the track.py read over the three TEST periods
score_track()
{
	local k=$1 cell=$2 cl=$3 out rc
	out=$(cd $CTL && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP RAYON_NUM_THREADS=2 nice -n 15 $VENV/bin/python track.py score $k --T $PERIODS --cell $cell ${cl:+--track-tilt-clamp-deg $cl} 2>&1); rc=$?
	echo "rc=$rc: $(echo "$out" | grep '^\[track\]' | sed -E 's/^\[track\] +//; s/ +/ /g' | tr '\n' ';' | cut -c1-900)$([ $rc -eq 0 ] || echo " $(echo "$out" | tail -3 | tr '\n' ' ' | cut -c1-500)")"
}
# the mocap HOLD all-in (10 s) of one controller id: score + pos over the non-failed episodes (= ctrl102's allin_mocap)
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
SLOCK=/tmp/c101q_score.lock
score_lock() { until mkdir $SLOCK 2>/dev/null; do sleep 30; done; }
score_unlock() { rmdir $SLOCK 2>/dev/null; }
baseline_scores()
{
	score_lock
	local s c k
	for c in all nom; do
		for s in 1 2 3; do log "C101Q BASELINE T0 $(t0_of $s) clamp40 track $c: $(score_track $(t0_of $s) $c 40)"; done
		for k in mpcofB mpcofA pid lqi; do log "C101Q BASELINE $k track $c: $(score_track $k $c)"; done
	done
	score_unlock
}
post_end_scores()
{
	local arm=$1 s=$2 k tag
	k=$(cid_of $arm $s); tag=$(tag_of $arm $s)
	score_lock
	log "C101Q TRACK $tag track all: $(score_track $k all)"
	log "C101Q TRACK $tag track nom: $(score_track $k nom)"
	log "C101Q ALLIN $tag (hold all-in 10 s + pos sensor $SPEC) $(allin_mocap $k 2)"
	score_unlock
}
# --- preflight --- (DRY: the git checks only warn, so the argv can be validated before the freeze commit)
gitchk() { [ "$DRY" = 1 ] && { echo "DRY WARN (would abort a live run): $1"; return 0; }; abort "$1"; }
git -C $ROOT ls-files --error-unmatch $PREREG >/dev/null 2>&1 || gitchk "prereg $PREREG is not committed"
git -C $ROOT diff --quiet HEAD -- $PREREG || gitchk "prereg has uncommitted edits"
grep -q '^\*\*Status: FROZEN' $PREREG || gitchk "prereg $PREREG is not FROZEN (Luiz's word; the status line must read '**Status: FROZEN')"
git -C $ROOT diff --quiet HEAD -- src/wnn/control logs/controller/ctrl101/track.py logs/controller/ctrl101/queue_track.sh logs/controller/ctrl83/cells.py logs/controller/ctrl83/allin.py logs/controller/ctrl83/allin_pos.py logs/controller/ctrl83/score_cell.py logs/controller/ctrl93 scripts/ctrl_indi_val_fixture.py \
	|| gitchk "src/wnn/control, the driver or the scorers have uncommitted edits"
abi_ok || abort "ram_controller / facade is not ABI $ABI"
(cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "
from wnn.control.pos_sensor_config import PRESETS
assert PRESETS['mocap'].kwarg() == [0.001, 0.01, 0.001, 0.01, 10.0, 100.0, 100.0, 0.0, 0.0, 0.0, 0.07], PRESETS['mocap'].kwarg()") || abort "PRESETS['mocap'] is not the CTRL-100 sensor"
PTAG=$(cd $D83 && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP $VENV/bin/python -c "import cells as C; print(C.pos_sensor_tag())" 2>/dev/null)
case "$PTAG" in "+pos-mocap-"????????) ;; *) abort "cells.pos_sensor_tag() for $SPEC is '$PTAG'";; esac
[ -f $D83/data/mpcofBt__all${PTAG}__10s.json ] || abort "the hold comparator (tuned MPCOF row B) has no all-in 10 s $SPEC cache"
for s in 1 2 3; do
	[ -f $D83/data/$(t0_of $s)__all${PTAG}__10s.json ] || abort "the paired base $(t0_of $s) has no hold all-in 10 s $SPEC cache"
	[ -f $L/$(flown_of $s)_winner.yaml.gz ] || abort "the T0 genome $(flown_of $s)_winner.yaml.gz is missing"
done
N=0; EST=0
for e in $QUEUE; do
	arm=${e%%:*}; s=${e##*:}
	case "$arm" in tr|trna) ;; *) abort "bad arm $arm (tr | trna)";; esac
	case "$s" in 1|2|3|4|5) ;; *) abort "bad seed $s (paired with l2bnmp_mocap s1-s5; s4/s5 only on Luiz's word)";; esac
	[ -f $D83/data/$(t0_of $s)__all${PTAG}__10s.json ] || abort "the paired base $(t0_of $s) has no hold all-in 10 s $SPEC cache"
	(cd $D83 && PYTHONPATH=$PP $VENV/bin/python -c "import cells as C; assert C.wnn_tag('$(cid_of $arm $s)') == '$(tag_of $arm $s)'") || abort "cells.py does not map $(cid_of $arm $s)"
	tag=$(tag_of $arm $s)
	[ -f $L/$tag.done ] && continue
	[ -e $L/$tag.out ] && [ "$DRY" != 1 ] && abort "$tag.out already exists"
	build $arm $s; N=$((N + 1)); EST=$(awk -v a=$EST -v b=$HOURS 'BEGIN{printf "%.1f", a + b}')
	[ "$DRY" = 1 ] && { echo "DRY $tag  ~$HOURS h"; echo "    $VAL_RUN"; }
done
if [ "$DRY" = 1 ]; then
	# Refusal probes (each must be REFUSED by phased_ga's resolvers): built on the s1 TR argv.
	build tr 1; TRV=$ARGV
	echo "DRY refusal probes (on the TR s1 argv):"
	echo "    tracking rows without --track (… --track off):           $(refused "$TRV --track off")"
	echo "    ar + tilt law without ev (TR minus --obs-vel-err-xy):     $(refused "${TRV/ --obs-vel-err-xy/}")"
	echo "    TT-1 teacher (--track-teacher preview, not built):        $(refused "$TRV --track-teacher preview")"
	echo "    tilt clamp out of range (--track-max-tilt-deg 95):        $(refused "$TRV --track-max-tilt-deg 95")"
	echo "    --track without the horizontal channel (--xy-offset 0):   $(refused "$TRV --xy-offset 0")"
	echo "DRY argv TR s1:"; echo "    $TRV"
	echo "DRY OK (C101Q): $N runs validated, ~$EST h of training (h2 base 55.9 min + 10-20 %); hold comparator + paired-base caches present (tag $PTAG); avail now $(avail_gb) GB"
	exit 0
fi
LOCK=/tmp/queue_track.pid
[ -f $LOCK ] && kill -0 "$(cat $LOCK)" 2>/dev/null && abort "another C101Q driver is running"
echo $$ > $LOCK
rmdir $SLOCK 2>/dev/null
log "C101Q armed (pid $$, ctrl101/queue_track.sh): CTRL-101 figure-8 tracking = $N runs ($ARM mocap + --track fig8, TR / TR-a, h2), queue [$QUEUE], ABI $ABI, prereg $PREREG, VAL figure T=$VAL_T, cache tag $PTAG, ~$EST h"
log "C101Q START queue [$QUEUE]"
baseline_scores &
for e in $QUEUE; do
	arm=${e%%:*}; s=${e##*:}
	tag=$(tag_of $arm $s)
	[ -f $L/$tag.done ] && continue
	[ -e $CTL/stop ] && { wait; rm -f $LOCK; log "C101Q STOPPED before $tag (stop file); queue [$QUEUE]"; exit 0; }
	for st in $CTL/stop_after_s*; do [ -e "$st" ] || continue; n=${st##*_s}; [ "$s" -gt "$n" ] && { wait; rm -f $LOCK; log "C101Q STOPPED after seed s$n (stop file); queue [$QUEUE]"; exit 0; }; done
	[ -f $CTL/skip_$arm ] && { log "C101Q SKIP $tag (skip_$arm)"; continue; }
	git diff --quiet HEAD -- src/wnn/control || abort "src/wnn/control changed under the queue (before $tag)"
	build $arm $s
	while ctrl_busy; do sleep 30; done
	warned=0
	while [ "$(avail_gb)" -lt "$NEED_GB" ]; do
		[ $warned = 1 ] || { log "C101Q WAIT-MEM $tag: available $(avail_gb) GB < $NEED_GB GB; the controller yields to the IDS worker"; warned=1; }
		sleep 300
	done
	abi_ok || abort "not ABI $ABI (before $tag)"
	log "START $tag [C101Q $(arm_what $arm)] (ABI $ABI, seed $((31337000 + s)), 35 units, VAL figure T=$VAL_T, ~$HOURS h, avail $(avail_gb) GB; recipe = flown $(flown_of $s) + $(arm_flags $arm | wc -w | tr -d ' ') tracking tokens)"
	eval "set -- $ARGV"
	PYTHONPATH=src/wnn nice -n 5 /usr/bin/time -l $VENV/bin/python -u -m wnn.control.phased_ga "$@" > $L/$tag.out 2>&1
	rc=$?
	log "END $tag rc=$rc maxrss=$(rss_of $L/$tag.out) wall=$(wall_of $L/$tag.out) [in-run TEST at 2 s on the VAL figure, NOT the read] $(row $L/$tag.out)"
	if [ $rc -eq 0 ]; then
		touch $L/$tag.done
		post_end_scores $arm $s &
	fi
done
wait
rm -f $LOCK
log "C101Q DONE queue [$QUEUE]"
