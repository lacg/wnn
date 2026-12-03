#!/bin/bash
# CTRL-103 (prereg docs/ctrl103_tr_alt_integral_prereg.md): TRI = TR + --alt-integral pole3 (Luiz 02/12 ~18:05 EST).
# Derived from ctrl101/queue_track.sh.
#   TRI = the FLOWN a78 l2bnmp_mocap_tr_full_sN argv (deduped by ctrl48/rebuild_argv.py) with the two save paths renamed
#         _a78_..._mocap_tr_full_sN -> _a80_..._mocap_tri_full_sN, + '--alt-integral pole3' (ONE new token pair).
#         Paired by seed with TR sN (the a78 runs; ABI 80 must be flag-off identical to 78/79 -> prereg §Lineage).
#   The resolved config must equal the flown TR sN's apart from alt_integral + the save paths (resolver hash), the
#   tracking provenance must be TR's (rows:ev+ar), the mocap sensor must equal pos_sensor_config.PRESETS["mocap"].
# BLOCKER (prereg §Prerequisite): ABI 75-79 REFUSE --alt-integral with the position sensor (Python
#   EpisodeConfig.pos_sensor_kwargs + Rust RewardGatedConfigPacked::validate_pos_sensor: one integrator cannot serve the
#   truth-fed teacher and the sensor-fed student). A live run needs controller ABI 80 (two integrators). DRY reports it.
# Order: s1, s2, s3 (one run at a time, nice 5, idle-gated, yields to the IDS worker: waits for >= NEED_GB available).
# Stop before the next run: touch logs/controller/ctrl103/stop. Stop once seed N is done: stop_after_s<N>.
# 'C103Q' lines in ctrl48/runs.log; ends 'C103Q DONE'; abort 'C103Q ABORT: why'.
# Scoring (background, nice 15, serialized by /tmp/c101q_score.lock = the CTRL-101 lock, ALLIN_POS_SENSOR=mocap):
#   at arm: the rival pole3 rows mpcofA / pid / lqi (+ mpcofB once the probe carries alt_integral) on the tracking
#           all-in + nominal, T in {15, 5.5, 3.5} -> 'C103Q BASELINE'; the TR sN fail-probe dumps (all, T 15 + 5.5).
#   after each END rc=0: TRI sN tracking all-in + nominal -> 'C103Q TRACK'; the 10 s HOLD all-in under mocap ->
#           'C103Q ALLIN'; the TRI sN fail-probe dumps + H1 reports vs TR sN -> 'C103Q PROBE'.
# Dry run: C103Q_DRY=1 (validates every argv through phased_ga's parser + resolvers; probes the blocker; trains nothing).
ROOT=/Users/lacg/wnn
cd $ROOT || exit 1
SAVE=logs/controller/ctrl48
L=$SAVE
RUNS=$L/runs.log
VENV=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv
ABI=80
QUEUE=${C103Q_QUEUE:-tri:1 tri:2 tri:3}
DRY=${C103Q_DRY:-0}
CTL=$ROOT/logs/controller/ctrl103
C101=$ROOT/logs/controller/ctrl101
D83=$ROOT/logs/controller/ctrl83
PREREG=docs/ctrl103_tr_alt_integral_prereg.md
UNITS="--test-seeds $(seq -f %.0f 99990101 99990135 | tr "\n" " ")"
SENSOR="--pos-sensor-noise 0.001 0.01 --alt-sensor-noise 0.001 0.01 --pos-sensor-delay 10 --pos-sensor-rate 100 --alt-sensor-rate 100 --pos-sensor-drop 0.07"
SPEC=mocap
PFX=C-S2-d_wposx2
MID=rf_c200_dc_biasin_ms01_P_both_L1_yld
ARM=l2bnmp
AI=pole3
NEW_FLAGS="--alt-integral $AI"
VAL_T=5.5
TRACK_TOKEN="track:fig8:T[3.5,20],hold=0.25,ramp=0.25/1s,rot,lead=0.15s,tilt=40,crash=1m,eval=$VAL_T+rows:ev+ar"
PERIODS=15,5.5,3.5
PROBE_T="15 5.5"
PP=$ROOT/src
log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
abort() { [ "$DRY" = 1 ] || log "C103Q ABORT: $1"; echo "C103Q ABORT: $1" >&2; exit 1; }
row()
{
	local g r
	g=$(grep -a 'stage-select\] HEADLINE stage' $1 | grep -oE 'genome=[^ ]+' | cut -d= -f2)
	r=$(grep -a "HEADLINE-$g MULTI-SEED" $1 | tail -1)
	[ -z "$r" ] && r=$(grep -aE "\[(test|report)-seeds\] ${g%%#*} MULTI-SEED" $1 | tail -1)
	echo "genome=$g $(echo "$r" | grep -oE 'stable=[^ ]+  err=[^ ]+  steady=[^ ]+|alt=[^ ]+|pos=[^ ]+|pos_hold=[^ ]+|dz_hold=[^ ]+|stable_fail=[^ ]+' | tr '\n' ' ')"
}
rss_of() { grep -a 'maximum resident set size' $1 | awk '{printf "%.2fGB", $1/1e9}'; }
wall_of() { grep -a 'Total wall time' $1 | grep -oE '[0-9.]+ min' | tail -1; }
tag_of() { echo ${PFX}_a80_${MID}_gt_${ARM}_mocap_tri_full_s$1; }
tr_of() { echo ${PFX}_a78_${MID}_gt_${ARM}_mocap_tr_full_s$1; }
cid_of() { echo ${ARM}_mocap_tri_s$1; }
trcid_of() { echo ${ARM}_mocap_tr_s$1; }
count() { echo "$1" | grep -o -- "$2" | wc -l | tr -d ' '; }
ctrl_busy() { pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" >/dev/null; }
abi_now() { (cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "import ram_controller as c, wnn.control._accel as f; print(c.ABI_VERSION, f.EXPECTED_ABI)" 2>/dev/null); }
abi_ok() { [ "$(abi_now)" = "$ABI $ABI" ]; }
avail_gb() { $VENV/bin/python -c "import psutil; print(int(psutil.virtual_memory().available / 1024 ** 3))"; }
NEED_GB=10      # TR peak RSS 6.75 / 8.17 / 7.23 GB (C101Q END lines)
HOURS=1.25      # TR walls 77.3 / 71.8 / 63.8 min (mean 71.0) + a margin for the integrator (prereg §Compute)
# validate(argv) -> 'OK <seed> | steps .. | anchor .. | priv .. | <folds> <units> <u0> <u1> | val <n> <tail>
#   | <resolver hash WITHOUT alt_integral + the save paths> | TRACK <token> | tilt <deg> | HOLD-REF <zero|T>
#   | ALT <off|pi|pole3> | PSK <ok|REFUSED: why> || SENSOR <token> MOCAP=<0|1>'
#   PSK = EpisodeConfig.pos_sensor_kwargs(), the call every Python host makes before a sensor-fed rollout: REFUSED on
#   ABI <= 79 with the integrator on (the blocker), ok on the flag-off argv.
validate()
{
	(cd /tmp && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP:$D83 $VENV/bin/python -c "
import dataclasses as dc, hashlib, math, shlex, sys
from wnn.control import phased_ga as p
from wnn.control.pos_sensor_config import PRESETS
from wnn.control.evaluator import teacher_priv_token
import cells as C
a = p.build_arg_parser().parse_args(shlex.split(sys.argv[1]))
try:
	ec = p.episode_config_from_args(a); psk = 'ok'
except SystemExit as e:
	# ABI <= 79: episode_config_from_args -> ec.pos_sensor_kwargs() refuses the integrator with the sensor. Resolve the
	# rest with the integrator off (alt_integral is outside the hash anyway) so every OTHER key is still checked.
	if 'refuses alt_integral' not in str(e):
		raise
	psk = 'REFUSED: ' + str(e)[:120]
	mode = a.alt_integral; a.alt_integral = 'off'; ec = p.episode_config_from_args(a); a.alt_integral = mode
p._resolve_ctbr(a, ec); p.resolve_block10_args(a); c = a._ctbr
skip = ('save_stage_checkpoints', 'save_winner', 'alt_integral')
rest = repr(sorted((k, repr(v)) for k, v in c.items())) + repr(sorted((k, repr(v)) for k, v in vars(a).items() if not k.startswith('_') and k not in skip))
rest += repr([(f.name, repr(getattr(ec, f.name))) for f in dc.fields(ec) if f.name != 'alt_integral'])
ps = ec.pos_sensor
assert ec.steps_per_episode == a.steps, (ec.steps_per_episode, a.steps)
hold = C.apply('all', ec)
href = 'n/a' if hold.track is None else ('zero' if hold.track.eval_period_s is None else '%g' % hold.track.eval_period_s)
print('OK', a.base_seed, '| steps', ec.steps_per_episode, 'dt', ec.dt, 'horizon %gs' % (ec.steps_per_episode * ec.dt), 'ar', a.action_repeat,
      '| anchor', a.anchor_mass, '| priv', teacher_priv_token(ec) or 'off', '|', a.num_eval_folds, len(a.test_seeds), a.test_seeds[0], a.test_seeds[-1],
      '| val', a.val_units, a.select_tail, '|', hashlib.sha256(rest.encode()).hexdigest()[:16],
      '| TRACK', p.track_token(a, ec) or 'off', '| tilt %.1f' % math.degrees(ec.pos_max_tilt_rad), '| HOLD-REF', href,
      '| ALT', a.alt_integral, '| PSK', psk,
      '|| SENSOR', ps.token() if ps is not None else 'off', 'MOCAP=%d' % int(ps is not None and ps == PRESETS['mocap'] and ps.kwarg() == PRESETS['mocap'].kwarg()))" "$1" 2>&1 | tail -1)
}
# build(s) -> sets ARGV, VAL_RUN, VAL_TR or aborts. BLOCKED=1 when the integrator is refused with the sensor (ABI <= 79).
BLOCKED=0
build()
{
	local s=$1 f flown old new ndel nadd v vf head_v head_f
	f=$(tr_of $s)
	[ -f $L/$f.done ] || abort "tri s$s: the flown TR $f has not finished"
	flown=$($VENV/bin/python $L/rebuild_argv.py $L/$f.out argv 2>/dev/null) || abort "tri s$s: flown TR argv dedupe failed"
	echo "$flown" | grep -q -- "$SENSOR" || abort "tri s$s: the flown TR argv lacks the mocap sensor flags"
	echo "$flown " | grep -q -- "--alt-integral" && abort "tri s$s: the flown TR argv already carries --alt-integral"
	echo "$flown " | grep -q -- "--obs-acc-ref-xy " || abort "tri s$s: the flown argv is not TR (no --obs-acc-ref-xy)"
	[ "$(count "$flown " "--base-seed $((31337000 + s)) ")" = 1 ] || abort "tri s$s: --base-seed $((31337000 + s)) not exactly once"
	[ "$(count "$flown " "--steps 2000 ")" = 1 ] || abort "tri s$s: '--steps 2000' not exactly once (h2)"
	old=_a78_${MID}_gt_${ARM}_mocap_tr_full_s$s; new=_a80_${MID}_gt_${ARM}_mocap_tri_full_s$s
	[ "$(count "$flown" "$old")" = 2 ] || abort "tri s$s: expected the flown TR tag in exactly 2 save paths, got $(count "$flown" "$old")"
	ARGV="${flown//$old/$new} $NEW_FLAGS"
	ndel=$(diff <(echo "$flown" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep -c '^<')
	nadd=$(diff <(echo "$flown" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep -c '^>')
	[ "$ndel" = 2 ] && [ "$nadd" = 4 ] || abort "tri s$s: expected -2 +4 tokens (2 save paths + '$NEW_FLAGS'), got -$ndel +$nadd"
	echo "$ARGV" | grep -q -- "$UNITS" || abort "tri s$s: the 35 TEST units changed"
	echo "$ARGV" | grep -qE -- "--obs-cascade-dhat|--yaw-trim-ff|--refine-fitness" && abort "tri s$s: a model-free / refine rule is broken"
	for t in "--output-mode ctbr " "--action-repeat 10 " "--val-units 20 " "--select-tail p99" "--num-eval-folds 5 " "--memory-mode BINARY " "--translation "; do
		echo "$ARGV " | grep -q -- "$t" || abort "tri s$s: '$t' missing"
	done
	v=$(validate "$ARGV"); vf=$(validate "$flown"); VAL_RUN=$v; VAL_TR=$vf
	case "$v" in "OK $((31337000 + s)) | steps 2000 dt 0.001 horizon 2s ar 10 | anchor nominal | priv "*"| 5 35 99990101 99990135 | val 20 p99 | "*"| TRACK $TRACK_TOKEN | tilt 40.0 | HOLD-REF zero | ALT $AI | PSK "*"|| SENSOR pos_sensor:"*" MOCAP=1") ;; *) abort "tri s$s: mis-resolved: $v";; esac
	case "$vf" in "OK $((31337000 + s)) | steps 2000 dt 0.001 horizon 2s ar 10 | "*"| TRACK $TRACK_TOKEN | tilt 40.0 | HOLD-REF zero | ALT off | PSK ok || SENSOR pos_sensor:"*" MOCAP=1") ;; *) abort "tri s$s: the flown TR argv mis-resolved: $vf";; esac
	head_v=${v%% | ALT *}; head_f=${vf%% | ALT *}
	[ "$head_v" = "$head_f" ] || abort "tri s$s: resolves differently from the flown TR $f beyond alt_integral: '$head_v' vs '$head_f'"
	[ "${v##*|| }" = "${vf##*|| }" ] || abort "tri s$s: the sensor resolves differently from the flown TR"
	case "$v" in *"| PSK ok |"*) ;; *) BLOCKED=1;; esac
}
score_track()
{
	local k=$1 cell=$2 ai=$3 out rc
	out=$(cd $C101 && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP RAYON_NUM_THREADS=2 nice -n 15 $VENV/bin/python track.py score $k --T $PERIODS --cell $cell ${ai:+--alt-integral $ai} 2>&1); rc=$?
	echo "rc=$rc: $(echo "$out" | grep '^\[track\]' | sed -E 's/^\[track\] +//; s/ +/ /g' | tr '\n' ';' | cut -c1-900)$([ $rc -eq 0 ] || echo " $(echo "$out" | tail -3 | tr '\n' ' ' | cut -c1-500)")"
}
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
# probe(k, T) -> the fail-probe dump (all cell, cached) + its report line set (H1 z split), one condensed line
probe()
{
	local k=$1 t=$2 vs=$3 out
	out=$(cd $C101 && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP RAYON_NUM_THREADS=2 nice -n 15 $VENV/bin/python fail_probe.py dump $k --T $t --cell all 2>&1 \
		&& cd $C101 && PYTHONPATH=$PP $VENV/bin/python fail_probe.py report $k --T $t --cell all ${vs:+--vs $vs} 2>&1)
	echo "$(echo "$out" | grep -E '^==|H1 |PAIRED|failprobe\]' | tr -s ' ' | tr '\n' ';' | cut -c1-900)"
}
SLOCK=/tmp/c101q_score.lock
score_lock() { until mkdir $SLOCK 2>/dev/null; do sleep 30; done; }
score_unlock() { rmdir $SLOCK 2>/dev/null; }
baseline_scores()
{
	score_lock
	local c k s t
	for c in all nom; do
		for k in mpcofA pid lqi mpcofB; do log "C103Q BASELINE $k +ai-$AI track $c: $(score_track $k $c $AI)"; done
	done
	for s in 1 2 3; do for t in $PROBE_T; do log "C103Q PROBE $(trcid_of $s) all T=$t: $(probe $(trcid_of $s) $t)"; done; done
	score_unlock
}
post_end_scores()
{
	local s=$1 k tag t
	k=$(cid_of $s); tag=$(tag_of $s)
	score_lock
	log "C103Q TRACK $tag track all: $(score_track $k all)"
	log "C103Q TRACK $tag track nom: $(score_track $k nom)"
	log "C103Q ALLIN $tag (hold all-in 10 s + pos sensor $SPEC) $(allin_mocap $k 2)"
	for t in $PROBE_T; do log "C103Q PROBE $k all T=$t: $(probe $k $t $(trcid_of $s))"; done
	score_unlock
}
# --- preflight --- (DRY: the git checks and the ABI check only warn)
gitchk() { [ "$DRY" = 1 ] && { echo "DRY WARN (would abort a live run): $1"; return 0; }; abort "$1"; }
git -C $ROOT ls-files --error-unmatch $PREREG >/dev/null 2>&1 || gitchk "prereg $PREREG is not committed"
git -C $ROOT diff --quiet HEAD -- $PREREG || gitchk "prereg has uncommitted edits"
grep -q '^\*\*Status: FROZEN' $PREREG || gitchk "prereg $PREREG is not FROZEN (Luiz's word; the status line must read '**Status: FROZEN')"
git -C $ROOT diff --quiet HEAD -- src/wnn/control logs/controller/ctrl101/track.py logs/controller/ctrl101/fail_probe.py logs/controller/ctrl103/queue_tri.sh logs/controller/ctrl83/cells.py logs/controller/ctrl83/allin.py logs/controller/ctrl83/allin_pos.py logs/controller/ctrl83/score_cell.py \
	|| gitchk "src/wnn/control, the driver or the scorers have uncommitted edits"
abi_ok || gitchk "ram_controller / facade is '$(abi_now)', not ABI $ABI (the pos-sensor + alt-integral fix, prereg §Prerequisite)"
(cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "
from wnn.control.pos_sensor_config import PRESETS
assert PRESETS['mocap'].kwarg() == [0.001, 0.01, 0.001, 0.01, 10.0, 100.0, 100.0, 0.0, 0.0, 0.0, 0.07], PRESETS['mocap'].kwarg()") || abort "PRESETS['mocap'] is not the CTRL-100 sensor"
PTAG=$(cd $D83 && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP $VENV/bin/python -c "import cells as C; print(C.pos_sensor_tag())" 2>/dev/null)
case "$PTAG" in "+pos-mocap-"????????) ;; *) abort "cells.pos_sensor_tag() for $SPEC is '$PTAG'";; esac
(cd $C101 && $VENV/bin/python track.py --help 2>/dev/null | grep -q -- "--alt-integral") || abort "track.py has no --alt-integral (the rival pole3 rows)"
N=0; EST=0
for e in $QUEUE; do
	arm=${e%%:*}; s=${e##*:}
	[ "$arm" = tri ] || abort "bad arm $arm (tri)"
	case "$s" in 1|2|3) ;; 4|5) [ -f $L/$(tr_of $s).done ] || abort "tri s$s: no TR s$s to pair with (TR s4/s5 never flew)";; *) abort "bad seed $s";; esac
	for x in "$(trcid_of $s)__track_all${PTAG}_fig8_T15" "$(trcid_of $s)__track_all${PTAG}_fig8_T5.5" "$(trcid_of $s)__track_all${PTAG}_fig8_T3.5" "$(trcid_of $s)__track_nom${PTAG}_fig8_T15"; do
		[ -f $C101/data/$x.json ] || abort "the paired TR s$s has no tracking cache $x"
	done
	[ -f $D83/data/$(trcid_of $s)__all${PTAG}__10s.json ] || abort "the paired TR s$s has no hold all-in 10 s $SPEC cache"
	[ -f $D83/data/${ARM}_mocap_s${s}__all${PTAG}__10s.json ] || abort "the hover base ${ARM}_mocap_s$s has no hold all-in 10 s $SPEC cache"
	(cd $D83 && PYTHONPATH=$PP $VENV/bin/python -c "import cells as C; assert C.wnn_tag('$(cid_of $s)') == '$(tag_of $s)'") || abort "cells.py does not map $(cid_of $s)"
	tag=$(tag_of $s)
	[ -f $L/$tag.done ] && continue
	[ -e $L/$tag.out ] && [ "$DRY" != 1 ] && abort "$tag.out already exists"
	build $s; N=$((N + 1)); EST=$(awk -v a=$EST -v b=$HOURS 'BEGIN{printf "%.2f", a + b}')
	[ "$DRY" = 1 ] && { echo "DRY $tag  ~$HOURS h"; echo "    TRI: $VAL_RUN"; echo "    TR : $VAL_TR"; }
done
if [ "$DRY" = 1 ]; then
	build 1; TRV=$ARGV
	echo "DRY argv TRI s1:"; echo "    $TRV"
	echo "DRY ABI installed: '$(abi_now)' (live needs '$ABI $ABI')"
	if [ "$BLOCKED" = 1 ]; then
		echo "DRY BLOCKED (C103Q): $N runs validated against the flown TR sN (hash equal beyond alt_integral + save paths), ~$EST h of training;"
		echo "    but EpisodeConfig.pos_sensor_kwargs() REFUSES alt_integral with the mocap sensor on this tree -> needs controller ABI 80 (prereg §Prerequisite). avail now $(avail_gb) GB"
	else
		echo "DRY OK (C103Q): $N runs validated, ~$EST h of training; caches present (tag $PTAG); avail now $(avail_gb) GB"
	fi
	exit 0
fi
[ "$BLOCKED" = 1 ] && abort "the integrator is refused with the mocap sensor on this tree (needs ABI $ABI)"
LOCK=/tmp/queue_tri.pid
[ -f $LOCK ] && kill -0 "$(cat $LOCK)" 2>/dev/null && abort "another C103Q driver is running"
echo $$ > $LOCK
log "C103Q armed (pid $$, ctrl103/queue_tri.sh): CTRL-103 TR + --alt-integral $AI = $N runs, queue [$QUEUE], ABI $ABI, prereg $PREREG, cache tag $PTAG, ~$EST h"
log "C103Q START queue [$QUEUE]"
baseline_scores &
for e in $QUEUE; do
	s=${e##*:}
	tag=$(tag_of $s)
	[ -f $L/$tag.done ] && continue
	[ -e $CTL/stop ] && { wait; rm -f $LOCK; log "C103Q STOPPED before $tag (stop file); queue [$QUEUE]"; exit 0; }
	for st in $CTL/stop_after_s*; do [ -e "$st" ] || continue; n=${st##*_s}; [ "$s" -gt "$n" ] && { wait; rm -f $LOCK; log "C103Q STOPPED after seed s$n (stop file); queue [$QUEUE]"; exit 0; }; done
	git diff --quiet HEAD -- src/wnn/control || abort "src/wnn/control changed under the queue (before $tag)"
	build $s
	while ctrl_busy; do sleep 30; done
	warned=0
	while [ "$(avail_gb)" -lt "$NEED_GB" ]; do
		[ $warned = 1 ] || { log "C103Q WAIT-MEM $tag: available $(avail_gb) GB < $NEED_GB GB; the controller yields to the IDS worker"; warned=1; }
		sleep 300
	done
	abi_ok || abort "not ABI $ABI (before $tag)"
	log "START $tag [C103Q TRI = TR + --alt-integral $AI: does the altitude integrator remove TR's climb-runaway tracking crashes without a tracking-accuracy cost] (ABI $ABI, seed $((31337000 + s)), 35 units, VAL figure T=$VAL_T, ~$HOURS h, avail $(avail_gb) GB; recipe = flown $(tr_of $s) + '$NEW_FLAGS')"
	eval "set -- $ARGV"
	PYTHONPATH=src/wnn nice -n 5 /usr/bin/time -l $VENV/bin/python -u -m wnn.control.phased_ga "$@" > $L/$tag.out 2>&1
	rc=$?
	log "END $tag rc=$rc maxrss=$(rss_of $L/$tag.out) wall=$(wall_of $L/$tag.out) [in-run TEST at 2 s on the VAL figure, NOT the read] $(row $L/$tag.out)"
	if [ $rc -eq 0 ]; then
		touch $L/$tag.done
		post_end_scores $s &
	fi
done
wait
rm -f $LOCK
log "C103Q DONE queue [$QUEUE]"
