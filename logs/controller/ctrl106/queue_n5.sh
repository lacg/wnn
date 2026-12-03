#!/bin/bash
# CTRL-101/103/106 n=5 EXTENSION (Luiz 03/12/2026 ~08:05 EST: "let's do a n=5 for TR, TRI and TRP"; prereg
# docs/ctrl106_tr_alt_integral_pi_prereg.md, "Amendment 1 — n=5 extension (Luiz 03/12)"). Cloned from
# ctrl106/queue_trp.sh. The s1-s3 drivers (ctrl101/queue_track.sh a78, ctrl103/queue_tri.sh a80, ctrl106/queue_trp.sh
# a82) are untouched and still refuse seeds outside 1-3 / pin their own ABI.
#
#   DRY RUN NEEDS EXACTLY:  N5Q_DRY=1 logs/controller/ctrl106/queue_n5.sh
#   (any other value is NOT a dry run: without N5Q_DRY=1 this script arms the queue and trains if the preflight passes.)
#
# Arms (all on controller ABI 82; flag-off identical to 78/80 by the C103I / C103H / ABI-82 determinism gates):
#   TR  sN = the FLOWN a75 l2bnmp_mocap_full_sN argv (deduped by ctrl48/rebuild_argv.py) with the two save paths renamed
#            -> _a82_..._mocap_tr_full_sN, + the TR tracking flags (ctrl101/queue_track.sh TRACK_FLAGS + --obs-acc-ref-xy,
#            copied verbatim). The DRY proves this derivation reproduces the flown a78 TR s1-s3 argv token for token.
#   TRI sN = the TR sN argv AS FLOWN BY THIS QUEUE (rebuild_argv of its .out) with the save paths renamed
#            -> _a82_..._mocap_tri_full_sN, + '--alt-integral pole3'.
#   TRP sN = the same, -> _a82_..._mocap_trp_full_sN, + '--alt-integral pi'.
#   TRI/TRP sN start only after TR sN ENDED rc=0 (.done); if TR sN did not, TRI/TRP sN are SKIPPED (logged) and the
#   queue moves on to the next seed. Before each TRI/TRP run the flown TR sN argv must equal the argv this queue built.
# Order: SEED-MAJOR tr:4 tri:4 trp:4 tr:5 tri:5 trp:5; one run at a time, nice 5, idle-gated, yields to the IDS worker
# (waits for >= NEED_GB available). Seeds 4|5 only (s1-s3 are flown).
# Refuses a live start unless the prereg is FROZEN, carries Amendment 1, the prereg + driver + scorers are committed and
# clean, and ram_controller + the facade both report ABI $ABI.
# Stop before the next run: touch logs/controller/ctrl106/stop_n5. Stop once seed N is done: stop_n5_after_s<N>.
# 'N5Q' lines in ctrl48/runs.log; ends 'N5Q DONE'; abort 'N5Q ABORT: why'.
# Scoring (background, nice 15, serialized by /tmp/c101q_score.lock = the CTRL-101/103/106 lock, ALLIN_POS_SENSOR=mocap):
#   at arm: T0 s4/s5 (the hold base, clamp 40) on the tracking all-in + nominal -> 'N5Q BASELINE' (R1's pairing partner).
#   after each END rc=0: the arm sN tracking all-in + nominal, T in {15, 5.5, 3.5} -> 'N5Q TRACK'; the 10 s HOLD all-in
#   under mocap -> 'N5Q ALLIN'; fail-probe dumps at T in {15, 5.5, 3.5} (3.5 added for the n=5 seeds, Luiz 03/12) + the
#   reports (TR: alone; TRI: vs TR sN; TRP: vs TR sN and vs TRI sN) -> 'N5Q PROBE'; on any hold fail,
#   ctrl103/hold_trace.py on the (up to 3) units carrying them -> 'N5Q HOLDTRACE'.
ROOT=/Users/lacg/wnn
cd $ROOT || exit 1
SAVE=logs/controller/ctrl48
L=$SAVE
RUNS=$L/runs.log
VENV=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv
ABI=82
QUEUE=${N5Q_QUEUE:-tr:4 tri:4 trp:4 tr:5 tri:5 trp:5}
DRY=${N5Q_DRY:-0}
CTL=$ROOT/logs/controller/ctrl106
C103=$ROOT/logs/controller/ctrl103
C101=$ROOT/logs/controller/ctrl101
D83=$ROOT/logs/controller/ctrl83
PREREG=docs/ctrl106_tr_alt_integral_pi_prereg.md
AMEND='^## Amendment 1 — n=5 extension (Luiz 03/12)'
UNITS="--test-seeds $(seq -f %.0f 99990101 99990135 | tr "\n" " ")"
SENSOR="--pos-sensor-noise 0.001 0.01 --alt-sensor-noise 0.001 0.01 --pos-sensor-delay 10 --pos-sensor-rate 100 --alt-sensor-rate 100 --pos-sensor-drop 0.07"
SPEC=mocap
PFX=C-S2-d_wposx2
MID=rf_c200_dc_biasin_ms01_P_both_L1_yld
ARM=l2bnmp
ARM_FLAGS="--anchor-mass nominal --teacher-privileged --teacher-drop-infeasible"
BASE_STEPS=2000
VAL_T=5.5
# = ctrl101/queue_track.sh TRACK_FLAGS (the flown TR recipe; the DRY proves the derivation against the a78 TR s1-s3 argv)
TRACK_FLAGS="--track fig8 --track-T-range 3.5 20 --track-hold-frac 0.25 --track-ramp-frac 0.25 --track-ramp-s 1.0 --track-rotate --track-lead-s 0.15 --track-max-tilt-deg 40 --track-crash-m 1.0 --track-teacher ff --track-eval-T $VAL_T --track-test fig8:15,5.5,3.5 --track-laps 4 --obs-vel-err-xy"
TR_FLAGS="$TRACK_FLAGS --obs-acc-ref-xy"
TRACK_TOKEN="track:fig8:T[3.5,20],hold=0.25,ramp=0.25/1s,rot,lead=0.15s,tilt=40,crash=1m,eval=$VAL_T+rows:ev+ar"
PERIODS=15,5.5,3.5
PROBE_T="15 5.5 3.5"
PP=$ROOT/src
log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
abort() { [ "$DRY" = 1 ] || log "N5Q ABORT: $1"; echo "N5Q ABORT: $1" >&2; exit 1; }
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
# tag_of(arm, s) / cid_of(arm, s): arm in tr | tri | trp; s1-s3 are the flown a78 / a80 / a82 runs, s4-s5 this queue's a82
tag_of()
{
	local a=$1 s=$2 abi=$ABI
	[ "$s" -le 3 ] && case $a in tr) abi=78;; tri) abi=80;; trp) abi=82;; esac
	echo ${PFX}_a${abi}_${MID}_gt_${ARM}_mocap_${a}_full_s$s
}
hover_of() { echo ${PFX}_a75_${MID}_gt_${ARM}_mocap_full_s$1; }
cid_of() { echo ${ARM}_mocap_$1_s$2; }
ai_of() { case $1 in tri) echo pole3;; trp) echo pi;; tr) echo off;; esac; }
what_of()
{
	case $1 in
		tr) echo "TR = l2bnmp_mocap + figure-8 tracking mix + ev + ar rows (n=5 extension of CTRL-101 R1/R2)";;
		tri) echo "TRI = TR + --alt-integral pole3: does the fast integrator remove the drift-climb crashes (n=5 extension of CTRL-103)";;
		trp) echo "TRP = TR + --alt-integral pi: does the slow integrator keep the drift-climb fix without pole3's hold fails (n=5 extension of CTRL-106)";;
	esac
}
count() { echo "$1" | grep -o -- "$2" | wc -l | tr -d ' '; }
ctrl_busy() { pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" >/dev/null; }
abi_now() { (cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "import ram_controller as c, wnn.control._accel as f; print(c.ABI_VERSION, f.EXPECTED_ABI)" 2>/dev/null); }
abi_ok() { [ "$(abi_now)" = "$ABI $ABI" ]; }
avail_gb() { $VENV/bin/python -c "import psutil; print(int(psutil.virtual_memory().available / 1024 ** 3))"; }
NEED_GB=13      # TRI peak RSS 12.06 / 8.54 / 9.05 GB, TR 6.75 / 8.17 / 7.23 GB (C103Q / C101Q END lines)
HOURS=1.25      # TR walls 77.3 / 71.8 / 63.8 min, TRI 73.5 / 49.1 / 58.9 min (CTRL-106 prereg §Compute)
# validate(argv) -> 'OK <seed> | steps .. | anchor .. | priv .. | <folds> <units> <u0> <u1> | val <n> <tail>
#   | HTR <hash WITHOUT the tracking keys + alt_integral + save paths> | HAI <hash WITHOUT alt_integral + save paths>
#   | TRACK <token> | tilt <deg> | HOLD-REF <zero|T|n/a> | ALT <off|pi|pole3> | PSK <ok|REFUSED> || SENSOR <token> MOCAP=<0|1>'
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
	if 'refuses alt_integral' not in str(e):
		raise
	psk = 'REFUSED'
	mode = a.alt_integral; a.alt_integral = 'off'; ec = p.episode_config_from_args(a); a.alt_integral = mode
p._resolve_ctbr(a, ec); p.resolve_block10_args(a); c = a._ctbr
trk = ('track', 'track_T_range', 'track_hold_frac', 'track_ramp_frac', 'track_ramp_s', 'track_rotate', 'track_lead_s',
       'track_max_tilt_deg', 'track_crash_m', 'track_eval_T', 'track_teacher', 'track_test', 'track_laps',
       'obs_vel_err_xy', 'obs_acc_ref_xy')
def h(skip_a, skip_ec):
	rest = repr(sorted((k, repr(v)) for k, v in c.items())) + repr(sorted((k, repr(v)) for k, v in vars(a).items() if not k.startswith('_') and k not in skip_a))
	rest += repr([(f.name, repr(getattr(ec, f.name))) for f in dc.fields(ec) if f.name not in skip_ec])
	return hashlib.sha256(rest.encode()).hexdigest()[:16]
base = ('save_stage_checkpoints', 'save_winner', 'alt_integral')
htr = h(base + trk, ('alt_integral', 'track', 'pos_max_tilt_rad'))
hai = h(base, ('alt_integral',))
ps = ec.pos_sensor
assert ec.steps_per_episode == a.steps, (ec.steps_per_episode, a.steps)
assert ec.alt_integral == a.alt_integral, (ec.alt_integral, a.alt_integral)
hold = C.apply('all', ec)
href = 'n/a' if hold.track is None else ('zero' if hold.track.eval_period_s is None else '%g' % hold.track.eval_period_s)
print('OK', a.base_seed, '| steps', ec.steps_per_episode, 'dt', ec.dt, 'horizon %gs' % (ec.steps_per_episode * ec.dt), 'ar', a.action_repeat,
      '| anchor', a.anchor_mass, '| priv', teacher_priv_token(ec) or 'off', '|', a.num_eval_folds, len(a.test_seeds), a.test_seeds[0], a.test_seeds[-1],
      '| val', a.val_units, a.select_tail, '| HTR', htr, '| HAI', hai,
      '| TRACK', p.track_token(a, ec) or 'off', '| tilt %.1f' % math.degrees(ec.pos_max_tilt_rad), '| HOLD-REF', href,
      '| ALT', a.alt_integral, '| PSK', psk,
      '|| SENSOR', ps.token() if ps is not None else 'off', 'MOCAP=%d' % int(ps is not None and ps == PRESETS['mocap'] and ps.kwarg() == PRESETS['mocap'].kwarg()))" "$1" 2>&1 | tail -1)
}
# field(v, NAME) -> the value after '| NAME ' in a validate line
field() { echo "$1" | sed -E "s/.*\| $2 ([^ |]+).*/\1/"; }
head_of() { echo "${1%% | HTR *}"; }
common_checks()
{
	local who=$1 argv=$2
	echo "$argv" | grep -q -- "$UNITS" || abort "$who: the 35 TEST units changed"
	echo "$argv" | grep -q -- "$SENSOR" || abort "$who: the mocap sensor flags are missing"
	echo "$argv" | grep -qE -- "--obs-cascade-dhat|--yaw-trim-ff|--refine-fitness" && abort "$who: a model-free / refine rule is broken"
	for t in "--output-mode ctbr " "--action-repeat 10 " "--val-units 20 " "--select-tail p99" "--num-eval-folds 5 " "--memory-mode BINARY " "--translation "; do
		echo "$argv " | grep -q -- "$t" || abort "$who: '$t' missing"
	done
}
# build_tr(s) -> sets ARGV, VAL_RUN (the TR sN argv from the flown hover base) or aborts. Same derivation as
# ctrl101/queue_track.sh build tr, only the new tag's ABI token differs (a82).
build_tr()
{
	local s=$1 f flown old new ndel nadd v vf nf
	f=$(hover_of $s)
	[ -f $L/$f.done ] || abort "tr s$s: the flown hover base $f has not finished"
	flown=$($VENV/bin/python $L/rebuild_argv.py $L/$f.out argv 2>/dev/null) || abort "tr s$s: flown hover argv dedupe failed"
	echo "$flown " | grep -q -- "$ARM_FLAGS " || abort "tr s$s: the flown argv lacks the arm flags '$ARM_FLAGS'"
	echo "$flown " | grep -qE -- "--track|--obs-vel-err-xy|--obs-acc-ref-xy|--alt-integral" && abort "tr s$s: the flown hover argv already carries tracking / alt-integral flags"
	[ "$(count "$flown " "--steps $BASE_STEPS ")" = 1 ] || abort "tr s$s: '--steps $BASE_STEPS' not exactly once"
	[ "$(count "$flown " "--steps ")" = 1 ] || abort "tr s$s: more than one --steps"
	[ "$(count "$flown " "--base-seed $((31337000 + s)) ")" = 1 ] || abort "tr s$s: --base-seed $((31337000 + s)) not exactly once"
	old=_a75_${MID}_gt_${ARM}_mocap_full_s$s; new=${2:-_a${ABI}}_${MID}_gt_${ARM}_mocap_tr_full_s$s
	[ "$(count "$flown" "$old")" = 2 ] || abort "tr s$s: expected the hover tag in exactly 2 save paths, got $(count "$flown" "$old")"
	nf=$(echo $TR_FLAGS | wc -w | tr -d ' ')
	ARGV="${flown//$old/$new} $TR_FLAGS"
	ndel=$(diff <(echo "$flown" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep -c '^<')
	nadd=$(diff <(echo "$flown" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep -c '^>')
	[ "$ndel" = 2 ] && [ "$nadd" = $((2 + nf)) ] || abort "tr s$s: expected -2 +$((2 + nf)) tokens, got -$ndel +$nadd"
	common_checks "tr s$s" "$ARGV"
	v=$(validate "$ARGV"); vf=$(validate "$flown"); VAL_RUN=$v; VAL_PARENT=$vf
	case "$v" in "OK $((31337000 + s)) | steps $BASE_STEPS dt 0.001 horizon 2s ar 10 | anchor nominal | priv "*"| 5 35 99990101 99990135 | val 20 p99 | "*"| TRACK $TRACK_TOKEN | tilt 40.0 | HOLD-REF zero | ALT off | PSK ok || SENSOR pos_sensor:"*" MOCAP=1") ;; *) abort "tr s$s: mis-resolved: $v";; esac
	case "$vf" in "OK $((31337000 + s)) | steps $BASE_STEPS dt 0.001 horizon 2s ar 10 | "*"| TRACK off | tilt 30.0 | HOLD-REF n/a | ALT off | PSK ok || SENSOR pos_sensor:"*" MOCAP=1") ;; *) abort "tr s$s: the flown hover argv mis-resolved: $vf";; esac
	[ "$(head_of "$v")" = "$(head_of "$vf")" ] && [ "$(field "$v" HTR)" = "$(field "$vf" HTR)" ] \
		|| abort "tr s$s: resolves differently from the hover base $f beyond the tracking keys: '$v' vs '$vf'"
	[ "${v##*|| }" = "${vf##*|| }" ] || abort "tr s$s: the sensor resolves differently from the hover base"
}
# build_ai(arm, s, tr_argv, tr_label) -> sets ARGV, VAL_RUN (TRI / TRP sN from a TR sN argv) or aborts
build_ai()
{
	local arm=$1 s=$2 tra=$3 lab=$4 ai old new ndel nadd v vt
	ai=$(ai_of $arm)
	echo "$tra " | grep -q -- "--alt-integral" && abort "$arm s$s: the $lab TR argv already carries --alt-integral"
	echo "$tra " | grep -q -- "--obs-acc-ref-xy " || abort "$arm s$s: the $lab argv is not TR (no --obs-acc-ref-xy)"
	[ "$(count "$tra " "--base-seed $((31337000 + s)) ")" = 1 ] || abort "$arm s$s: --base-seed $((31337000 + s)) not exactly once"
	old=_a${ABI}_${MID}_gt_${ARM}_mocap_tr_full_s$s; new=_a${ABI}_${MID}_gt_${ARM}_mocap_${arm}_full_s$s
	[ "$(count "$tra" "$old")" = 2 ] || abort "$arm s$s: expected the $lab TR tag in exactly 2 save paths, got $(count "$tra" "$old")"
	ARGV="${tra//$old/$new} --alt-integral $ai"
	ndel=$(diff <(echo "$tra" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep -c '^<')
	nadd=$(diff <(echo "$tra" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep -c '^>')
	[ "$ndel" = 2 ] && [ "$nadd" = 4 ] || abort "$arm s$s: expected -2 +4 tokens (2 save paths + '--alt-integral $ai'), got -$ndel +$nadd"
	common_checks "$arm s$s" "$ARGV"
	v=$(validate "$ARGV"); vt=$(validate "$tra"); VAL_RUN=$v; VAL_PARENT=$vt
	case "$v" in "OK $((31337000 + s)) | steps 2000 dt 0.001 horizon 2s ar 10 | anchor nominal | priv "*"| 5 35 99990101 99990135 | val 20 p99 | "*"| TRACK $TRACK_TOKEN | tilt 40.0 | HOLD-REF zero | ALT $ai | PSK ok || SENSOR pos_sensor:"*" MOCAP=1") ;; *) abort "$arm s$s: mis-resolved: $v";; esac
	case "$vt" in "OK $((31337000 + s)) | steps 2000 dt 0.001 horizon 2s ar 10 | "*"| TRACK $TRACK_TOKEN | tilt 40.0 | HOLD-REF zero | ALT off | PSK ok || SENSOR pos_sensor:"*" MOCAP=1") ;; *) abort "$arm s$s: the $lab TR argv mis-resolved: $vt";; esac
	[ "$(head_of "$v")" = "$(head_of "$vt")" ] && [ "$(field "$v" HAI)" = "$(field "$vt" HAI)" ] && [ "$(field "$v" HTR)" = "$(field "$vt" HTR)" ] \
		|| abort "$arm s$s: resolves differently from the $lab TR sN beyond alt_integral: '$v' vs '$vt'"
	[ "${v##*|| }" = "${vt##*|| }" ] || abort "$arm s$s: the sensor resolves differently from TR sN"
}
# tr_flown(s) -> the TR sN argv as flown by THIS queue (rebuild_argv of its .out), checked == the argv build_tr makes
tr_flown()
{
	local s=$1 t fl
	t=$(tag_of tr $s)
	[ -f $L/$t.done ] || return 1
	fl=$($VENV/bin/python $L/rebuild_argv.py $L/$t.out argv 2>/dev/null) || abort "s$s: flown TR argv dedupe failed"
	build_tr $s
	[ "$fl" = "$ARGV" ] || abort "s$s: the flown TR $t argv differs from the argv this queue builds"
	TR_ARGV=$fl
}
build()
{
	local arm=$1 s=$2
	case $arm in
		tr) build_tr $s;;
		tri|trp) tr_flown $s || abort "$arm s$s: TR s$s ($(tag_of tr $s)) has not ended rc=0"; build_ai $arm $s "$TR_ARGV" flown;;
	esac
}
score_track()
{
	local k=$1 cell=$2 cl=$3 out rc
	out=$(cd $C101 && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP RAYON_NUM_THREADS=2 nice -n 15 $VENV/bin/python track.py score $k --T $PERIODS --cell $cell ${cl:+--track-tilt-clamp-deg $cl} 2>&1); rc=$?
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
probe()
{
	local k=$1 t=$2 vs=$3 out
	out=$(cd $C101 && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP RAYON_NUM_THREADS=2 nice -n 15 $VENV/bin/python fail_probe.py dump $k --T $t --cell all 2>&1 \
		&& cd $C101 && PYTHONPATH=$PP $VENV/bin/python fail_probe.py report $k --T $t --cell all ${vs:+--vs $vs} 2>&1)
	echo "$(echo "$out" | grep -E '^==|WHEN|SPLIT|H1 |PAIRED|failprobe\]' | tr -s ' ' | tr '\n' ';' | cut -c1-1100)"
}
report_only()
{
	local k=$1 t=$2 vs=$3
	(cd $C101 && PYTHONPATH=$PP $VENV/bin/python fail_probe.py report $k --T $t --cell all ${vs:+--vs $vs} 2>&1) | grep -E '^==|SPLIT|PAIRED' | tr -s ' ' | tr '\n' ';' | cut -c1-600
}
hold_fail_units()
{
	(cd /tmp && $VENV/bin/python -c "
import glob, sys, numpy as np
f = glob.glob('$D83/data/$1__all+pos-$SPEC-*__10s.npz')
if len(f) != 1: sys.exit('hold npz: %d files' % len(f))
u = sorted(((int(r[4]), int(r[0])) for r in np.load(f[0])['units'] if int(r[4]) > 0), reverse=True)[:3]
print(' '.join(str(x) for _, x in u))")
}
hold_trace()
{
	local k=$1 u=$2
	(cd $C103 && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP RAYON_NUM_THREADS=2 nice -n 15 $VENV/bin/python hold_trace.py $k --unit $u 2>&1) \
		| grep -E '^\[holdtrace\] (gate|FAIL|STABLE)|GATE FAIL|Error' | sed -E 's/"(diverged|t_end|att_last_2s|ez_end|p_sp_absmax|q_sp_absmax|r_sp_absmax|T_sp_mean)": [^,}]+,? ?//g' \
		| tr -s ' ' | tr '\n' ';' | cut -c1-1500
}
SLOCK=/tmp/c101q_score.lock
score_lock() { until mkdir $SLOCK 2>/dev/null; do sleep 30; done; }
score_unlock() { rmdir $SLOCK 2>/dev/null; }
# at arm: T0 = the hold base l2bnmp_mocap s4/s5 re-scored on the figure with the CTRL-101 Amendment-2 clamp 40 (R1 reads
# TR sN against T0 sN; T0 s1-s3 were scored by C101Q) -> 'N5Q BASELINE'
baseline_scores()
{
	local c s
	score_lock
	for c in all nom; do for s in 4 5; do
		log "N5Q BASELINE T0 ${ARM}_mocap_s$s clamp40 track $c: $(score_track ${ARM}_mocap_s$s $c 40)"
	done; done
	score_unlock
}
post_end_scores()
{
	local arm=$1 s=$2 k tag t u
	k=$(cid_of $arm $s); tag=$(tag_of $arm $s)
	score_lock
	log "N5Q TRACK $tag track all: $(score_track $k all)"
	log "N5Q TRACK $tag track nom: $(score_track $k nom)"
	log "N5Q ALLIN $tag (hold all-in 10 s + pos sensor $SPEC) $(allin_mocap $k 2)"
	for t in $PROBE_T; do
		case $arm in
			tr) log "N5Q PROBE $k all T=$t: $(probe $k $t)";;
			tri) log "N5Q PROBE $k all T=$t vs TR: $(probe $k $t $(cid_of tr $s))";;
			trp) log "N5Q PROBE $k all T=$t vs TR: $(probe $k $t $(cid_of tr $s))"
			     log "N5Q PROBE $k all T=$t vs TRI: $(report_only $k $t $(cid_of tri $s))";;
		esac
	done
	for u in $(hold_fail_units $k); do log "N5Q HOLDTRACE $k u$u: $(hold_trace $k $u)"; done
	score_unlock
}
# --- preflight --- (DRY: the git, FROZEN, amendment and ABI checks only warn)
gitchk() { [ "$DRY" = 1 ] && { echo "DRY WARN (would abort a live run): $1"; return 0; }; abort "$1"; }
git -C $ROOT ls-files --error-unmatch $PREREG >/dev/null 2>&1 || gitchk "prereg $PREREG is not committed"
git -C $ROOT diff --quiet HEAD -- $PREREG || gitchk "prereg has uncommitted edits"
grep -q '^\*\*Status: FROZEN' $ROOT/$PREREG || gitchk "prereg $PREREG is not FROZEN"
grep -q "$AMEND" $ROOT/$PREREG || gitchk "prereg $PREREG has no '$AMEND' section (Luiz's n=5 word, 03/12)"
git -C $ROOT ls-files --error-unmatch logs/controller/ctrl106/queue_n5.sh >/dev/null 2>&1 || gitchk "this driver is not committed"
git -C $ROOT diff --quiet HEAD -- src/wnn/control logs/controller/ctrl101/track.py logs/controller/ctrl101/fail_probe.py logs/controller/ctrl106/queue_n5.sh logs/controller/ctrl103/hold_trace.py logs/controller/ctrl83/cells.py logs/controller/ctrl83/allin.py logs/controller/ctrl83/allin_pos.py logs/controller/ctrl83/score_cell.py logs/controller/ctrl48/rebuild_argv.py \
	|| gitchk "src/wnn/control, the driver or the scorers have uncommitted edits"
abi_ok || gitchk "ram_controller / facade is '$(abi_now)', not ABI $ABI (Amendment 1 lineage)"
(cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "
from wnn.control.pos_sensor_config import PRESETS
assert PRESETS['mocap'].kwarg() == [0.001, 0.01, 0.001, 0.01, 10.0, 100.0, 100.0, 0.0, 0.0, 0.0, 0.07], PRESETS['mocap'].kwarg()") || abort "PRESETS['mocap'] is not the CTRL-100 sensor"
PTAG=$(cd $D83 && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP $VENV/bin/python -c "import cells as C; print(C.pos_sensor_tag())" 2>/dev/null)
case "$PTAG" in "+pos-mocap-"????????) ;; *) abort "cells.pos_sensor_tag() for $SPEC is '$PTAG'";; esac
grep -q 'SPLIT launch' $C101/fail_probe.py || abort "fail_probe.py has no SPLIT line"
[ -f $C103/hold_trace.py ] || abort "ctrl103/hold_trace.py missing"
# the derivation proof: build_tr / build_ai reproduce the FLOWN s1-s3 argv token for token (tags aside)
for s in 1 2 3; do
	build_tr $s _a78; trs=$ARGV
	ftr=$($VENV/bin/python $L/rebuild_argv.py $L/$(tag_of tr $s).out argv 2>/dev/null) || abort "s$s: flown TR argv dedupe failed"
	[ "$trs" = "$ftr" ] || abort "s$s: build_tr does not reproduce the flown a78 TR s$s argv"
	for a in tri trp; do
		fa=$($VENV/bin/python $L/rebuild_argv.py $L/$(tag_of $a $s).out argv 2>/dev/null) || abort "s$s: flown $a argv dedupe failed"
		x=${trs//_a78_${MID}_gt_${ARM}_mocap_tr_full_s$s/_a${ABI}_${MID}_gt_${ARM}_mocap_tr_full_s$s}
		build_ai $a $s "$x" "s1-3-proof"
		ftag=$(tag_of $a $s); ftag=${ftag#$PFX}
		got=${ARGV//_a${ABI}_${MID}_gt_${ARM}_mocap_${a}_full_s$s/_${a}_TAG_}; want=${fa//$ftag/_${a}_TAG_}
		[ "$(count "$got" "_${a}_TAG_")" = 2 ] && [ "$got" = "$want" ] || abort "s$s: build_ai $a does not reproduce the flown $(tag_of $a $s) argv"
	done
	[ "$DRY" = 1 ] && echo "DRY PROOF s$s: build_tr == flown a78 TR s$s; build_ai tri/trp == flown a80 TRI s$s / a82 TRP s$s (tags aside)"
done
N=0; EST=0
for e in $QUEUE; do
	arm=${e%%:*}; s=${e##*:}
	case "$arm" in tr|tri|trp) ;; *) abort "bad arm $arm (tr | tri | trp)";; esac
	case "$s" in 4|5) ;; *) abort "bad seed $s (this queue flies s4/s5 only; s1-s3 are flown)";; esac
	[ -f $D83/data/${ARM}_mocap_s${s}__all${PTAG}__10s.json ] || abort "the hover base ${ARM}_mocap_s$s has no hold all-in 10 s $SPEC cache"
	(cd $D83 && PYTHONPATH=$PP $VENV/bin/python -c "import cells as C; assert C.wnn_tag('$(cid_of $arm $s)') == '$(tag_of $arm $s)', C.wnn_tag('$(cid_of $arm $s)')") \
		|| abort "cells.py does not map $(cid_of $arm $s) to $(tag_of $arm $s)"
	tag=$(tag_of $arm $s)
	[ -f $L/$tag.done ] && continue
	[ -e $L/$tag.out ] && [ "$DRY" != 1 ] && abort "$tag.out already exists"
	N=$((N + 1)); EST=$(awk -v a=$EST -v b=$HOURS 'BEGIN{printf "%.2f", a + b}')
	if [ "$DRY" = 1 ]; then
		if [ $arm = tr ]; then
			build_tr $s
		elif tr_flown $s; then
			build_ai $arm $s "$TR_ARGV" flown
		else
			build_tr $s; build_ai $arm $s "$ARGV" "HYPOTHETICAL (built, not yet flown)"
			echo "    (TR s$s not flown yet: checked against the TR argv this queue will fly; re-checked LIVE vs the flown TR s$s .out)"
		fi
		echo "DRY $tag  ~$HOURS h"; echo "    run   : $VAL_RUN"; echo "    parent: $VAL_PARENT"
	fi
done
if [ "$DRY" = 1 ]; then
	build_tr 4; echo "DRY argv TR s4:"; echo "    $ARGV"
	build_ai trp 4 "$ARGV" hypothetical; echo "DRY argv TRP s4 (hypothetical TR s4):"; echo "    $ARGV"
	echo "DRY ABI installed: '$(abi_now)' (live needs '$ABI $ABI')"
	echo "DRY OK (N5Q): $N runs validated, ~$EST h of training + ~25 min scoring per run (background); cache tag $PTAG; avail now $(avail_gb) GB (need $NEED_GB)"
	exit 0
fi
LOCK=/tmp/queue_n5.pid
[ -f $LOCK ] && kill -0 "$(cat $LOCK)" 2>/dev/null && abort "another N5Q driver is running"
for o in queue_track queue_tri queue_trp; do
	[ -f /tmp/$o.pid ] && kill -0 "$(cat /tmp/$o.pid)" 2>/dev/null && abort "the $o driver is still running (one controller run at a time)"
done
echo $$ > $LOCK
log "N5Q armed (pid $$, ctrl106/queue_n5.sh): n=5 extension of TR / TRI / TRP (Luiz 03/12, prereg $PREREG Amendment 1) = $N runs, queue [$QUEUE], ABI $ABI, cache tag $PTAG, ~$EST h of training"
log "N5Q START queue [$QUEUE]"
baseline_scores &
for e in $QUEUE; do
	arm=${e%%:*}; s=${e##*:}
	tag=$(tag_of $arm $s)
	[ -f $L/$tag.done ] && continue
	[ -e $CTL/stop_n5 ] && { wait; rm -f $LOCK; log "N5Q STOPPED before $tag (stop_n5); queue [$QUEUE]"; exit 0; }
	for st in $CTL/stop_n5_after_s*; do [ -e "$st" ] || continue; n=${st##*_s}; [ "$s" -gt "$n" ] && { wait; rm -f $LOCK; log "N5Q STOPPED after seed s$n (stop file); queue [$QUEUE]"; exit 0; }; done
	if [ $arm != tr ] && [ ! -f $L/$(tag_of tr $s).done ]; then
		log "N5Q SKIP $tag: TR s$s ($(tag_of tr $s)) did not end rc=0 (TRI/TRP sN derive from the flown TR sN)"
		continue
	fi
	git diff --quiet HEAD -- src/wnn/control || abort "src/wnn/control changed under the queue (before $tag)"
	build $arm $s
	while ctrl_busy; do sleep 30; done
	warned=0
	while [ "$(avail_gb)" -lt "$NEED_GB" ]; do
		[ $warned = 1 ] || { log "N5Q WAIT-MEM $tag: available $(avail_gb) GB < $NEED_GB GB; the controller yields to the IDS worker"; warned=1; }
		sleep 300
	done
	abi_ok || abort "not ABI $ABI (before $tag)"
	log "START $tag [N5Q $(what_of $arm)] (ABI $ABI, seed $((31337000 + s)), 35 units, VAL figure T=$VAL_T, ~$HOURS h, avail $(avail_gb) GB; recipe = $([ $arm = tr ] && echo "flown $(hover_of $s) + TR tracking flags" || echo "flown $(tag_of tr $s) + '--alt-integral $(ai_of $arm)'"))"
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
log "N5Q DONE queue [$QUEUE]"
