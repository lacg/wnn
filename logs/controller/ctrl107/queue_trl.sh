#!/bin/bash
# CTRL-107 lever 1 — the tracking rows' ladder over their PHYSICAL range (Luiz 03/12/2026 ~09:40 EST: "lever 1 first ...
# fly it as a TR arm and a TRP arm paired by seed"; prereg docs/ctrl107_t35_track_input_range_prereg.md). Cloned from
# ctrl106/queue_n5.sh (same guards).
#
#   DRY RUN NEEDS EXACTLY:  C107Q_DRY=1 logs/controller/ctrl107/queue_trl.sh
#   (any other value is NOT a dry run: without C107Q_DRY=1 this script arms the queue and trains if the preflight passes.)
#
# Amendment TRL2 (Luiz 03/12 ~14:20 EST, "add a third arm, TRL + lever 2"): the queue re-pins to controller ABI 83
# (--track-T-dist, ctrl107-lever2). TRL / TRPL are flag-off on lever 2, so they are ABI-82 identical by the C107I gate.
#   TRL2 sN = the FLOWN TR sN argv, save paths -> _a83_..._mocap_trl2_full_sN, + '--track-input-range $RANGE
#             --track-T-dist $TDIST' (= TRL sN + the lever-2 flag; -2 +6 vs TR). Pair: TRL sN (and TR sN, reported).
# ABI decision, after 'N5Q DONE': wait while the C107I install waiter (ctrl107/install_abi83_after_c107.sh, pid in
# /tmp/c107i.pid) is alive; then its LAST outcome decides:
#   'C107I: DONE'        -> ABI 83, all 15 entries;
#   'C107I: !! REFUSED'  -> FALLBACK (a): ABI 82, the trl2 entries are dropped (logged 'C107Q TRL2 SKIPPED'), TRL /
#                           TRPL fly as the lever-1 prereg (a82 tags);
#   neither              -> ABORT (outcome unknown: a human looks).
# The flown ABI is written to ctrl107/abi_flown; ctrl83/cells.py reads it for the trl / trpl / trl2 tags.
# Arms (controller ABI 82 at freeze, 83 by the amendment; the lever-1 flag is Python-only, wnn.control.track_input_range):
#   TRL  sN = the FLOWN TR  sN argv (rebuild_argv of its .out; a78 s1-s3, a82 s4-s5) with the two save paths renamed
#             -> _a82_..._mocap_trl_full_sN,  + '--track-input-range $RANGE'. Pair: TR sN.
#   TRPL sN = the FLOWN TRP sN argv (a82 s1-s5) with the two save paths renamed -> _a82_..._mocap_trpl_full_sN,
#             + '--track-input-range $RANGE'. Pair: TRP sN.
#   Exactly -2 +4 tokens vs the parent. The resolver hash WITHOUT the save paths and track_input_range must equal the
#   parent's; the calibration token must be the parent's + ',track:<spec>'.
# Order: SEED-MAJOR trl:1 trpl:1 trl2:1 trl:2 trpl:2 trl2:2 ... trl:5 trpl:5 trl2:5; one run at a time, nice 5, idle-gated, yields to the IDS
# worker (waits for >= NEED_GB available). A run whose parent has not ENDED rc=0 (.done) is SKIPPED (logged).
# Waits for 'N5Q DONE' (ctrl106/queue_n5.sh, which flies TR/TRP s4-s5) before its first run; refuses if N5Q ended any
# other way. Then the FLAG-OFF DETERMINISM GATE (scripts/ctrl_determinism_gate.sh on the TR s1 base, the pre-CTRL-107
# tree $GATE_BASE vs this tree twice, same ABI-82 wheel) must PASS before the first run.
# Refuses a live start unless the prereg is FROZEN and names the exact $RANGE, the prereg + driver + scorers are
# committed and clean, and ram_controller + the facade both report ABI $ABI.
# Stop before the next run: touch logs/controller/ctrl107/stop. Stop once seed N is done: stop_after_s<N>.
# 'C107Q' lines in ctrl48/runs.log; ends 'C107Q DONE'; abort 'C107Q ABORT: why'.
# Scoring (background, nice 15, serialized by /tmp/c101q_score.lock, ALLIN_POS_SENSOR=mocap), after each END rc=0:
#   the arm's tracking all-in + nominal, T in {15, 5.5, 3.5} -> 'C107Q TRACK'; the 10 s HOLD all-in under mocap ->
#   'C107Q ALLIN'; fail-probe dumps at T in {15, 5.5, 3.5} + the report vs the pair partner (whose dump is made first,
#   cached) -> 'C107Q PROBE'; the saturation probe at T = 3.5 for the arm and its partner -> 'C107Q SAT'; on any hold
#   fail, ctrl103/hold_trace.py on the (up to 3) units carrying them -> 'C107Q HOLDTRACE'.
ROOT=/Users/lacg/wnn
cd $ROOT || exit 1
SAVE=logs/controller/ctrl48
L=$SAVE
RUNS=$L/runs.log
VENV=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv
ABI=83          # the amendment's pin; decide_abi() sets the flown ABI (83, or 82 under fallback (a)) after 'N5Q DONE'
PARENT_ABI=82   # TR s4-s5 and TRP s1-s5 flew a82 (TR s1-s3 a78)
RANGE="ar=0.1:7,ev=0.01:2"
RANGE_TOK="ar=0.1:7+ev=0.01:2"
TDIST="fastmix:0.3:3.5:4.5"
QUEUE=${C107Q_QUEUE:-trl:1 trpl:1 trl2:1 trl:2 trpl:2 trl2:2 trl:3 trpl:3 trl2:3 trl:4 trpl:4 trl2:4 trl:5 trpl:5 trl2:5}
DRY=${C107Q_DRY:-0}
CTL=$ROOT/logs/controller/ctrl107
ABI_FLOWN=$CTL/abi_flown
W82=/Volumes/20260401-WDBlack-SN850X-2TB/ctrl103col34_wheel/ram_controller-2026.212.37-cp311-abi3-macosx_11_0_arm64.whl
U82=/tmp/c107q_w82   # the ABI-82 wheel unpacked: the lever-1 gate's OLD leg (pre-CTRL-107 tree, facade 82) under ABI 83
C103=$ROOT/logs/controller/ctrl103
C101=$ROOT/logs/controller/ctrl101
D83=$ROOT/logs/controller/ctrl83
PREREG=docs/ctrl107_t35_track_input_range_prereg.md
GATE_BASE=7c1c17ab      # the last commit before CTRL-107 lever 1 (the investigation); the gate's OLD leg
GATE_OLD=/tmp/c107_gate_old
GATE=$CTL/gate_flagoff
TRS1=$ROOT/$L/C-S2-d_wposx2_a78_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_tr_full_s1.out
UNITS="--test-seeds $(seq -f %.0f 99990101 99990135 | tr "\n" " ")"
SENSOR="--pos-sensor-noise 0.001 0.01 --alt-sensor-noise 0.001 0.01 --pos-sensor-delay 10 --pos-sensor-rate 100 --alt-sensor-rate 100 --pos-sensor-drop 0.07"
SPEC=mocap
PFX=C-S2-d_wposx2
MID=rf_c200_dc_biasin_ms01_P_both_L1_yld
ARM=l2bnmp
VAL_T=5.5
TRACK_TOKEN="track:fig8:T[3.5,20],hold=0.25,ramp=0.25/1s,rot,lead=0.15s,tilt=40,crash=1m,eval=$VAL_T+rows:ev+ar"
TRACK_TOKEN2="track:fig8:T[3.5,20],Tdist=$TDIST,hold=0.25,ramp=0.25/1s,rot,lead=0.15s,tilt=40,crash=1m,eval=$VAL_T+rows:ev+ar"
PERIODS=15,5.5,3.5
PROBE_T="15 5.5 3.5"
SAT_T=3.5
PP=${C107Q_PP:-$ROOT/src}   # C107Q_PP: DRY ONLY (e.g. the unpacked ABI-83 wheel + the ctrl107-lever2 tree before the merge)
[ "$DRY" != 1 ] && [ -n "${C107Q_PP:-}" ] && { echo "C107Q_PP is a DRY-only override" >&2; exit 1; }
log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
abort() { [ "$DRY" = 1 ] || log "C107Q ABORT: $1"; echo "C107Q ABORT: $1" >&2; exit 1; }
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
# tag_of(arm, s): tr s1-s3 = a78 (C101Q), tr s4-s5 = a82 (N5Q); trp = a82 at every seed; trl / trpl / trl2 = this
# queue's flown ABI ($ABI: 83, or 82 under fallback (a))
tag_of()
{
	local a=$1 s=$2 abi=$ABI
	case $a in tr|trp) abi=$PARENT_ABI;; esac
	[ $a = tr ] && [ "$s" -le 3 ] && abi=78
	echo ${PFX}_a${abi}_${MID}_gt_${ARM}_mocap_${a}_full_s$s
}
# parent_of = the FLOWN argv source; pair_of = the pairing partner (probe / SAT); flags_of = the tokens added
parent_of() { case $1 in trl|trl2) echo tr;; trpl) echo trp;; esac; }
pair_of() { case $1 in trl) echo tr;; trpl) echo trp;; trl2) echo trl;; esac; }
alt_of() { case $1 in trl|trl2) echo off;; trpl) echo pi;; esac; }
flags_of() { case $1 in trl|trpl) echo "--track-input-range $RANGE";; trl2) echo "--track-input-range $RANGE --track-T-dist $TDIST";; esac; }
tdist_of() { case $1 in trl2) echo $TDIST;; *) echo loguniform;; esac; }
ttok_of() { case $1 in trl2) echo "$TRACK_TOKEN2";; *) echo "$TRACK_TOKEN";; esac; }
cid_of() { echo ${ARM}_mocap_$1_s$2; }
what_of()
{
	case $1 in
		trl) echo "TRL = TR + --track-input-range $RANGE: does a tracking-row ladder spanning the physical range cut the T=3.5 fails";;
		trpl) echo "TRPL = TRP + --track-input-range $RANGE: the same lever on the slow-integrator tracking controller";;
		trl2) echo "TRL2 = TRL + --track-T-dist $TDIST: does fast-period training coverage (lever 2) cut the T=3.5 fails beyond lever 1";;
	esac
}
count() { echo "$1" | grep -o -- "$2" | wc -l | tr -d ' '; }
ctrl_busy() { pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" >/dev/null; }
abi_now() { (cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "import ram_controller as c, wnn.control._accel as f; print(c.ABI_VERSION, f.EXPECTED_ABI)" 2>/dev/null); }
abi_ok() { [ "$(abi_now)" = "$ABI $ABI" ]; }
avail_gb() { $VENV/bin/python -c "import psutil; print(int(psutil.virtual_memory().available / 1024 ** 3))"; }
NEED_GB=10      # TR peak RSS 6.75 / 8.17 / 7.23 GB (C101Q), TRP 6.17 / 7.04 / 7.70 GB (C106Q END lines); the flag adds no cells
HOURS=1.25      # TR walls 77.3 / 71.8 / 63.8 min, TRP 80.5 / 62.8 / 63.1 min
# validate(argv) -> 'OK <seed> | steps .. | anchor .. | priv .. | <folds> <units> <u0> <u1> | val <n> <tail>
#   | HTL <hash WITHOUT track_input_range, track_T_dist + save paths> | CAL <calibration token> | TIR <spec|off> | TDIST <dist>
#   | TRACK <token> | tilt <deg> | HOLD-REF <zero|T|n/a> | ALT <off|pi|pole3> | PSK <ok|REFUSED> || SENSOR <token> MOCAP=<0|1>'
validate()
{
	(cd /tmp && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP:$D83 $VENV/bin/python -c "
import dataclasses as dc, hashlib, math, shlex, sys
from wnn.control import phased_ga as p
from wnn.control.pos_sensor_config import PRESETS
from wnn.control.evaluator import teacher_priv_token
from wnn.control.tracking import resolve_track_args
import cells as C
a = p.build_arg_parser().parse_args(shlex.split(sys.argv[1]))
resolve_track_args(a)
ec = p.episode_config_from_args(a); psk = 'ok'
p._resolve_ctbr(a, ec); p.resolve_block10_args(a); c = a._ctbr
def h(skip_a, skip_ec):
	rest = repr(sorted((k, repr(v)) for k, v in c.items())) + repr(sorted((k, repr(v)) for k, v in vars(a).items() if not k.startswith('_') and k not in skip_a))
	rest += repr([(f.name, repr(norm(f.name, getattr(ec, f.name)))) for f in dc.fields(ec) if f.name not in skip_ec])
	return hashlib.sha256(rest.encode()).hexdigest()[:16]
def norm(name, v):
	# lever 2 (ABI 83): the track's period distribution is TDIST's business, not the hash's
	return dc.replace(v, t_dist='loguniform') if name == 'track' and v is not None and hasattr(v, 't_dist') else v
htl = h(('save_stage_checkpoints', 'save_winner', 'track_input_range', 'track_T_dist'), ())
ps = ec.pos_sensor
assert ec.steps_per_episode == a.steps, (ec.steps_per_episode, a.steps)
assert ec.alt_integral == a.alt_integral, (ec.alt_integral, a.alt_integral)
hold = C.apply('all', ec)
href = 'n/a' if hold.track is None else ('zero' if hold.track.eval_period_s is None else '%g' % hold.track.eval_period_s)
print('OK', a.base_seed, '| steps', ec.steps_per_episode, 'dt', ec.dt, 'horizon %gs' % (ec.steps_per_episode * ec.dt), 'ar', a.action_repeat,
      '| anchor', a.anchor_mass, '| priv', teacher_priv_token(ec) or 'off', '|', a.num_eval_folds, len(a.test_seeds), a.test_seeds[0], a.test_seeds[-1],
      '| val', a.val_units, a.select_tail, '| HTL', htl, '| CAL', p.calibration_from_args(a).token(), '| TIR', a.track_input_range or 'off', '| TDIST', getattr(a, 'track_T_dist', 'loguniform'),
      '| TRACK', p.track_token(a, ec) or 'off', '| tilt %.1f' % math.degrees(ec.pos_max_tilt_rad), '| HOLD-REF', href,
      '| ALT', a.alt_integral, '| PSK', psk,
      '|| SENSOR', ps.token() if ps is not None else 'off', 'MOCAP=%d' % int(ps is not None and ps == PRESETS['mocap'] and ps.kwarg() == PRESETS['mocap'].kwarg()))" "$1" 2>&1 | tail -1)
}
# field(v, NAME) -> the value after '| NAME ' in a validate line
field() { echo "$1" | sed -E "s/.*\| $2 ([^ |]+).*/\1/"; }
head_of() { echo "${1%% | HTL *}"; }
common_checks()
{
	local who=$1 argv=$2
	echo "$argv" | grep -q -- "$UNITS" || abort "$who: the 35 TEST units changed"
	echo "$argv" | grep -q -- "$SENSOR" || abort "$who: the mocap sensor flags are missing"
	echo "$argv" | grep -qE -- "--obs-cascade-dhat|--yaw-trim-ff|--refine-fitness" && abort "$who: a model-free / refine rule is broken"
	for t in "--output-mode ctbr " "--action-repeat 10 " "--val-units 20 " "--select-tail p99" "--num-eval-folds 5 " "--memory-mode BINARY " "--translation " "--obs-vel-err-xy " "--obs-acc-ref-xy "; do
		echo "$argv " | grep -q -- "$t" || abort "$who: '$t' missing"
	done
}
# build(arm, s) -> sets ARGV, VAL_RUN, VAL_PARENT (arm sN from the FLOWN parent sN argv) or aborts. Returns 1 when the
# parent has no .out yet (DRY: pending; live: the caller SKIPs on a missing .done before calling).
build()
{
	local arm=$1 s=$2 par ptag flown old new ndel nadd v vp alt fl nf ttok td
	par=$(parent_of $arm); ptag=$(tag_of $par $s); alt=$(alt_of $arm); fl=$(flags_of $arm); ttok=$(ttok_of $arm); td=$(tdist_of $arm)
	nf=$(echo "$fl" | wc -w | tr -d ' ')
	[ -f $L/$ptag.out ] || return 1
	flown=$($VENV/bin/python $L/rebuild_argv.py $L/$ptag.out argv 2>/dev/null) || abort "$arm s$s: flown $par argv dedupe failed ($ptag)"
	echo "$flown " | grep -qE -- "--track-input-range|--track-T-dist" && abort "$arm s$s: the flown $par argv already carries a CTRL-107 flag"
	case $alt in
		off) echo "$flown " | grep -q -- "--alt-integral" && abort "$arm s$s: the flown TR argv carries --alt-integral";;
		pi) [ "$(count "$flown " "--alt-integral pi ")" = 1 ] || abort "$arm s$s: the flown TRP argv lacks '--alt-integral pi' exactly once";;
	esac
	[ "$(count "$flown " "--base-seed $((31337000 + s)) ")" = 1 ] || abort "$arm s$s: --base-seed $((31337000 + s)) not exactly once"
	old=${ptag#$PFX}; new=_a${ABI}_${MID}_gt_${ARM}_mocap_${arm}_full_s$s
	[ "$(count "$flown" "$old")" = 2 ] || abort "$arm s$s: expected the $par tag in exactly 2 save paths, got $(count "$flown" "$old")"
	ARGV="${flown//$old/$new} $fl"
	ndel=$(diff <(echo "$flown" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep -c '^<')
	nadd=$(diff <(echo "$flown" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep -c '^>')
	[ "$ndel" = 2 ] && [ "$nadd" = $((2 + nf)) ] || abort "$arm s$s: expected -2 +$((2 + nf)) tokens (2 save paths + '$fl'), got -$ndel +$nadd"
	common_checks "$arm s$s" "$ARGV"
	v=$(validate "$ARGV"); vp=$(validate "$flown"); VAL_RUN=$v; VAL_PARENT=$vp
	case "$v" in "OK $((31337000 + s)) | steps 2000 dt 0.001 horizon 2s ar 10 | anchor nominal | priv "*"| 5 35 99990101 99990135 | val 20 p99 | "*"| TIR $RANGE | TDIST $td | TRACK $ttok | tilt 40.0 | HOLD-REF zero | ALT $alt | PSK ok || SENSOR pos_sensor:"*" MOCAP=1") ;; *) abort "$arm s$s: mis-resolved: $v";; esac
	case "$vp" in "OK $((31337000 + s)) | steps 2000 dt 0.001 horizon 2s ar 10 | "*"| TIR off | TDIST loguniform | TRACK $TRACK_TOKEN | tilt 40.0 | HOLD-REF zero | ALT $alt | PSK ok || SENSOR pos_sensor:"*" MOCAP=1") ;; *) abort "$arm s$s: the flown $par argv mis-resolved: $vp";; esac
	[ "$(head_of "$v")" = "$(head_of "$vp")" ] && [ "$(field "$v" HTL)" = "$(field "$vp" HTL)" ] \
		|| abort "$arm s$s: resolves differently from the flown $par s$s beyond the CTRL-107 flags: '$v' vs '$vp'"
	[ "$(field "$v" CAL)" = "$(field "$vp" CAL),track:$RANGE_TOK" ] || abort "$arm s$s: calibration token '$(field "$v" CAL)' is not the parent's + ',track:$RANGE_TOK'"
	[ "${v##*|| }" = "${vp##*|| }" ] || abort "$arm s$s: the sensor resolves differently from the flown $par s$s"
}
score_track()
{
	local k=$1 cell=$2 out rc
	out=$(cd $C101 && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP RAYON_NUM_THREADS=2 nice -n 15 $VENV/bin/python track.py score $k --T $PERIODS --cell $cell 2>&1); rc=$?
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
fp_dump() { (cd $C101 && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP RAYON_NUM_THREADS=2 nice -n 15 $VENV/bin/python fail_probe.py dump $1 --T $2 --cell all 2>&1); }
probe()
{
	local k=$1 t=$2 vs=$3 out
	out=$(fp_dump $vs $t && fp_dump $k $t \
		&& cd $C101 && PYTHONPATH=$PP $VENV/bin/python fail_probe.py report $k --T $t --cell all --vs $vs 2>&1)
	echo "$(echo "$out" | grep -E '^==|WHEN|SPLIT|H1 |PAIRED|failprobe\]' | tr -s ' ' | tr '\n' ';' | cut -c1-1100)"
}
sat()
{
	(cd $CTL && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP RAYON_NUM_THREADS=2 nice -n 15 $VENV/bin/python sat_probe.py $1 --T $SAT_T --cell all 2>&1) \
		| grep -E '^\[satprobe\]|Error' | tail -1 | cut -c1-700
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
post_end_scores()
{
	local arm=$1 s=$2 k p tag t u
	k=$(cid_of $arm $s); p=$(cid_of $(pair_of $arm) $s); tag=$(tag_of $arm $s)
	score_lock
	log "C107Q TRACK $tag track all: $(score_track $k all)"
	log "C107Q TRACK $tag track nom: $(score_track $k nom)"
	log "C107Q ALLIN $tag (hold all-in 10 s + pos sensor $SPEC) $(allin_mocap $k 2)"
	for t in $PROBE_T; do log "C107Q PROBE $k all T=$t vs $p: $(probe $k $t $p)"; done
	log "C107Q SAT $k: $(sat $k)"
	log "C107Q SAT $p (pair partner): $(sat $p)"
	for u in $(hold_fail_units $k); do log "C107Q HOLDTRACE $k u$u: $(hold_trace $k $u)"; done
	score_unlock
}
# N5Q (ctrl106/queue_n5.sh) flies TR / TRP s4-s5 = this queue's s4-s5 parents: wait until its driver is gone, then
# require that its last arm ended 'N5Q DONE' (an ABORT / STOPPED N5Q needs Luiz, not this queue).
n5q_live() { [ -f /tmp/queue_n5.pid ] && kill -0 "$(cat /tmp/queue_n5.pid)" 2>/dev/null; }
n5q_done() { awk '/ N5Q armed \(pid /{d=0} / N5Q DONE /{d=1} / N5Q (ABORT|STOPPED)/{d=0} END{exit !d}' $RUNS; }
wait_n5q()
{
	local warned=0
	while n5q_live; do
		[ $warned = 1 ] || { log "C107Q WAIT N5Q: the n=5 driver (pid $(cat /tmp/queue_n5.pid)) is still flying TR/TRP s4-s5"; warned=1; }
		sleep 120
	done
	n5q_done || abort "N5Q ended without 'N5Q DONE' after its last arm (the s4/s5 parents need Luiz's call)"
	log "C107Q N5Q DONE seen"
}
# The ABI decision (TRL2 amendment): the C107I install waiter acts only after 'N5Q DONE'; never start under it.
c107i_live() { [ -f /tmp/c107i.pid ] && kill -0 "$(cat /tmp/c107i.pid)" 2>/dev/null; }
c107i_state() { awk '/ C107I: armed \(pid /{d="armed"} / C107I: DONE /{d="done"} / C107I: !! REFUSED/{d="refused"} END{print d}' $RUNS; }
cells_check()
{
	local e arm s x
	for e in $QUEUE; do
		arm=${e%%:*}; s=${e##*:}
		for x in $arm $(parent_of $arm); do
			(cd $D83 && PYTHONPATH=$PP $VENV/bin/python -c "import cells as C; assert C.wnn_tag('$(cid_of $x $s)') == '$(tag_of $x $s)', C.wnn_tag('$(cid_of $x $s)')") \
				|| abort "cells.py does not map $(cid_of $x $s) to $(tag_of $x $s)"
		done
	done
}
decide_abi()
{
	local warned=0 st
	while c107i_live; do
		[ $warned = 1 ] || { log "C107Q WAIT C107I: the ABI-83 install waiter (pid $(cat /tmp/c107i.pid)) is alive — not starting under it"; warned=1; }
		sleep 60
	done
	st=$(c107i_state)
	case "$st" in
		done) ABI=83;;
		refused)
			ABI=82
			QUEUE=$(echo $QUEUE | tr ' ' '\n' | grep -v '^trl2:' | tr '\n' ' ' | sed 's/ $//')
			log "C107Q TRL2 SKIPPED: C107I refused the ABI-83 install — FALLBACK (a): TRL / TRPL fly on ABI 82 (lever-1 prereg as frozen), the trl2 entries are dropped; queue [$QUEUE]";;
		*) abort "C107I outcome unknown ('$st': no live waiter, no 'C107I: DONE' / '!! REFUSED') — a human decides the ABI";;
	esac
	echo $ABI > $ABI_FLOWN
	abi_ok || abort "C107I said '$st' but ram_controller / facade is '$(abi_now)', not ABI $ABI"
	cells_check
	log "C107Q ABI $ABI (C107I $st); queue [$QUEUE]; cells.py tags re-checked"
}
# The FLAG-OFF determinism gate: the pre-CTRL-107 tree ($GATE_BASE) vs this tree twice, TR s1 base. On ABI 82 the same
# wheel; on ABI 83 (TRL2 amendment) the OLD leg runs the pre-CTRL-107 tree on the ABI-82 wheel (unpacked at $U82,
# shadowing the installed 83 via PYTHONPATH) and NEW1 / NEW2 this tree on 83: lever 1 + lever 2 flag-off together.
flagoff_gate()
{
	local old_pp=$GATE_OLD/src
	if [ "$ABI" = 83 ]; then
		rm -rf $U82 && mkdir -p $U82 && (cd $U82 && unzip -q $W82) || abort "gate: cannot unpack the ABI-82 wheel $W82"
		[ "$(cd /tmp && PYTHONPATH=$U82 $VENV/bin/python -c 'import ram_controller as c; print(c.ABI_VERSION)')" = 82 ] || abort "gate: $U82 is not ABI 82"
		old_pp=$U82:$GATE_OLD/src
	fi
	if grep -q '^\[gate\] PASS' $GATE.compare.log 2>/dev/null && [ "$(cat $GATE.head 2>/dev/null)" = "$(git -C $ROOT rev-parse HEAD:src/wnn/control) $ABI" ]; then
		log "C107Q GATE already PASS for this src/wnn/control tree ($GATE.compare.log)"; return 0
	fi
	[ -d $GATE_OLD/src/wnn/control ] || git -C $ROOT worktree add -q --detach $GATE_OLD $GATE_BASE || abort "gate: cannot create the $GATE_BASE worktree at $GATE_OLD"
	[ "$(git -C $GATE_OLD rev-parse HEAD)" = "$(git -C $ROOT rev-parse $GATE_BASE)" ] || abort "gate: $GATE_OLD is not at $GATE_BASE"
	while ctrl_busy; do sleep 30; done
	rm -rf $GATE; mkdir -p $GATE
	log "C107Q GATE start: flag-off determinism, $GATE_BASE tree (ABI 82) vs HEAD tree x2 on ABI $ABI, TR s1 base"
	scripts/ctrl_determinism_gate.sh fly $GATE/old $old_pp $TRS1 > $GATE.old.log 2>&1 || abort "gate: old leg failed ($GATE.old.log)"
	scripts/ctrl_determinism_gate.sh fly $GATE/new1 $ROOT/src $TRS1 > $GATE.new1.log 2>&1 || abort "gate: new1 leg failed ($GATE.new1.log)"
	scripts/ctrl_determinism_gate.sh fly $GATE/new2 $ROOT/src $TRS1 > $GATE.new2.log 2>&1 || abort "gate: new2 leg failed ($GATE.new2.log)"
	scripts/ctrl_determinism_gate.sh compare $GATE/new1 $GATE/new2 $GATE/old > $GATE.compare.log 2>&1 || abort "gate: FLAG-OFF DETERMINISM FAILED ($GATE.compare.log)"
	echo "$(git -C $ROOT rev-parse HEAD:src/wnn/control) $ABI" > $GATE.head
	log "C107Q GATE PASS: flag-off identical to $GATE_BASE ($(grep -c 'fingerprints identical' $GATE.compare.log) fingerprint compares, $GATE.compare.log)"
}
# --- preflight --- (DRY: the git, FROZEN and ABI checks only warn)
gitchk() { [ "$DRY" = 1 ] && { echo "DRY WARN (would abort a live run): $1"; return 0; }; abort "$1"; }
git -C $ROOT ls-files --error-unmatch $PREREG >/dev/null 2>&1 || gitchk "prereg $PREREG is not committed"
git -C $ROOT diff --quiet HEAD -- $PREREG || gitchk "prereg has uncommitted edits"
grep -q '^\*\*Status: FROZEN' $ROOT/$PREREG || gitchk "prereg $PREREG is not FROZEN"
grep -qF -- "--track-input-range $RANGE" $ROOT/$PREREG || abort "prereg $PREREG does not name '--track-input-range $RANGE' (the spec this driver flies)"
git -C $ROOT ls-files --error-unmatch logs/controller/ctrl107/queue_trl.sh >/dev/null 2>&1 || gitchk "this driver is not committed"
git -C $ROOT diff --quiet HEAD -- src/wnn/control logs/controller/ctrl101/track.py logs/controller/ctrl101/fail_probe.py logs/controller/ctrl101/trace_probe.py logs/controller/ctrl107 logs/controller/ctrl103/hold_trace.py logs/controller/ctrl83/cells.py logs/controller/ctrl83/allin.py logs/controller/ctrl83/allin_pos.py logs/controller/ctrl83/score_cell.py logs/controller/ctrl48/rebuild_argv.py scripts/ctrl_determinism_gate.sh scripts/ctrl_determinism_gate.py \
	|| gitchk "src/wnn/control, the driver or the scorers have uncommitted edits"
case "$(abi_now)" in "82 82"|"83 83") ;; *) gitchk "ram_controller / facade is '$(abi_now)', neither '82 82' (pre-install) nor '83 83'";; esac
grep -qF -- "--track-T-dist $TDIST" $ROOT/$PREREG || abort "prereg $PREREG does not name '--track-T-dist $TDIST' (the TRL2 arm this driver flies)"
git -C $ROOT rev-parse -q --verify "$GATE_BASE^{commit}" >/dev/null || abort "gate base $GATE_BASE is not a commit"
git -C $ROOT ls-tree -r --name-only $GATE_BASE -- src/wnn/control/track_input_range.py | grep -q . && abort "gate base $GATE_BASE already has track_input_range.py (not pre-CTRL-107)"
[ -f $TRS1 ] || abort "the gate base $TRS1 is missing"
(cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "
from wnn.control.pos_sensor_config import PRESETS
assert PRESETS['mocap'].kwarg() == [0.001, 0.01, 0.001, 0.01, 10.0, 100.0, 100.0, 0.0, 0.0, 0.0, 0.07], PRESETS['mocap'].kwarg()") || abort "PRESETS['mocap'] is not the CTRL-100 sensor"
PTAG=$(cd $D83 && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP $VENV/bin/python -c "import cells as C; print(C.pos_sensor_tag())" 2>/dev/null)
case "$PTAG" in "+pos-mocap-"????????) ;; *) abort "cells.pos_sensor_tag() for $SPEC is '$PTAG'";; esac
grep -q 'SPLIT launch' $C101/fail_probe.py || abort "fail_probe.py has no SPLIT line"
[ -f $C103/hold_trace.py ] || abort "ctrl103/hold_trace.py missing"
[ -f $CTL/sat_probe.py ] || abort "ctrl107/sat_probe.py missing"
[ "$DRY" = 1 ] || rm -f $ABI_FLOWN   # cells.py: absent = 83 (the plan); decide_abi() writes the flown ABI
N=0; EST=0; PEND=""
for e in $QUEUE; do
	arm=${e%%:*}; s=${e##*:}
	case "$arm" in trl|trpl|trl2) ;; *) abort "bad arm $arm (trl | trpl | trl2)";; esac
	case "$s" in 1|2|3|4|5) ;; *) abort "bad seed $s (1-5: the seeds TR and TRP fly)";; esac
	for x in $arm $(parent_of $arm); do
		(cd $D83 && PYTHONPATH=$PP $VENV/bin/python -c "import cells as C; assert C.wnn_tag('$(cid_of $x $s)') == '$(tag_of $x $s)', C.wnn_tag('$(cid_of $x $s)')") \
			|| abort "cells.py does not map $(cid_of $x $s) to $(tag_of $x $s)"
	done
	tag=$(tag_of $arm $s)
	[ -f $L/$tag.done ] && continue
	[ -e $L/$tag.out ] && [ "$DRY" != 1 ] && abort "$tag.out already exists"
	N=$((N + 1)); EST=$(awk -v a=$EST -v b=$HOURS 'BEGIN{printf "%.2f", a + b}')
	if [ "$DRY" = 1 ]; then
		ptag=$(tag_of $(parent_of $arm) $s)
		if build $arm $s; then
			[ -f $L/$ptag.done ] && st="parent DONE" || st="parent FLYING (.out present, not done: validated on its [argv]; re-checked LIVE)"
			[ -f $D83/data/$(cid_of $(parent_of $arm) $s)__all${PTAG}__10s.json ] && hc="hold cache present" || hc="hold cache NOT YET (N5Q scores it)"
			echo "DRY $tag  ~$HOURS h  [$st; partner $hc]"; echo "    run   : $VAL_RUN"; echo "    parent: $VAL_PARENT"
		else
			PEND="$PEND $arm:$s"
			echo "DRY $tag  ~$HOURS h  [parent $ptag not started yet (N5Q): built + validated LIVE from its .out]"
		fi
	fi
done
if [ "$DRY" = 1 ]; then
	build trl 1; echo "DRY argv TRL s1:"; echo "    $ARGV"
	build trpl 1; echo "DRY argv TRPL s1:"; echo "    $ARGV"
	case " $QUEUE " in *" trl2:"*) build trl2 1; echo "DRY argv TRL2 s1:"; echo "    $ARGV";; esac
	c107i_live && echo "DRY C107I: waiter pid $(cat /tmp/c107i.pid) alive -> a live arm would WAIT for its outcome" || echo "DRY C107I: last state '$(c107i_state)' (done -> ABI 83; refused -> fallback (a) on 82; else ABORT)"
	n5q_live && echo "DRY N5Q: driver pid $(cat /tmp/queue_n5.pid) alive -> a live arm would WAIT for 'N5Q DONE'" || { n5q_done && echo "DRY N5Q: DONE seen" || echo "DRY N5Q: not live and no 'N5Q DONE' after its last arm -> a live arm would ABORT"; }
	echo "DRY GATE: would fly scripts/ctrl_determinism_gate.sh old=$GATE_BASE ($GATE_OLD/src) new1/new2=$ROOT/src on $(basename $TRS1), then compare (~5 min, needs the box idle)"
	echo "DRY ABI installed: '$(abi_now)' (live: '82 82' or '83 83' at arm time; the flown ABI = C107I's outcome)"
	echo "DRY OK (C107Q): $N runs queued, ~$EST h of training + ~30 min scoring per run (background); parents pending:${PEND:- none}; cache tag $PTAG; avail now $(avail_gb) GB (need $NEED_GB)"
	exit 0
fi
LOCK=/tmp/queue_trl.pid
[ -f $LOCK ] && kill -0 "$(cat $LOCK)" 2>/dev/null && abort "another C107Q driver is running"
for o in queue_track queue_tri queue_trp; do
	[ -f /tmp/$o.pid ] && kill -0 "$(cat /tmp/$o.pid)" 2>/dev/null && abort "the $o driver is still running (one controller run at a time)"
done
echo $$ > $LOCK
log "C107Q armed (pid $$, ctrl107/queue_trl.sh): CTRL-107 lever 1 + TRL2 (--track-input-range $RANGE; --track-T-dist $TDIST; prereg $PREREG) = $N runs, queue [$QUEUE], ABI 83 planned, cache tag $PTAG, ~$EST h of training; waits for 'N5Q DONE', then the C107I outcome, then the flag-off gate"
wait_n5q
decide_abi
flagoff_gate
log "C107Q START queue [$QUEUE]"
for e in $QUEUE; do
	arm=${e%%:*}; s=${e##*:}
	tag=$(tag_of $arm $s); ptag=$(tag_of $(parent_of $arm) $s)
	[ -f $L/$tag.done ] && continue
	[ -e $CTL/stop ] && { wait; rm -f $LOCK; log "C107Q STOPPED before $tag (stop); queue [$QUEUE]"; exit 0; }
	for st in $CTL/stop_after_s*; do [ -e "$st" ] || continue; n=${st##*_s}; [ "$s" -gt "$n" ] && { wait; rm -f $LOCK; log "C107Q STOPPED after seed s$n (stop file); queue [$QUEUE]"; exit 0; }; done
	if [ ! -f $L/$ptag.done ]; then
		log "C107Q SKIP $tag: its parent $ptag did not end rc=0"
		continue
	fi
	git diff --quiet HEAD -- src/wnn/control || abort "src/wnn/control changed under the queue (before $tag)"
	build $arm $s || abort "$arm s$s: parent .out vanished"
	while ctrl_busy; do sleep 30; done
	warned=0
	while [ "$(avail_gb)" -lt "$NEED_GB" ]; do
		[ $warned = 1 ] || { log "C107Q WAIT-MEM $tag: available $(avail_gb) GB < $NEED_GB GB; the controller yields to the IDS worker"; warned=1; }
		sleep 300
	done
	abi_ok || abort "not ABI $ABI (before $tag)"
	log "START $tag [C107Q $(what_of $arm)] (ABI $ABI, seed $((31337000 + s)), 35 units, VAL figure T=$VAL_T, ~$HOURS h, avail $(avail_gb) GB; recipe = flown $ptag + '$(flags_of $arm)')"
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
log "C107Q DONE queue [$QUEUE]"
