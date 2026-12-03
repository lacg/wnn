#!/bin/bash
# CTRL-106 (prereg docs/ctrl106_tr_alt_integral_pi_prereg.md): TRP = TR + --alt-integral pi (Luiz approved the arm
# 03/12/2026 ~02:10 EST). Cloned from ctrl103/queue_tri.sh (CTRL-103 TRI = TR + pole3).
#
#   DRY RUN NEEDS EXACTLY:  C106Q_DRY=1 logs/controller/ctrl106/queue_trp.sh
#   (any other value, or the CTRL-103 variable C103Q_DRY, is NOT a dry run: without C106Q_DRY=1 this script
#   arms the queue and trains, provided the preflight passes.)
#   C106Q_CODE=<a worktree> (DRY ONLY) validates that tree's src + cells.py against ROOT's flown runs and caches;
#   a live start refuses C106Q_CODE != ROOT.
#
#   TRP = the FLOWN a78 l2bnmp_mocap_tr_full_sN argv (deduped by ctrl48/rebuild_argv.py) with the two save paths renamed
#         _a78_..._mocap_tr_full_sN -> _a81_..._mocap_trp_full_sN, + '--alt-integral pi' (ONE new token pair).
#         Paired by seed with TR sN (the a78 runs; ABI 81 is flag-off identical to 80 by the C103H gate, 80 to 79/78 by
#         the C103 gate -> prereg §Lineage). Secondary: TRI sN (the a80 pole3 runs) — the driver also checks that TRP
#         resolves like the flown TRI sN beyond alt_integral + the save paths (same recipe, only the mode differs).
#   The resolved config must equal the flown TR sN's apart from alt_integral + the save paths (resolver hash), the
#   tracking provenance must be TR's (rows:ev+ar), the mocap sensor must equal pos_sensor_config.PRESETS["mocap"].
# Order: s1, s2, s3 (one run at a time, nice 5, idle-gated, yields to the IDS worker: waits for >= NEED_GB available).
# Refuses a live start unless the prereg status line reads '**Status: FROZEN', the prereg + driver + scorers are
# committed and clean, and ram_controller + the facade both report ABI $ABI.
# Stop before the next run: touch logs/controller/ctrl106/stop. Stop once seed N is done: stop_after_s<N>.
# 'C106Q' lines in ctrl48/runs.log; ends 'C106Q DONE'; abort 'C106Q ABORT: why'.
# Scoring (background, nice 15, serialized by /tmp/c101q_score.lock = the CTRL-101/103 lock, ALLIN_POS_SENSOR=mocap):
#   at arm: the rival pi rows mpcofA / pid / lqi / mpcofB on the tracking all-in + nominal, T in {15, 5.5, 3.5}
#           -> 'C106Q BASELINE' (report-only context); the TR sN / TRI sN crash-time SPLIT from their cached dumps.
#   after each END rc=0: TRP sN tracking all-in + nominal -> 'C106Q TRACK'; the 10 s HOLD all-in under mocap ->
#           'C106Q ALLIN'; the TRP sN fail-probe dumps + reports vs TR sN and vs TRI sN -> 'C106Q PROBE'; on any hold
#           fail, ctrl103/hold_trace.py on the (up to 3) units carrying them -> 'C106Q HOLDTRACE'.
ROOT=/Users/lacg/wnn
CODE=${C106Q_CODE:-$ROOT}
cd $ROOT || exit 1
SAVE=logs/controller/ctrl48
L=$SAVE
RUNS=$L/runs.log
VENV=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv
ABI=81
QUEUE=${C106Q_QUEUE:-trp:1 trp:2 trp:3}
DRY=${C106Q_DRY:-0}
CTL=$ROOT/logs/controller/ctrl106
C103=$ROOT/logs/controller/ctrl103
C101=$ROOT/logs/controller/ctrl101
D83=$ROOT/logs/controller/ctrl83
PREREG=docs/ctrl106_tr_alt_integral_pi_prereg.md
UNITS="--test-seeds $(seq -f %.0f 99990101 99990135 | tr "\n" " ")"
SENSOR="--pos-sensor-noise 0.001 0.01 --alt-sensor-noise 0.001 0.01 --pos-sensor-delay 10 --pos-sensor-rate 100 --alt-sensor-rate 100 --pos-sensor-drop 0.07"
SPEC=mocap
PFX=C-S2-d_wposx2
MID=rf_c200_dc_biasin_ms01_P_both_L1_yld
ARM=l2bnmp
AI=pi
NEW_FLAGS="--alt-integral $AI"
VAL_T=5.5
TRACK_TOKEN="track:fig8:T[3.5,20],hold=0.25,ramp=0.25/1s,rot,lead=0.15s,tilt=40,crash=1m,eval=$VAL_T+rows:ev+ar"
PERIODS=15,5.5,3.5
PROBE_T="15 5.5"
PP=$CODE/src
CODE83=$CODE/logs/controller/ctrl83
log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
abort() { [ "$DRY" = 1 ] || log "C106Q ABORT: $1"; echo "C106Q ABORT: $1" >&2; exit 1; }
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
tag_of() { echo ${PFX}_a${ABI}_${MID}_gt_${ARM}_mocap_trp_full_s$1; }
tr_of() { echo ${PFX}_a78_${MID}_gt_${ARM}_mocap_tr_full_s$1; }
tri_of() { echo ${PFX}_a80_${MID}_gt_${ARM}_mocap_tri_full_s$1; }
cid_of() { echo ${ARM}_mocap_trp_s$1; }
trcid_of() { echo ${ARM}_mocap_tr_s$1; }
tricid_of() { echo ${ARM}_mocap_tri_s$1; }
count() { echo "$1" | grep -o -- "$2" | wc -l | tr -d ' '; }
ctrl_busy() { pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" >/dev/null; }
abi_now() { (cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "import ram_controller as c, wnn.control._accel as f; print(c.ABI_VERSION, f.EXPECTED_ABI)" 2>/dev/null); }
abi_ok() { [ "$(abi_now)" = "$ABI $ABI" ]; }
avail_gb() { $VENV/bin/python -c "import psutil; print(int(psutil.virtual_memory().available / 1024 ** 3))"; }
NEED_GB=13      # TRI peak RSS 12.06 / 8.54 / 9.05 GB, TR 6.75 / 8.17 / 7.23 GB (C103Q / C101Q END lines)
HOURS=1.25      # TR walls 77.3 / 71.8 / 63.8 min, TRI 73.5 / 49.1 / 58.9 min (prereg §Compute)
# validate(argv) -> 'OK <seed> | steps .. | anchor .. | priv .. | <folds> <units> <u0> <u1> | val <n> <tail>
#   | <resolver hash WITHOUT alt_integral + the save paths> | TRACK <token> | tilt <deg> | HOLD-REF <zero|T>
#   | ALT <off|pi|pole3> | PSK <ok|REFUSED: why> || SENSOR <token> MOCAP=<0|1>'
#   PSK = EpisodeConfig.pos_sensor_kwargs(), the call every Python host makes before a sensor-fed rollout: ok on ABI >= 80.
validate()
{
	(cd /tmp && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP:$CODE83 $VENV/bin/python -c "
import dataclasses as dc, hashlib, math, shlex, sys
from wnn.control import phased_ga as p
from wnn.control.pos_sensor_config import PRESETS
from wnn.control.evaluator import teacher_priv_token
import cells as C
a = p.build_arg_parser().parse_args(shlex.split(sys.argv[1]))
try:
	ec = p.episode_config_from_args(a); psk = 'ok'
except SystemExit as e:
	# ABI <= 79 refused the integrator with the sensor. Resolve the rest with it off so every OTHER key is still checked.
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
assert ec.alt_integral == a.alt_integral, (ec.alt_integral, a.alt_integral)
hold = C.apply('all', ec)
href = 'n/a' if hold.track is None else ('zero' if hold.track.eval_period_s is None else '%g' % hold.track.eval_period_s)
print('OK', a.base_seed, '| steps', ec.steps_per_episode, 'dt', ec.dt, 'horizon %gs' % (ec.steps_per_episode * ec.dt), 'ar', a.action_repeat,
      '| anchor', a.anchor_mass, '| priv', teacher_priv_token(ec) or 'off', '|', a.num_eval_folds, len(a.test_seeds), a.test_seeds[0], a.test_seeds[-1],
      '| val', a.val_units, a.select_tail, '|', hashlib.sha256(rest.encode()).hexdigest()[:16],
      '| TRACK', p.track_token(a, ec) or 'off', '| tilt %.1f' % math.degrees(ec.pos_max_tilt_rad), '| HOLD-REF', href,
      '| ALT', a.alt_integral, '| PSK', psk,
      '|| SENSOR', ps.token() if ps is not None else 'off', 'MOCAP=%d' % int(ps is not None and ps == PRESETS['mocap'] and ps.kwarg() == PRESETS['mocap'].kwarg()))" "$1" 2>&1 | tail -1)
}
# build(s) -> sets ARGV, VAL_RUN, VAL_TR, VAL_TRI or aborts. BLOCKED=1 when the integrator is refused with the sensor.
BLOCKED=0
build()
{
	local s=$1 f fi flown flown_i old new ndel nadd v vf vi head_v head_f head_i
	f=$(tr_of $s); fi=$(tri_of $s)
	[ -f $L/$f.done ] || abort "trp s$s: the flown TR $f has not finished"
	[ -f $L/$fi.done ] || abort "trp s$s: the flown TRI $fi (the secondary partner) has not finished"
	flown=$($VENV/bin/python $L/rebuild_argv.py $L/$f.out argv 2>/dev/null) || abort "trp s$s: flown TR argv dedupe failed"
	flown_i=$($VENV/bin/python $L/rebuild_argv.py $L/$fi.out argv 2>/dev/null) || abort "trp s$s: flown TRI argv dedupe failed"
	echo "$flown" | grep -q -- "$SENSOR" || abort "trp s$s: the flown TR argv lacks the mocap sensor flags"
	echo "$flown " | grep -q -- "--alt-integral" && abort "trp s$s: the flown TR argv already carries --alt-integral"
	echo "$flown_i " | grep -q -- "--alt-integral pole3 " || abort "trp s$s: the flown TRI argv does not carry '--alt-integral pole3'"
	echo "$flown " | grep -q -- "--obs-acc-ref-xy " || abort "trp s$s: the flown argv is not TR (no --obs-acc-ref-xy)"
	[ "$(count "$flown " "--base-seed $((31337000 + s)) ")" = 1 ] || abort "trp s$s: --base-seed $((31337000 + s)) not exactly once"
	[ "$(count "$flown " "--steps 2000 ")" = 1 ] || abort "trp s$s: '--steps 2000' not exactly once (h2)"
	old=_a78_${MID}_gt_${ARM}_mocap_tr_full_s$s; new=_a${ABI}_${MID}_gt_${ARM}_mocap_trp_full_s$s
	[ "$(count "$flown" "$old")" = 2 ] || abort "trp s$s: expected the flown TR tag in exactly 2 save paths, got $(count "$flown" "$old")"
	ARGV="${flown//$old/$new} $NEW_FLAGS"
	ndel=$(diff <(echo "$flown" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep -c '^<')
	nadd=$(diff <(echo "$flown" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep -c '^>')
	[ "$ndel" = 2 ] && [ "$nadd" = 4 ] || abort "trp s$s: expected -2 +4 tokens (2 save paths + '$NEW_FLAGS'), got -$ndel +$nadd"
	echo "$ARGV" | grep -q -- "$UNITS" || abort "trp s$s: the 35 TEST units changed"
	echo "$ARGV" | grep -qE -- "--obs-cascade-dhat|--yaw-trim-ff|--refine-fitness" && abort "trp s$s: a model-free / refine rule is broken"
	for t in "--output-mode ctbr " "--action-repeat 10 " "--val-units 20 " "--select-tail p99" "--num-eval-folds 5 " "--memory-mode BINARY " "--translation "; do
		echo "$ARGV " | grep -q -- "$t" || abort "trp s$s: '$t' missing"
	done
	v=$(validate "$ARGV"); vf=$(validate "$flown"); vi=$(validate "$flown_i"); VAL_RUN=$v; VAL_TR=$vf; VAL_TRI=$vi
	case "$v" in "OK $((31337000 + s)) | steps 2000 dt 0.001 horizon 2s ar 10 | anchor nominal | priv "*"| 5 35 99990101 99990135 | val 20 p99 | "*"| TRACK $TRACK_TOKEN | tilt 40.0 | HOLD-REF zero | ALT $AI | PSK "*"|| SENSOR pos_sensor:"*" MOCAP=1") ;; *) abort "trp s$s: mis-resolved: $v";; esac
	case "$vf" in "OK $((31337000 + s)) | steps 2000 dt 0.001 horizon 2s ar 10 | "*"| TRACK $TRACK_TOKEN | tilt 40.0 | HOLD-REF zero | ALT off | PSK ok || SENSOR pos_sensor:"*" MOCAP=1") ;; *) abort "trp s$s: the flown TR argv mis-resolved: $vf";; esac
	case "$vi" in "OK $((31337000 + s)) | steps 2000 dt 0.001 horizon 2s ar 10 | "*"| TRACK $TRACK_TOKEN | tilt 40.0 | HOLD-REF zero | ALT pole3 | PSK ok || SENSOR pos_sensor:"*" MOCAP=1") ;; *) abort "trp s$s: the flown TRI argv mis-resolved: $vi";; esac
	head_v=${v%% | ALT *}; head_f=${vf%% | ALT *}; head_i=${vi%% | ALT *}
	[ "$head_v" = "$head_f" ] || abort "trp s$s: resolves differently from the flown TR $f beyond alt_integral: '$head_v' vs '$head_f'"
	[ "$head_v" = "$head_i" ] || abort "trp s$s: resolves differently from the flown TRI $fi beyond alt_integral: '$head_v' vs '$head_i'"
	[ "${v##*|| }" = "${vf##*|| }" ] || abort "trp s$s: the sensor resolves differently from the flown TR"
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
# probe(k, T, vs) -> the fail-probe dump (all cell, cached) + its report (WHEN / SPLIT / H1 z split / PAIRED), one line
probe()
{
	local k=$1 t=$2 vs=$3 out
	out=$(cd $C101 && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP RAYON_NUM_THREADS=2 nice -n 15 $VENV/bin/python fail_probe.py dump $k --T $t --cell all 2>&1 \
		&& cd $C101 && PYTHONPATH=$PP $VENV/bin/python fail_probe.py report $k --T $t --cell all ${vs:+--vs $vs} 2>&1)
	echo "$(echo "$out" | grep -E '^==|WHEN|SPLIT|H1 |PAIRED|failprobe\]' | tr -s ' ' | tr '\n' ';' | cut -c1-1100)"
}
# report_only(k, T, vs) -> the report of a CACHED dump (no scoring)
report_only()
{
	local k=$1 t=$2 vs=$3
	(cd $C101 && PYTHONPATH=$PP $VENV/bin/python fail_probe.py report $k --T $t --cell all ${vs:+--vs $vs} 2>&1) | grep -E '^==|SPLIT|PAIRED' | tr -s ' ' | tr '\n' ';' | cut -c1-600
}
# hold_fail_units(k) -> the units carrying hold all-in fails, most first, at most 3 (from the cached npz, col 4 = fails)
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
baseline_scores()
{
	score_lock
	local c k s t
	for c in all nom; do
		for k in mpcofA pid lqi mpcofB; do log "C106Q BASELINE $k +ai-$AI track $c: $(score_track $k $c $AI)"; done
	done
	for s in 1 2 3; do for t in $PROBE_T; do
		log "C106Q SPLIT $(trcid_of $s) all T=$t: $(report_only $(trcid_of $s) $t)"
		log "C106Q SPLIT $(tricid_of $s) all T=$t: $(report_only $(tricid_of $s) $t $(trcid_of $s))"
	done; done
	score_unlock
}
post_end_scores()
{
	local s=$1 k tag t u
	k=$(cid_of $s); tag=$(tag_of $s)
	score_lock
	log "C106Q TRACK $tag track all: $(score_track $k all)"
	log "C106Q TRACK $tag track nom: $(score_track $k nom)"
	log "C106Q ALLIN $tag (hold all-in 10 s + pos sensor $SPEC) $(allin_mocap $k 2)"
	for t in $PROBE_T; do
		log "C106Q PROBE $k all T=$t vs TR: $(probe $k $t $(trcid_of $s))"
		log "C106Q PROBE $k all T=$t vs TRI: $(report_only $k $t $(tricid_of $s))"
	done
	for u in $(hold_fail_units $k); do log "C106Q HOLDTRACE $k u$u: $(hold_trace $k $u)"; done
	score_unlock
}
# --- preflight --- (DRY: the git, FROZEN and ABI checks only warn)
gitchk() { [ "$DRY" = 1 ] && { echo "DRY WARN (would abort a live run): $1"; return 0; }; abort "$1"; }
[ "$CODE" = "$ROOT" ] || gitchk "C106Q_CODE=$CODE is not ROOT (DRY-only override)"
git -C $CODE ls-files --error-unmatch $PREREG >/dev/null 2>&1 || gitchk "prereg $PREREG is not committed"
git -C $CODE diff --quiet HEAD -- $PREREG || gitchk "prereg has uncommitted edits"
grep -q '^\*\*Status: FROZEN' $CODE/$PREREG || gitchk "prereg $PREREG is not FROZEN (Luiz's word; the status line must read '**Status: FROZEN')"
git -C $CODE diff --quiet HEAD -- src/wnn/control logs/controller/ctrl101/track.py logs/controller/ctrl101/fail_probe.py logs/controller/ctrl106/queue_trp.sh logs/controller/ctrl103/hold_trace.py logs/controller/ctrl83/cells.py logs/controller/ctrl83/allin.py logs/controller/ctrl83/allin_pos.py logs/controller/ctrl83/score_cell.py \
	|| gitchk "src/wnn/control, the driver or the scorers have uncommitted edits"
abi_ok || gitchk "ram_controller / facade is '$(abi_now)', not ABI $ABI (prereg §Lineage)"
(cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "
from wnn.control.pos_sensor_config import PRESETS
assert PRESETS['mocap'].kwarg() == [0.001, 0.01, 0.001, 0.01, 10.0, 100.0, 100.0, 0.0, 0.0, 0.0, 0.07], PRESETS['mocap'].kwarg()") || abort "PRESETS['mocap'] is not the CTRL-100 sensor"
PTAG=$(cd $CODE83 && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP $VENV/bin/python -c "import cells as C; print(C.pos_sensor_tag())" 2>/dev/null)
case "$PTAG" in "+pos-mocap-"????????) ;; *) abort "cells.pos_sensor_tag() for $SPEC is '$PTAG'";; esac
(cd $CODE/logs/controller/ctrl101 && $VENV/bin/python track.py --help 2>/dev/null | grep -q -- "--alt-integral") || abort "track.py has no --alt-integral (the rival pi rows)"
grep -q 'SPLIT launch' $CODE/logs/controller/ctrl101/fail_probe.py || abort "fail_probe.py has no SPLIT line (the crash-time split, prereg §M)"
[ -f $C103/hold_trace.py ] || abort "ctrl103/hold_trace.py missing"
N=0; EST=0
for e in $QUEUE; do
	arm=${e%%:*}; s=${e##*:}
	[ "$arm" = trp ] || abort "bad arm $arm (trp)"
	case "$s" in 1|2|3) ;; *) abort "bad seed $s (TR / TRI flew s1-s3 only; an unpaired seed is refused)";; esac
	for c in $(trcid_of $s) $(tricid_of $s); do
		for x in "${c}__track_all${PTAG}_fig8_T15" "${c}__track_all${PTAG}_fig8_T5.5" "${c}__track_all${PTAG}_fig8_T3.5" "${c}__track_nom${PTAG}_fig8_T15"; do
			[ -f $C101/data/$x.json ] || abort "the paired $c has no tracking cache $x"
		done
		[ -f $D83/data/${c}__all${PTAG}__10s.json ] || abort "the paired $c has no hold all-in 10 s $SPEC cache"
		for t in $PROBE_T; do [ -f $C101/data/failprobe/${c}__all_T$t.json ] || abort "the paired $c has no fail-probe dump all T=$t"; done
	done
	[ -f $D83/data/${ARM}_mocap_s${s}__all${PTAG}__10s.json ] || abort "the hover base ${ARM}_mocap_s$s has no hold all-in 10 s $SPEC cache"
	(cd $CODE83 && PYTHONPATH=$PP $VENV/bin/python -c "import cells as C; assert C.wnn_tag('$(cid_of $s)') == '$(tag_of $s)', C.wnn_tag('$(cid_of $s)')") || abort "cells.py does not map $(cid_of $s) to $(tag_of $s)"
	tag=$(tag_of $s)
	[ -f $L/$tag.done ] && continue
	[ -e $L/$tag.out ] && [ "$DRY" != 1 ] && abort "$tag.out already exists"
	build $s; N=$((N + 1)); EST=$(awk -v a=$EST -v b=$HOURS 'BEGIN{printf "%.2f", a + b}')
	[ "$DRY" = 1 ] && { echo "DRY $tag  ~$HOURS h"; echo "    TRP: $VAL_RUN"; echo "    TR : $VAL_TR"; echo "    TRI: $VAL_TRI"; }
done
if [ "$DRY" = 1 ]; then
	build 1; TRV=$ARGV
	echo "DRY argv TRP s1:"; echo "    $TRV"
	echo "DRY ABI installed: '$(abi_now)' (live needs '$ABI $ABI'); code root $CODE"
	if [ "$BLOCKED" = 1 ]; then
		echo "DRY BLOCKED (C106Q): $N runs validated against the flown TR sN + TRI sN, ~$EST h of training;"
		echo "    but EpisodeConfig.pos_sensor_kwargs() REFUSES alt_integral with the mocap sensor on this tree. avail now $(avail_gb) GB"
	else
		echo "DRY OK (C106Q): $N runs validated against the flown TR sN (hash equal beyond alt_integral + save paths) and TRI sN (equal beyond alt_integral), ~$EST h of training; caches present (tag $PTAG); avail now $(avail_gb) GB (need $NEED_GB)"
	fi
	exit 0
fi
[ "$BLOCKED" = 1 ] && abort "the integrator is refused with the mocap sensor on this tree"
LOCK=/tmp/queue_trp.pid
[ -f $LOCK ] && kill -0 "$(cat $LOCK)" 2>/dev/null && abort "another C106Q driver is running"
[ -f /tmp/queue_tri.pid ] && kill -0 "$(cat /tmp/queue_tri.pid)" 2>/dev/null && abort "the C103Q driver is still running (one controller run at a time)"
echo $$ > $LOCK
log "C106Q armed (pid $$, ctrl106/queue_trp.sh): CTRL-106 TR + --alt-integral $AI = $N runs, queue [$QUEUE], ABI $ABI, prereg $PREREG, cache tag $PTAG, ~$EST h"
log "C106Q START queue [$QUEUE]"
baseline_scores &
for e in $QUEUE; do
	s=${e##*:}
	tag=$(tag_of $s)
	[ -f $L/$tag.done ] && continue
	[ -e $CTL/stop ] && { wait; rm -f $LOCK; log "C106Q STOPPED before $tag (stop file); queue [$QUEUE]"; exit 0; }
	for st in $CTL/stop_after_s*; do [ -e "$st" ] || continue; n=${st##*_s}; [ "$s" -gt "$n" ] && { wait; rm -f $LOCK; log "C106Q STOPPED after seed s$n (stop file); queue [$QUEUE]"; exit 0; }; done
	git diff --quiet HEAD -- src/wnn/control || abort "src/wnn/control changed under the queue (before $tag)"
	build $s
	while ctrl_busy; do sleep 30; done
	warned=0
	while [ "$(avail_gb)" -lt "$NEED_GB" ]; do
		[ $warned = 1 ] || { log "C106Q WAIT-MEM $tag: available $(avail_gb) GB < $NEED_GB GB; the controller yields to the IDS worker"; warned=1; }
		sleep 300
	done
	abi_ok || abort "not ABI $ABI (before $tag)"
	log "START $tag [C106Q TRP = TR + --alt-integral $AI: does the slow integrator keep TRI's drift-climb fix without pole3's early collective over-reaction (hold fails back to 0)] (ABI $ABI, seed $((31337000 + s)), 35 units, VAL figure T=$VAL_T, ~$HOURS h, avail $(avail_gb) GB; recipe = flown $(tr_of $s) + '$NEW_FLAGS')"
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
log "C106Q DONE queue [$QUEUE]"
