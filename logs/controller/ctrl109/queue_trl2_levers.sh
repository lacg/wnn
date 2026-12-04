#!/bin/bash
# CTRL-109 — two flag-only levers on the adopted tracking base TRL2 (Luiz 04/12/2026 approved; prereg
# docs/ctrl109_trl2_levers_prereg.md). Cloned from ctrl107/queue_trl.sh (same guards, scoring and log lines).
#
#   DRY RUN NEEDS EXACTLY:  C109Q_DRY=1 logs/controller/ctrl109/queue_trl2_levers.sh
#   (any other value is NOT a dry run: without C109Q_DRY=1 this script arms the queue and trains if the preflight passes.)
#
# Arms (controller ABI 83, the wheel + src/wnn/control tree TRL2 flew; no code change):
#   TRL2R sN = the FLOWN TRL2 sN argv (rebuild_argv of its .out), save paths -> _a83_..._mocap_trl2r_full_sN, the ar range
#              token replaced: '--track-input-range $RANGE_TRL2' -> '--track-input-range $RANGE_R' (-3 +3 tokens).
#   TRPL2 sN = the FLOWN TRL2 sN argv, save paths -> _a83_..._mocap_trpl2_full_sN, + '--alt-integral pi' (-2 +4).
#   Pair (probes / SAT / decision) = TRL2 sN (l2bnmp_mocap_trl2_sN) for both.
#   The resolver hash WITHOUT the save paths, track_input_range and alt_integral must equal TRL2 sN's.
# Order: SEED-MAJOR trl2r:1 trpl2:1 trl2r:2 trpl2:2 trl2r:3 trpl2:3; one run at a time, nice 5, idle-gated, yields to
# the IDS worker (waits for >= NEED_GB available).
# Lineage: refuses unless HEAD:src/wnn/control is $CTRL_TREE (the tree TRL2 flew, C107Q gate PASS) — checked per run.
# Refuses a live start unless the prereg is FROZEN and names both flags, the prereg + driver + scorers are committed and
# clean, and ram_controller + the facade both report ABI 83.
# Stop before the next run: touch logs/controller/ctrl109/stop. Stop once seed N is done: stop_after_s<N>.
# 'C109Q' lines in ctrl48/runs.log; ends 'C109Q DONE'; abort 'C109Q ABORT: why'.
# Scoring (background, nice 15, serialized by /tmp/c101q_score.lock, ALLIN_POS_SENSOR=mocap), after each END rc=0:
#   FIRST the cells wait: the scorer ids must be in ctrl83/cells.py. That file is imported by the running CTRL-108 MLP
#   jobs (ctrl108/campaign.py, ctrl108/nominal.sh), which must not see it edited: the entry (cells_entries.txt) is
#   applied (apply_cells.py, atomic) and committed only once no 'ctrl108/' process is alive ('C109Q CELLS').
#   This wait happens BEFORE the score lock is taken (campaign.py waits on that lock: holding it would deadlock).
#   Then as C107Q: tracking all-in + nominal at T in {15, 5.5, 3.5} -> 'C109Q TRACK'; the 10 s HOLD all-in under mocap
#   -> 'C109Q ALLIN'; fail-probes at T in {15, 5.5, 3.5} vs TRL2 sN -> 'C109Q PROBE'; saturation at T = 3.5 for the arm
#   and TRL2 sN -> 'C109Q SAT'; on any hold fail, ctrl103/hold_trace.py on up to 3 units -> 'C109Q HOLDTRACE'.
ROOT=/Users/lacg/wnn
cd $ROOT || exit 1
SAVE=logs/controller/ctrl48
L=$SAVE
RUNS=$L/runs.log
VENV=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv
ABI=83
CTRL_TREE=03df0c1c3e8f0e14a91a34d2bb08cae530725db6   # HEAD:src/wnn/control when TRL2 flew (ctrl107/gate_flagoff.head)
RANGE_TRL2="ar=0.1:7,ev=0.01:2"
RANGE_R="ar=0.1:17,ev=0.01:2"
TOK_TRL2="ar=0.1:7+ev=0.01:2"
TOK_R="ar=0.1:17+ev=0.01:2"
TDIST="fastmix:0.3:3.5:4.5"
QUEUE=${C109Q_QUEUE:-trl2r:1 trpl2:1 trl2r:2 trpl2:2 trl2r:3 trpl2:3}
DRY=${C109Q_DRY:-0}
CTL=$ROOT/logs/controller/ctrl109
C107=$ROOT/logs/controller/ctrl107
C103=$ROOT/logs/controller/ctrl103
C101=$ROOT/logs/controller/ctrl101
D83=$ROOT/logs/controller/ctrl83
PREREG=docs/ctrl109_trl2_levers_prereg.md
UNITS="--test-seeds $(seq -f %.0f 99990101 99990135 | tr "\n" " ")"
SENSOR="--pos-sensor-noise 0.001 0.01 --alt-sensor-noise 0.001 0.01 --pos-sensor-delay 10 --pos-sensor-rate 100 --alt-sensor-rate 100 --pos-sensor-drop 0.07"
SPEC=mocap
PFX=C-S2-d_wposx2
MID=rf_c200_dc_biasin_ms01_P_both_L1_yld
ARM=l2bnmp
VAL_T=5.5
TRACK_TOKEN2="track:fig8:T[3.5,20],Tdist=$TDIST,hold=0.25,ramp=0.25/1s,rot,lead=0.15s,tilt=40,crash=1m,eval=$VAL_T+rows:ev+ar"
PERIODS=15,5.5,3.5
PROBE_T="15 5.5 3.5"
SAT_T=3.5
PP=$ROOT/src
log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
abort() { [ "$DRY" = 1 ] || log "C109Q ABORT: $1"; echo "C109Q ABORT: $1" >&2; exit 1; }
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
tag_of() { echo ${PFX}_a${ABI}_${MID}_gt_${ARM}_mocap_$1_full_s$2; }   # every arm here (incl. the parent trl2) is a83
parent_of() { echo trl2; }
pair_of() { echo trl2; }
alt_of() { case $1 in trl2r) echo off;; trpl2) echo pi;; esac; }
tir_of() { case $1 in trl2r) echo $RANGE_R;; trpl2) echo $RANGE_TRL2;; esac; }
cal_tok_of() { case $1 in trl2r) echo $TOK_R;; trpl2) echo $TOK_TRL2;; esac; }
flags_of() { case $1 in trl2r) echo "--track-input-range $RANGE_R (replaces $RANGE_TRL2)";; trpl2) echo "--alt-integral pi";; esac; }
cid_of() { echo ${ARM}_mocap_$1_s$2; }
what_of()
{
	case $1 in
		trl2r) echo "TRL2R = TRL2 with --track-input-range $RANGE_R: does widening the ar ladder (ar_y 75% past the top cut) cut the T=3.5 sideways crashes";;
		trpl2) echo "TRPL2 = TRL2 + --alt-integral pi: does the slow altitude integrator cut the altitude-dominated crashes at T=15/5.5";;
	esac
}
count() { echo "$1" | grep -o -- "$2" | wc -l | tr -d ' '; }
ctrl_busy() { pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" >/dev/null; }
abi_now() { (cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "import ram_controller as c, wnn.control._accel as f; print(c.ABI_VERSION, f.EXPECTED_ABI)" 2>/dev/null); }
abi_ok() { [ "$(abi_now)" = "$ABI $ABI" ]; }
so_sha() { (cd /tmp && $VENV/bin/python -c "import ram_controller as c, hashlib; print(hashlib.sha256(open(c.__file__, 'rb').read()).hexdigest()[:16])" 2>/dev/null); }
tree_ok() { [ "$(git -C $ROOT rev-parse HEAD:src/wnn/control)" = "$CTRL_TREE" ] && git -C $ROOT diff --quiet HEAD -- src/wnn/control; }
avail_gb() { $VENV/bin/python -c "import psutil; print(int(psutil.virtual_memory().available / 1024 ** 3))"; }
NEED_GB=10      # TRL2 peak RSS 6.77 / 6.78 / 7.08 GB (C107Q END lines), TRP 6.17 / 7.04 / 7.70 GB; neither flag adds cells
HOURS=1.25      # TRL2 walls 61.8 / 60.8 / 54.6 min, TRP 80.5 / 62.8 / 63.1 min
# validate(argv) -> 'OK <seed> | steps .. | anchor .. | priv .. | <folds> <units> <u0> <u1> | val <n> <tail>
#   | HX <hash WITHOUT track_input_range, alt_integral + save paths> | CAL <calibration token> | TIR <spec|off> | TDIST <dist>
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
try:
	ec = p.episode_config_from_args(a); psk = 'ok'
except SystemExit as e:
	if 'refuses alt_integral' not in str(e):
		raise
	psk = 'REFUSED'
	mode = a.alt_integral; a.alt_integral = 'off'; ec = p.episode_config_from_args(a); a.alt_integral = mode
p._resolve_ctbr(a, ec); p.resolve_block10_args(a); c = a._ctbr
def h(skip_a, skip_ec):
	rest = repr(sorted((k, repr(v)) for k, v in c.items())) + repr(sorted((k, repr(v)) for k, v in vars(a).items() if not k.startswith('_') and k not in skip_a))
	rest += repr([(f.name, repr(getattr(ec, f.name))) for f in dc.fields(ec) if f.name not in skip_ec])
	return hashlib.sha256(rest.encode()).hexdigest()[:16]
hx = h(('save_stage_checkpoints', 'save_winner', 'track_input_range', 'alt_integral'), ('alt_integral',))
ps = ec.pos_sensor
assert ec.steps_per_episode == a.steps, (ec.steps_per_episode, a.steps)
assert ec.alt_integral == a.alt_integral, (ec.alt_integral, a.alt_integral)
hold = C.apply('all', ec)
href = 'n/a' if hold.track is None else ('zero' if hold.track.eval_period_s is None else '%g' % hold.track.eval_period_s)
print('OK', a.base_seed, '| steps', ec.steps_per_episode, 'dt', ec.dt, 'horizon %gs' % (ec.steps_per_episode * ec.dt), 'ar', a.action_repeat,
      '| anchor', a.anchor_mass, '| priv', teacher_priv_token(ec) or 'off', '|', a.num_eval_folds, len(a.test_seeds), a.test_seeds[0], a.test_seeds[-1],
      '| val', a.val_units, a.select_tail, '| HX', hx, '| CAL', p.calibration_from_args(a).token(), '| TIR', a.track_input_range or 'off', '| TDIST', getattr(a, 'track_T_dist', 'loguniform'),
      '| TRACK', p.track_token(a, ec) or 'off', '| tilt %.1f' % math.degrees(ec.pos_max_tilt_rad), '| HOLD-REF', href,
      '| ALT', a.alt_integral, '| PSK', psk,
      '|| SENSOR', ps.token() if ps is not None else 'off', 'MOCAP=%d' % int(ps is not None and ps == PRESETS['mocap'] and ps.kwarg() == PRESETS['mocap'].kwarg()))" "$1" 2>&1 | tail -1)
}
# field(v, NAME) -> the value after '| NAME ' in a validate line
field() { echo "$1" | sed -E "s/.*\| $2 ([^ |]+).*/\1/"; }
head_of() { echo "${1%% | HX *}"; }
common_checks()
{
	local who=$1 argv=$2
	echo "$argv" | grep -q -- "$UNITS" || abort "$who: the 35 TEST units changed"
	echo "$argv" | grep -q -- "$SENSOR" || abort "$who: the mocap sensor flags are missing"
	echo "$argv" | grep -qE -- "--obs-cascade-dhat|--yaw-trim-ff|--refine-fitness" && abort "$who: a model-free / refine rule is broken"
	for t in "--output-mode ctbr " "--action-repeat 10 " "--val-units 20 " "--select-tail p99" "--num-eval-folds 5 " "--memory-mode BINARY " "--translation " "--obs-vel-err-xy " "--obs-acc-ref-xy " "--track-T-dist $TDIST "; do
		echo "$argv " | grep -q -- "$t" || abort "$who: '$t' missing"
	done
}
# build(arm, s) -> sets ARGV, VAL_RUN, VAL_PARENT (arm sN from the FLOWN TRL2 sN argv) or aborts.
build()
{
	local arm=$1 s=$2 ptag flown old new ndel nadd v vp alt tir exp_del exp_add cv cp
	ptag=$(tag_of trl2 $s); alt=$(alt_of $arm); tir=$(tir_of $arm)
	[ -f $L/$ptag.done ] || abort "$arm s$s: the parent TRL2 $ptag has not ended rc=0"
	flown=$($VENV/bin/python $L/rebuild_argv.py $L/$ptag.out argv 2>/dev/null) || abort "$arm s$s: flown TRL2 argv dedupe failed ($ptag)"
	echo "$flown " | grep -q -- "--alt-integral" && abort "$arm s$s: the flown TRL2 argv carries --alt-integral"
	[ "$(count "$flown " "--track-input-range $RANGE_TRL2 ")" = 1 ] || abort "$arm s$s: the flown TRL2 argv lacks '--track-input-range $RANGE_TRL2' exactly once"
	[ "$(count "$flown " "--base-seed $((31337000 + s)) ")" = 1 ] || abort "$arm s$s: --base-seed $((31337000 + s)) not exactly once"
	old=${ptag#$PFX}; new=_a${ABI}_${MID}_gt_${ARM}_mocap_${arm}_full_s$s
	[ "$(count "$flown" "$old")" = 2 ] || abort "$arm s$s: expected the TRL2 tag in exactly 2 save paths, got $(count "$flown" "$old")"
	ARGV="${flown//$old/$new}"
	case $arm in
		trl2r) ARGV="$ARGV "; ARGV="${ARGV/ --track-input-range $RANGE_TRL2 / --track-input-range $RANGE_R }"; ARGV="${ARGV% }"; exp_del=3; exp_add=3;;
		trpl2) ARGV="$ARGV --alt-integral pi"; exp_del=2; exp_add=4;;
	esac
	ndel=$(diff <(echo "$flown" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep -c '^<')
	nadd=$(diff <(echo "$flown" | tr ' ' '\n') <(echo "$ARGV" | tr ' ' '\n') | grep -c '^>')
	[ "$ndel" = $exp_del ] && [ "$nadd" = $exp_add ] || abort "$arm s$s: expected -$exp_del +$exp_add tokens vs TRL2 s$s, got -$ndel +$nadd"
	common_checks "$arm s$s" "$ARGV"
	v=$(validate "$ARGV"); vp=$(validate "$flown"); VAL_RUN=$v; VAL_PARENT=$vp
	case "$v" in "OK $((31337000 + s)) | steps 2000 dt 0.001 horizon 2s ar 10 | anchor nominal | priv "*"| 5 35 99990101 99990135 | val 20 p99 | "*"| TIR $tir | TDIST $TDIST | TRACK $TRACK_TOKEN2 | tilt 40.0 | HOLD-REF zero | ALT $alt | PSK ok || SENSOR pos_sensor:"*" MOCAP=1") ;; *) abort "$arm s$s: mis-resolved: $v";; esac
	case "$vp" in "OK $((31337000 + s)) | steps 2000 dt 0.001 horizon 2s ar 10 | anchor nominal | priv "*"| 5 35 99990101 99990135 | val 20 p99 | "*"| TIR $RANGE_TRL2 | TDIST $TDIST | TRACK $TRACK_TOKEN2 | tilt 40.0 | HOLD-REF zero | ALT off | PSK ok || SENSOR pos_sensor:"*" MOCAP=1") ;; *) abort "$arm s$s: the flown TRL2 argv mis-resolved: $vp";; esac
	[ "$(head_of "$v")" = "$(head_of "$vp")" ] && [ "$(field "$v" HX)" = "$(field "$vp" HX)" ] \
		|| abort "$arm s$s: resolves differently from the flown TRL2 s$s beyond the arm's flag: '$v' vs '$vp'"
	cv=$(field "$v" CAL); cp=$(field "$vp" CAL)
	case "$cp" in *",track:$TOK_TRL2"*) ;; *) abort "$arm s$s: TRL2's calibration token '$cp' lacks ',track:$TOK_TRL2'";; esac
	case $arm in
		trl2r) [ "$cv" = "${cp/,track:$TOK_TRL2/,track:$TOK_R}" ] \
			|| abort "$arm s$s: calibration token '$cv' is not TRL2's with $TOK_TRL2 -> $TOK_R";;
		trpl2) [ "$cv" = "$cp" ] || abort "$arm s$s: calibration token '$cv' differs from TRL2's '$cp'";;
	esac
	[ "${v##*|| }" = "${vp##*|| }" ] || abort "$arm s$s: the sensor resolves differently from the flown TRL2 s$s"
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
	(cd $C107 && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP RAYON_NUM_THREADS=2 nice -n 15 $VENV/bin/python sat_probe.py $1 --T $SAT_T --cell all 2>&1) \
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
# --- the cells.py entry (CTRL-108 jobs import ctrl83/cells.py: never edited while one is alive) ---
c108_live() { pgrep -f "logs/controller/ctrl10[8]/" >/dev/null; }
cells_state() { (cd /tmp && $VENV/bin/python $CTL/apply_cells.py check 2>&1 | tail -1); }
cells_maps()
{
	local k=$1 t=$2
	(cd $D83 && PYTHONPATH=$PP $VENV/bin/python -c "import cells as C; assert C.wnn_tag('$k') == '$t', C.wnn_tag('$k')" >/dev/null 2>&1)
}
CLOCK=/tmp/c109q_cells.lock
cells_ensure()
{
	local warned=0 st out
	until mkdir $CLOCK 2>/dev/null; do sleep 10; done
	while [ "$(cells_state)" != APPLIED ]; do
		if c108_live; then
			[ $warned = 1 ] || { log "C109Q WAIT-CELLS: the CTRL-108 jobs ($(pgrep -f 'logs/controller/ctrl10[8]/' | tr '\n' ' ')) import ctrl83/cells.py; its C109 entry waits for them to exit (scoring waits, training does not)"; warned=1; }
			sleep 120; continue
		fi
		git -C $ROOT diff --quiet HEAD -- $D83/cells.py || { rmdir $CLOCK; log "C109Q CELLS REFUSED: ctrl83/cells.py has uncommitted edits (not ours) — a human looks; scoring for this run is skipped"; return 1; }
		out=$(cd /tmp && $VENV/bin/python $CTL/apply_cells.py apply 2>&1) || { rmdir $CLOCK; log "C109Q CELLS REFUSED: apply_cells.py failed: $out"; return 1; }
		if git -C $ROOT commit -q -m "CTRL-109: ctrl83/cells.py gains the TRL2R / TRPL2 scorer ids (applied by ctrl109/queue_trl2_levers.sh after the CTRL-108 jobs exited)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01Exc8QwHhxZqBnX4jPhZ3aZ" -- $D83/cells.py >/dev/null 2>&1; then
			out="committed $(git -C $ROOT rev-parse --short HEAD)"
			git -C $ROOT branch -f main HEAD >/dev/null 2>&1 && git -C $ROOT push -q origin HEAD main >/dev/null 2>&1 && out="$out, pushed" || out="$out, NOT pushed (push it)"
		else
			out="applied, commit FAILED (commit logs/controller/ctrl83/cells.py by hand)"
		fi
		log "C109Q CELLS applied ($out)"
	done
	rmdir $CLOCK
}
SLOCK=/tmp/c101q_score.lock
score_lock() { until mkdir $SLOCK 2>/dev/null; do sleep 30; done; }
score_unlock() { rmdir $SLOCK 2>/dev/null; }
post_end_scores()
{
	local arm=$1 s=$2 k p tag t u
	k=$(cid_of $arm $s); p=$(cid_of $(pair_of $arm) $s); tag=$(tag_of $arm $s)
	cells_ensure || return 0
	cells_maps $k $tag && cells_maps $p $(tag_of trl2 $s) || { log "C109Q SCORE SKIPPED $tag: cells.py does not map $k / $p after the entry"; return 0; }
	score_lock
	log "C109Q TRACK $tag track all: $(score_track $k all)"
	log "C109Q TRACK $tag track nom: $(score_track $k nom)"
	log "C109Q ALLIN $tag (hold all-in 10 s + pos sensor $SPEC) $(allin_mocap $k 2)"
	for t in $PROBE_T; do log "C109Q PROBE $k all T=$t vs $p: $(probe $k $t $p)"; done
	log "C109Q SAT $k: $(sat $k)"
	log "C109Q SAT $p (pair partner): $(sat $p)"
	for u in $(hold_fail_units $k); do log "C109Q HOLDTRACE $k u$u: $(hold_trace $k $u)"; done
	score_unlock
}
# --- preflight --- (DRY: the git, FROZEN and ABI checks only warn)
gitchk() { [ "$DRY" = 1 ] && { echo "DRY WARN (would abort a live run): $1"; return 0; }; abort "$1"; }
git -C $ROOT ls-files --error-unmatch $PREREG >/dev/null 2>&1 || gitchk "prereg $PREREG is not committed"
git -C $ROOT diff --quiet HEAD -- $PREREG || gitchk "prereg has uncommitted edits"
grep -q '^\*\*Status: FROZEN' $ROOT/$PREREG || gitchk "prereg $PREREG is not FROZEN"
grep -qF -- "--track-input-range $RANGE_R" $ROOT/$PREREG || abort "prereg $PREREG does not name '--track-input-range $RANGE_R'"
grep -qF -- "--alt-integral pi" $ROOT/$PREREG || abort "prereg $PREREG does not name '--alt-integral pi'"
for f in logs/controller/ctrl109/queue_trl2_levers.sh logs/controller/ctrl109/apply_cells.py logs/controller/ctrl109/cells_entries.txt; do
	git -C $ROOT ls-files --error-unmatch $f >/dev/null 2>&1 || gitchk "$f is not committed"
done
git -C $ROOT diff --quiet HEAD -- src/wnn/control logs/controller/ctrl101/track.py logs/controller/ctrl101/fail_probe.py logs/controller/ctrl101/trace_probe.py logs/controller/ctrl109 logs/controller/ctrl107/sat_probe.py logs/controller/ctrl103/hold_trace.py logs/controller/ctrl83/cells.py logs/controller/ctrl83/allin.py logs/controller/ctrl83/allin_pos.py logs/controller/ctrl83/score_cell.py logs/controller/ctrl48/rebuild_argv.py \
	|| gitchk "src/wnn/control, the driver or the scorers have uncommitted edits"
tree_ok || abort "src/wnn/control is not the tree TRL2 flew ($CTRL_TREE): a code change needs a flag-off gate first"
case "$(abi_now)" in "83 83") ;; *) gitchk "ram_controller / facade is '$(abi_now)', not '83 83'";; esac
SO_SHA=$(so_sha)
(cd /tmp && PYTHONPATH=$PP $VENV/bin/python -c "
from wnn.control.pos_sensor_config import PRESETS
assert PRESETS['mocap'].kwarg() == [0.001, 0.01, 0.001, 0.01, 10.0, 100.0, 100.0, 0.0, 0.0, 0.0, 0.07], PRESETS['mocap'].kwarg()") || abort "PRESETS['mocap'] is not the CTRL-100 sensor"
PTAG=$(cd $D83 && ALLIN_POS_SENSOR=$SPEC PYTHONPATH=$PP $VENV/bin/python -c "import cells as C; print(C.pos_sensor_tag())" 2>/dev/null)
case "$PTAG" in "+pos-mocap-"????????) ;; *) abort "cells.pos_sensor_tag() for $SPEC is '$PTAG'";; esac
grep -q 'SPLIT launch' $C101/fail_probe.py || abort "fail_probe.py has no SPLIT line"
[ -f $C103/hold_trace.py ] || abort "ctrl103/hold_trace.py missing"
[ -f $C107/sat_probe.py ] || abort "ctrl107/sat_probe.py missing"
CST=$(cells_state)
case "$CST" in APPLIED|PENDING) ;; *) abort "apply_cells.py check: $CST";; esac
N=0; EST=0
for e in $QUEUE; do
	arm=${e%%:*}; s=${e##*:}
	case "$arm" in trl2r|trpl2) ;; *) abort "bad arm $arm (trl2r | trpl2)";; esac
	case "$s" in 1|2|3|4|5) ;; *) abort "bad seed $s (1-5: the seeds TRL2 flew)";; esac
	cells_maps $(cid_of trl2 $s) $(tag_of trl2 $s) || abort "cells.py does not map $(cid_of trl2 $s) to $(tag_of trl2 $s)"
	tag=$(tag_of $arm $s)
	[ -f $L/$tag.done ] && continue
	[ -e $L/$tag.out ] && [ "$DRY" != 1 ] && abort "$tag.out already exists"
	build $arm $s
	N=$((N + 1)); EST=$(awk -v a=$EST -v b=$HOURS 'BEGIN{printf "%.2f", a + b}')
	if [ "$DRY" = 1 ]; then
		[ -f $D83/data/$(cid_of trl2 $s)__all${PTAG}__10s.json ] && hc="hold cache present" || hc="hold cache MISSING"
		echo "DRY $tag  ~$HOURS h  [partner TRL2 s$s DONE; $hc]"; echo "    run   : $VAL_RUN"; echo "    parent: $VAL_PARENT"
	fi
done
if [ "$DRY" = 1 ]; then
	build trl2r 1; echo "DRY argv TRL2R s1:"; echo "    $ARGV"
	build trpl2 1; echo "DRY argv TRPL2 s1:"; echo "    $ARGV"
	echo "DRY tree: HEAD:src/wnn/control = $(git -C $ROOT rev-parse HEAD:src/wnn/control) (TRL2 flew $CTRL_TREE)"
	echo "DRY ABI installed: '$(abi_now)', ram_controller .so sha $SO_SHA"
	echo "DRY cells.py C109 entry: $CST; CTRL-108 jobs alive: $(c108_live && pgrep -f 'logs/controller/ctrl10[8]/' | tr '\n' ' ' || echo none) (scoring waits for them; training does not)"
	echo "DRY OK (C109Q): $N runs queued, ~$EST h of training + ~30 min scoring per run (background); cache tag $PTAG; avail now $(avail_gb) GB (need $NEED_GB)"
	exit 0
fi
LOCK=/tmp/queue_trl2_levers.pid
[ -f $LOCK ] && kill -0 "$(cat $LOCK)" 2>/dev/null && abort "another C109Q driver is running"
for o in queue_trl queue_track queue_tri queue_trp queue_n5; do
	[ -f /tmp/$o.pid ] && kill -0 "$(cat /tmp/$o.pid)" 2>/dev/null && abort "the $o driver is still running (one controller run at a time)"
done
echo $$ > $LOCK
log "C109Q armed (pid $$, ctrl109/queue_trl2_levers.sh): CTRL-109 on TRL2 (TRL2R = --track-input-range $RANGE_R; TRPL2 = + --alt-integral pi; prereg $PREREG) = $N runs, queue [$QUEUE], ABI $ABI (.so $SO_SHA), src/wnn/control tree ${CTRL_TREE:0:8}, cache tag $PTAG, cells entry $CST, ~$EST h of training"
log "C109Q START queue [$QUEUE]"
for e in $QUEUE; do
	arm=${e%%:*}; s=${e##*:}
	tag=$(tag_of $arm $s); ptag=$(tag_of trl2 $s)
	[ -f $L/$tag.done ] && continue
	[ -e $CTL/stop ] && { wait; rm -f $LOCK; log "C109Q STOPPED before $tag (stop); queue [$QUEUE]"; exit 0; }
	for st in $CTL/stop_after_s*; do [ -e "$st" ] || continue; n=${st##*_s}; [ "$s" -gt "$n" ] && { wait; rm -f $LOCK; log "C109Q STOPPED after seed s$n (stop file); queue [$QUEUE]"; exit 0; }; done
	tree_ok || abort "src/wnn/control moved off the TRL2 tree under the queue (before $tag)"
	build $arm $s
	while ctrl_busy; do sleep 30; done
	warned=0
	while [ "$(avail_gb)" -lt "$NEED_GB" ]; do
		[ $warned = 1 ] || { log "C109Q WAIT-MEM $tag: available $(avail_gb) GB < $NEED_GB GB; the controller yields to the IDS worker"; warned=1; }
		sleep 300
	done
	abi_ok || abort "not ABI $ABI (before $tag)"
	[ "$(so_sha)" = "$SO_SHA" ] || abort "the ram_controller .so changed under the queue (before $tag)"
	log "START $tag [C109Q $(what_of $arm)] (ABI $ABI, seed $((31337000 + s)), 35 units, VAL figure T=$VAL_T, ~$HOURS h, avail $(avail_gb) GB; recipe = flown $ptag + '$(flags_of $arm)')"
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
log "C109Q DONE queue [$QUEUE]"
