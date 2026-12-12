"""CTRL-144 arm A (--obs-accz-twin + the vz twin reach 0.7 -> 1.2), Python side (no wheel / ABI change: the twin is
the Rust tail block's generic source-index copy, controller/tail_extra.rs; its ladder is fitted in Python and
crosses PyO3 only as the flat threshold list).

  * AccZTwin: the spec's cuts (docs/ctrl144_tbank_ranges_spec.md §1a: up 11.18/11.70/12.40/13.37/14.71, down
    9.40/9.14/8.72/8.03/6.91 m/s^2 at bpf 10, outermost exactly LO_B / HI_B, an odd ladder's middle cut at g);
    parse / token round trip; refusals; check_source (first twin cut past the fitted source cuts);
  * the vz twin reach value change needs no code: OuterTwins.cuts(0.11, 1.2, 10) = +-0.177/0.286/0.462/0.745/1.2;
  * layout: acc_z_o is the LAST twin, family THRUST, NOT zero-referenced (the pre-CTRL-144 ZERO_REFERENCED added
    every twin name); ZERO_REFERENCED is otherwise the pre-CTRL-144 set; outer_twins_kw appends acc_z's index;
  * CLI refusals (no tracking rows, a bad ladder), the provenance token, the MCU exporter refusals;
  * flag OFF is today's TRPL2H5OTB10, measured across two source trees, each on its own wheel: for the flown
    TRPL2H5OTB10 s1 argv (save paths dropped) the fitted thresholds, the layout, the twin source indices, the
    calibration and track tokens, the resolved ctbr and every parsed argument are EQUAL between BASE_COMMIT (the
    tree TRPL2H5OTB10 flew, src/wnn/control 59785b2b) and this tree; and the published s1 WINNER scored on CPU
    (10 episodes, TEST unit 1) gives byte-identical metrics in both trees;
  * flag ON (arm A's two deltas) appends acc_z_o with the spec ladder, moves vz_o to the 1.2 reach, leaves every
    other row byte-identical, and passes the first-cut check on the s1 fit of acc_z.

The base tree: $CTRL144_BASE_PYTHONPATH (e.g. <ABI-86 site>:<git archive of BASE_COMMIT>/src), else provisioned by
tests/_base_tree.py (builds the base wheel once into the cache).

Run: PYTHONPATH=src python tests/controller_ctrl144_accz_twin.py   (or python -m pytest tests/<this file>)
"""

from __future__ import annotations

import contextlib
import io
import _dump_protocol as P  # tests/: the child->parent dump line (WNN-12)
import os
import shlex
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _base_tree import args_passed, assert_flag_off_equal, base_pythonpath  # noqa: E402

OTB10_TAG = "C-S2-d_wposx2_a86_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_trpl2h5otb10_full_s1"
# The flown TRPL2H5OTB10 s1 argv (logs/controller/ctrl48/<OTB10_TAG>.out), save paths dropped.
OTB10_ARGV = "--levels 16 --lamarckian --max-cells-strict --conns-gens 5 --conns-patience 3 --memory-gens 120 --memory-patience 2 --pop 50 --num-eval-folds 5 --check-interval 2 --magnitude-aware-patience --eval-episodes 100 --memory-eval-episodes 200 --steps 5000 --tilt 5.0 --fit-aggregation zscore --zrank-clamp 3.0 --gate-stable 0.70 --gate-err 8.0 --delta-gamma 1.0 --grid-bits 24 --grid-output-neurons 256 --test-episodes 100 --holdout-pop-sample 8 --runs 1 --memory-mode BINARY --airframe cf21_brushless --disturbance L4C --teacher mpcof --obs-peraxis-p --obs-peraxis-i --no-obs-peraxis-yaw --obs-yaw-err --obs-yaw-err-i --obs-collective-cmd --obs-alt-err --obs-vz --translation --reward-lambda-alt 0 --grid-state-neurons 0 --max-state-neurons 0 --skip-stages connections,bits,memory --max-output-neurons 512 --max-cells 1000000000 --teacher-hover derived --xy-offset 0.5 --obs-pos-err-xy --obs-vel-xy --att-err-ref tilt --neurons-gens 15 --neurons-patience 3 --eval-mem-budget auto --rotor-drag 0.78 --motor-lag-s 0.20 --output-mode ctbr --action-repeat 10 --ctbr-delta-law --delta-leak 0.7 --delta-max 0.6 --rg-gate off --fit-weight-err-sq 0.2557 --fit-weight-stable 0.2045 --fit-weight-steady 0.3580 --fit-weight-pos 0.1818 --receptive-fields axis --rf-cross 0.2 --calib-episodes 200 --drop-constant-features --test-seeds 99990101 99990102 99990103 99990104 99990105 99990106 99990107 99990108 99990109 99990110 99990111 99990112 99990113 99990114 99990115 99990116 99990117 99990118 99990119 99990120 99990121 99990122 99990123 99990124 99990125 99990126 99990127 99990128 99990129 99990130 99990131 99990132 99990133 99990134 99990135 --base-seed 31337001 --obs-att-bias-pred --write-rule vote --vote-share 0.1 --val-units 20 --select-tail p99 --yaw-centred-ladder dense --yaw-integral-leak 0.9995 --obs-tilt-ref-err --zrank-pos-floor auto --obs-yaw-from-att-est --delta-max-yaw 0.5 --ctbr-gamma 1 2 2 3 --gyro-z-ladder dense --gyro-xy-ladder dense_hold --anchor-mass nominal --teacher-privileged --teacher-drop-infeasible --pos-sensor-noise 0.001 0.01 --alt-sensor-noise 0.001 0.01 --pos-sensor-delay 10 --pos-sensor-rate 100 --alt-sensor-rate 100 --pos-sensor-drop 0.07 --track fig8 --track-T-range 3.5 20 --track-hold-frac 0.25 --track-ramp-frac 0.25 --track-ramp-s 1.0 --track-rotate --track-lead-s 0.15 --track-max-tilt-deg 40 --track-crash-m 1.0 --track-teacher ff --track-eval-T 5.5 --track-test fig8:15,5.5,3.5 --track-laps 4 --obs-vel-err-xy --obs-acc-ref-xy --track-input-range ar=0.1:7,ev=0.01:2 --track-T-dist fastmix:0.3:3.5:4.5 --alt-integral pi --input-outer-range abp=2:0.4,pos=2:0.9,vel=2:2.5,ev=2:1.5,ar=2:6.5 --obs-outer-twins gyro=0.8:4.5,att=0.15:0.65,atti=11:60,acc=0.67:1.7,vz=0.11:0.7 --bits-per-feature 10"
TWINS_OTB10 = "gyro=0.8:4.5,att=0.15:0.65,atti=11:60,acc=0.67:1.7,vz=0.11:0.7"
TWINS_ARM_A = "gyro=0.8:4.5,att=0.15:0.65,atti=11:60,acc=0.67:1.7,vz=0.11:1.2"
ACCZ = "6.91:9.56:10.81:14.71"
# The tree TRPL2H5OTB10 flew (controller ABI 86, HEAD:src/wnn/control 59785b2b).
BASE_COMMIT = "620a4e72"
SPEC_UP = [11.18, 11.70, 12.40, 13.37, 14.71]
SPEC_DN = [6.91, 8.03, 8.72, 9.14, 9.40]


def _argv(arm_a: bool) -> list[str]:
	argv = shlex.split(OTB10_ARGV)
	if arm_a:
		argv[argv.index(TWINS_OTB10)] = TWINS_ARM_A
		argv += ["--obs-accz-twin", ACCZ]
	return argv


def _probe(arm_a: bool):
	"""(args, ec, spec) resolved the way phased_ga resolves a run before its grid."""
	from wnn.control import phased_ga as pg
	from wnn.control.controller_grid_search import ControllerGridSearch
	args = pg.build_arg_parser().parse_args(_argv(arm_a))
	ec = pg.episode_config_from_args(args)
	args._conn_policy, args._conn_policy_min = "spread", 2
	pg.resolve_ctrl46_args(args)
	pg._resolve_ctbr(args, ec)
	pg.resolve_block10_args(args)
	args._dhat_b = None
	gs = ControllerGridSearch.__new__(ControllerGridSearch)
	gs._args, gs._ec, gs._rng_master = args, ec, np.random.default_rng(7)
	gs._valid_pairs, spec = gs._compute_valid_pairs()
	return args, ec, spec


def dump_resolve(arm_a: bool) -> dict:
	"""Everything a run's address function and resolution depend on, JSON-exact (floats by repr)."""
	from wnn.control import phased_ga as pg
	from wnn.control.feature_layout import feature_names, outer_twins_kw
	from wnn.seeds import resolve_seed_set
	args, ec, spec = _probe(arm_a)
	s = resolve_seed_set(base=args.base_seed, run_index=0, train=args.train_seed, test=args.test_seed, val=args.val_seed)
	thr = pg._test_thresholds(args, ec, spec, 0, s.train, use_score=True)
	public = {k: repr(v) for k, v in sorted(vars(args).items()) if not k.startswith("_")}
	return {"thresholds": [repr(float(t)) for t in thr], "names": list(feature_names(spec)),
	        "bpf": int(spec.bits_per_feature), "twin_src": list(outer_twins_kw(spec)),
	        "token": pg.calibration_from_args(args).token(), "track_token": pg.track_token(args, ec),
	        "ctbr": repr(sorted(args._ctbr.items())), "_passed": args_passed(pg.build_arg_parser(), _argv(arm_a)),
	        "args": public, "_src": os.path.dirname(pg.__file__)}


def dump_score() -> dict:
	"""The published TRPL2H5OTB10 s1 winner, its train-seed thresholds, scored on CPU: TEST unit 1, 10 episodes."""
	from wnn.control.evaluator import ControllerEvaluator
	from wnn.control.phased_ga import _ctl_load, _rg_config, _resolve_ctbr, _test_thresholds
	from wnn.control_bench.paths import BenchPaths
	from wnn.control_bench.registry.run_log import run_args
	from wnn.seeds import resolve_seed_set
	_, a, ec = run_args(OTB10_TAG)
	_resolve_ctbr(a, ec)
	pay = _ctl_load(str(BenchPaths.from_env().winner(OTB10_TAG)))
	spec, genome = pay["spec"], pay["best_genome"]
	s = resolve_seed_set(base=a.base_seed, run_index=0, train=a.train_seed, test=a.test_seed, val=a.val_seed)
	unit = 99990101
	thr = _test_thresholds(a, ec, spec, unit, s.train, use_score=True)
	ev = ControllerEvaluator(spec, num_eval_episodes=10, seed=unit, episode_config=ec, thresholds=thr,
	                         rg_config=_rg_config(a, ec, unit), max_train_workers=1, num_eval_folds=a.num_eval_folds,
	                         max_eval_workers_gpu=False)
	m = ev.score_genomes([genome])[0]
	return {"thresholds": [repr(float(t)) for t in thr], "metrics": {k: repr(v) for k, v in sorted(vars(m).items())},
	        "_src": os.path.dirname(sys.modules[ControllerEvaluator.__module__].__file__)}


def _dump_in(pythonpath: str, mode: str) -> dict:
	env = dict(os.environ, PYTHONPATH=pythonpath)
	r = subprocess.run([sys.executable, os.path.abspath(__file__), mode], env=env, capture_output=True, text=True, cwd="/tmp")
	if r.returncode != 0:
		raise RuntimeError(f"{mode} @ {pythonpath}: rc={r.returncode}\n{r.stderr[-3000:]}")
	return P.decode_last_line(r.stdout)


def _here() -> str:
	return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def _here_pp() -> str:
	"""This tree's PYTHONPATH for the dumps: $CTRL144_NEW_SITE (a wheel dir matching this tree's controller ABI, when
	the installed wheel does not) in front of src; unset = src on the installed wheel."""
	site = os.environ.get("CTRL144_NEW_SITE")
	return os.pathsep.join((site, _here())) if site else _here()


def _blocks(d: dict) -> dict:
	bpf = d["bpf"]
	return {n: [float(t) for t in d["thresholds"][i * bpf:(i + 1) * bpf]] for i, n in enumerate(d["names"])}


def _refuses(fn, exc) -> bool:
	try:
		fn()
	except exc:
		return True
	return False


def test_accz_cuts_match_spec():
	from wnn.control.accz_twin import ACCZ_TWIN_CENTRE, AccZTwin
	t = AccZTwin.parse(ACCZ)
	c = t.cuts(10)
	assert len(c) == 10 and np.all(np.diff(c) > 0), c
	# the spec quotes 2 decimals, truncated (13.3758 -> 13.37): within 0.006 m/s^2
	assert np.allclose(c[:5], SPEC_DN, atol=0.006) and np.allclose(c[5:], SPEC_UP, atol=0.006), c
	assert c[0] == 6.91 and c[-1] == 14.71, "the outermost cuts are exactly LO_B / HI_B"
	g = ACCZ_TWIN_CENTRE
	assert np.allclose((c[6:] - g) / (c[5:-1] - g), (4.9 / 1.0) ** 0.2), "one ratio up (r = 1.374)"
	assert np.allclose((g - c[:4]) / (g - c[1:5]), (2.9 / 0.25) ** 0.2), "one ratio down (r = 1.633)"
	odd = t.cuts(9)
	assert len(odd) == 9 and odd[4] == g and odd[0] == 6.91 and odd[-1] == 14.71, odd
	assert t.token() == ACCZ and AccZTwin.parse(t.token()) == t
	for bad in ("", "6.91:9.56:10.81", "6.91:9.56:10.81:14.71:15", "9.56:6.91:10.81:14.71", "6.91:9.9:10.81:14.71",
	            "6.91:9.56:9.7:14.71", "6.91:9.56:14.71:10.81", "0:9.56:10.81:14.71", "6.91:9.56:10.81:inf", "a:b:c:d"):
		assert _refuses(lambda: AccZTwin.parse(bad), ValueError), f"must refuse {bad!r}"
	assert _refuses(lambda: t.cuts(1), ValueError), "bpf 1 leaves no cut pair"
	print(f"✓ acc_z twin ladder = spec §1a: down {SPEC_DN}, up {SPEC_UP} m/s^2, ends exact, one ratio per side, "
	      "odd ladder centred on g; parse/token round trip; refusals")


def test_accz_check_source():
	from wnn.control.accz_twin import AccZTwin
	t = AccZTwin.parse(ACCZ)
	fitted = np.linspace(9.61, 10.77, 10)   # satobs s1-s3: fitted acc_z outer cuts 9.60-9.62 / 10.70-10.77
	t.check_source(fitted, 10)
	assert _refuses(lambda: t.check_source(np.linspace(9.61, 11.30, 10), 10), ValueError), "top cut past m_1 up"
	assert _refuses(lambda: t.check_source(np.linspace(9.30, 10.77, 10), 10), ValueError), "bottom cut past m_1 down"
	print("✓ check_source: passes on the satobs-like fit, refuses a source cut past the first twin cut on either side")


def test_vz_reach_value_change():
	from wnn.control.outer_twins import OuterTwins
	c = OuterTwins.cuts(0.11, 1.2, 10)
	# the spec quotes 3 decimals loosely (0.4614 -> 0.462, 0.7441 -> 0.745): within 0.002 m/s
	assert np.allclose(c[5:], [0.177, 0.286, 0.462, 0.745, 1.2], atol=0.002) and c[-1] == 1.2, c
	assert np.allclose(c[:5], -c[::-1][:5])
	old = OuterTwins.cuts(0.11, 0.7, 10)
	assert np.allclose(old[5:], [0.159, 0.231, 0.334, 0.483, 0.7], atol=0.002), old
	assert OuterTwins.parse(TWINS_ARM_A).group_of("vz_o") == (0.11, 1.2)
	print("✓ vz twin reach 1.2: +-0.177/0.286/0.462/0.745/1.2 m/s (was 0.159/0.231/0.334/0.483/0.7) — value change only")


def test_layout_family_zero_ref():
	from dataclasses import replace
	from wnn.control.evaluator import ControllerSpec
	from wnn.control.feature_layout import (ACCZ_TWIN, FAMILY, ZERO_REFERENCED, AxisFamily, feature_layout,
	                                        outer_twins_kw)
	from wnn.control.outer_twins import OUTER_TWIN_GROUPS, twin_name
	assert ACCZ_TWIN == "acc_z_o" and FAMILY["acc_z_o"] == AxisFamily.THRUST == FAMILY["acc_z"]
	assert "acc_z_o" not in ZERO_REFERENCED and "acc_z" not in ZERO_REFERENCED
	group_twins = {twin_name(f) for g in OUTER_TWIN_GROUPS.values() for f in g}
	assert group_twins <= ZERO_REFERENCED, "every CTRL-132 twin stays zero-referenced"
	spec = ControllerSpec(num_motors=4, levels_per_motor=2, bits_per_feature=10, input_window_k=1, state_neurons=0,
	                      state_bits_per_neuron=0, output_bits_per_neuron=4, obs_peraxis_p=True, obs_peraxis_i=True,
	                      obs_vz=True, obs_pos_err_xy=True, obs_vel_xy=True, obs_vel_err_xy=True, obs_acc_ref_xy=True,
	                      obs_outer_twins=TWINS_ARM_A)
	on = replace(spec, obs_accz_twin=ACCZ)
	lo, ln = feature_layout(spec), feature_layout(on)
	assert ln[:-1] == lo and ln[-1].name == "acc_z_o" and ln[-1].family == AxisFamily.THRUST and not ln[-1].zero_ref
	src = outer_twins_kw(on)
	assert src[:-1] == outer_twins_kw(spec) and src[-1] == [d.name for d in ln].index("acc_z") == 5, src
	alone = replace(spec, obs_outer_twins=None, obs_accz_twin=ACCZ)
	assert [d.name for d in feature_layout(alone)][-1] == "acc_z_o" and outer_twins_kw(alone) == [5]
	print("✓ layout: acc_z_o is the last twin (source index 5), family T, NOT zero-referenced; CTRL-132 twins unchanged")


def test_cli_token_and_export_refusal():
	from types import SimpleNamespace
	from wnn.control import phased_ga as pg
	from wnn.control.tracking import resolve_track_args
	parse = pg.build_arg_parser().parse_args
	assert parse(_argv(False)).obs_accz_twin is None
	resolve_track_args(parse(_argv(True)))
	no_rows = [t for t in _argv(False) if t not in ("--obs-vel-err-xy", "--obs-acc-ref-xy")]
	no_rows = [t for t in no_rows if t not in ("--obs-outer-twins", TWINS_OTB10, "--input-outer-range",
	                                            "abp=2:0.4,pos=2:0.9,vel=2:2.5,ev=2:1.5,ar=2:6.5",
	                                            "--track-input-range", "ar=0.1:7,ev=0.01:2")]
	assert _refuses(lambda: resolve_track_args(parse(no_rows + ["--obs-accz-twin", ACCZ])), SystemExit)
	assert _refuses(lambda: resolve_track_args(parse(_argv(False) + ["--obs-accz-twin", "9.56:6.91:10.81:14.71"])),
	                SystemExit)
	off, on = parse(_argv(False)), parse(_argv(True))
	assert pg._tail_extra_token(off) == "+twins:" + TWINS_OTB10.replace(",", "+")
	assert pg._tail_extra_token(on) == "+twins:" + TWINS_ARM_A.replace(",", "+") + "+acczt:" + ACCZ
	sys.path.insert(0, os.path.join(os.path.dirname(_here()), "scripts"))
	from export_controller_c import _feature_refusals
	base = dict(obs_pwm=False, dhat_ff=False, decouple_outputs=False, dhat_b=None, obs_yaw_trim_err=False,
	            obs_yaw_trim_err_p=False, obs_yaw_lead=None, obs_vel_err_xy=False, obs_acc_ref_xy=False,
	            obs_pos_err_xy_i=None, obs_outer_twins=None, obs_accz_twin=None)
	assert _feature_refusals(SimpleNamespace(**base)) == []
	for key, val in (("obs_accz_twin", ACCZ), ("obs_outer_twins", TWINS_OTB10), ("obs_pos_err_xy_i", 0.9995)):
		why = _feature_refusals(SimpleNamespace(**{**base, key: val}))
		assert len(why) == 1 and why[0].startswith(key), why
	print("✓ CLI: refuses --obs-accz-twin without the tracking rows and a bad ladder; token gains '+acczt:<spec>' "
	      "only when on; the MCU exporter REFUSES the acc_z twin / outer twins / pos integral rows")


def test_flag_off_is_otb10():
	base_pp = base_pythonpath("CTRL144_BASE_PYTHONPATH", BASE_COMMIT)
	old, new = _dump_in(base_pp, "--dump-off"), _dump_in(_here_pp(), "--dump-off")
	assert old["_src"] != new["_src"], "both dumps imported the same source tree"
	assert set(old) == set(new)
	assert_flag_off_equal(old, new, "flag OFF vs the TRPL2H5OTB10 tree")
	assert "acc_z_o" not in new["names"]
	print(f"✓ flag OFF == TRPL2H5OTB10 s1: {len(old['thresholds'])} thresholds, {len(old['names'])} rows, twin sources "
	      f"{old['twin_src']}, tokens and {len(old['args'])} parsed arguments identical across the two trees")
	so, sn = _dump_in(base_pp, "--dump-score"), _dump_in(_here_pp(), "--dump-score")
	assert so["thresholds"] == sn["thresholds"], "the winner's address function moved"
	assert so["metrics"] == sn["metrics"], {k: (so["metrics"][k], sn["metrics"].get(k)) for k in so["metrics"]
	                                        if so["metrics"][k] != sn["metrics"].get(k)}
	print(f"✓ flag OFF: the published TRPL2H5OTB10 s1 winner scores byte-identically on CPU in both trees "
	      f"(unit 99990101, 10 episodes, {len(sn['metrics'])} metric fields)")


def test_flag_on_arm_a():
	from wnn.control.accz_twin import AccZTwin
	from wnn.control.outer_twins import OuterTwins
	off, on = _dump_in(_here_pp(), "--dump-off"), _dump_in(_here_pp(), "--dump-on")
	assert on["names"] == off["names"] + ["acc_z_o"], on["names"][len(off["names"]):]
	b_off, b_on = _blocks(off), _blocks(on)
	moved = [n for n in b_off if b_off[n] != b_on[n]]
	assert moved == ["vz_o"], moved
	assert b_on["vz_o"] == [float(x) for x in OuterTwins.cuts(0.11, 1.2, 10)]
	assert b_on["acc_z_o"] == [float(x) for x in AccZTwin.parse(ACCZ).cuts(10)]
	assert on["twin_src"] == off["twin_src"] + [5], on["twin_src"]
	assert on["token"] == off["token"] and on["ctbr"] == off["ctbr"]
	assert on["track_token"] == off["track_token"].replace("vz=0.11:0.7", "vz=0.11:1.2") + "+acczt:" + ACCZ
	moved_args = {k for k in on["args"] if on["args"][k] != off["args"][k]}
	assert moved_args == {"obs_accz_twin", "obs_outer_twins"}, moved_args
	src = b_on["acc_z"]
	print(f"✓ arm A: acc_z_o appended (source 5) with the spec ladder, vz_o -> 1.2 reach, the other {len(b_off) - 1} "
	      f"rows byte-identical; s1 acc_z fit [{src[0]:.3f} .. {src[-1]:.3f}] passes the first-cut check")
	print(f"    acc_z  : {[round(x, 3) for x in src]}")
	print(f"    acc_z_o: {[round(x, 3) for x in b_on['acc_z_o']]}")
	print(f"    vz_o   : {[round(x, 3) for x in b_off['vz_o']]} -> {[round(x, 3) for x in b_on['vz_o']]}")


if __name__ == "__main__":
	if len(sys.argv) >= 2 and sys.argv[1].startswith("--dump"):
		with contextlib.redirect_stdout(io.StringIO()):
			d = dump_score() if sys.argv[1] == "--dump-score" else dump_resolve(sys.argv[1] == "--dump-on")
		print(P.encode(d))
		sys.exit(0)
	test_accz_cuts_match_spec()
	test_accz_check_source()
	test_vz_reach_value_change()
	test_layout_family_zero_ref()
	test_cli_token_and_export_refusal()
	test_flag_on_arm_a()
	test_flag_off_is_otb10()
	print("ALL CTRL-144 acc_z twin tests passed")
