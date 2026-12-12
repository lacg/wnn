"""CTRL-144 arm B (--obs-thrust-err, row fz_err, controller ABI 88), Python side + the WNN-11 table extension.

  * thrust_err.py: the fz_err ladder = the centred base keeping K=2 inner pairs, outer cuts geometric out to exactly
    -2.9 / +4.9 m/s^2; InputOuterRange.reach_sides(b, K, B, B) is reach(b, K, B) bit for bit (CTRL-128 unmoved);
  * layout: fz_err is the LAST row (after the acc_z twin), family THRUST, zero-referenced; thrust_err_kw;
  * CLI refusals (no --obs-tilt-ref-err / --obs-vel-err-xy / --att-err-ref tilt / --track), the provenance token
    '+fzerr:K2:-2.9:+4.9' only when on, the MCU exporter REFUSES the row;
  * WNN-11 tables: quanta_v2 resolves EXACTLY as quanta_v1 on the OTB10 layout (every bank, every correlation
    table), merges acc_z_o into acc_z on arm A (one 20-level thermometer in threshold order) and adds the fz_err
    unit on arm B; p1b_physics_v2 / p1b_nmi_v2 keep every v1 entry verbatim and are reproducible
    (fsn_combine.extend); physics_v2's fz_err pairs reach the T bank;
  * flag OFF is today's ABI-87 tree, across two source trees each on its own wheel: for the flown TRPL2H5OTB10 s1
    argv AND the arm-A argv (C144Q, b912c22a on site87_wnn11) the fitted thresholds, layout, twin sources, tokens,
    resolved ctbr and parsed arguments are EQUAL; the published OTB10 s1 winner (and arm A s1's, when published)
    scores byte-identically on CPU (10 episodes, TEST unit 1);
  * flag ON (arm B = A + --obs-thrust-err) appends fz_err with its ladder from the Rust-sampled calibration (the
    wheel builds the row), every other row byte-identical to A.
  * arm B(c) (= B + --obs-thrust-err-cuts, prereg Amendment 2): the fz_err ladder IS the given cuts, every other row,
    the names and the other tokens byte-identical to B; the cuts are refused when the count != bits_per_feature,
    unsorted, off the -2.9 / +4.9 reach, inside (-0.2, +0.2), unparsable, or without --obs-thrust-err. Flag absent:
    the OTB10, arm-A and arm-B resolves equal those of the pre-B(c) tree (PRE_C_COMMIT on the same ABI-88 wheel).

Trees: base = $CTRL144B_BASE_PYTHONPATH, else <wnn7>/site87_wnn11:<wnn7>/src_ctrl144a/src (an archive of b912c22a)
when present, else provisioned by tests/_base_tree.py. This tree = $CTRL144B_NEW_SITE (default
<wnn7>/site88_ctrl144b, the ABI-88 wheel) in front of this checkout's src.

Run: PYTHONPATH=<wnn7>/site88_ctrl144b:src python tests/controller_ctrl144b_thrust_err.py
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
from _base_tree import args_passed, assert_flag_off_equal, base_pythonpath, source_tree  # noqa: E402
from controller_ctrl144_accz_twin import ACCZ, OTB10_ARGV, OTB10_TAG, TWINS_ARM_A, TWINS_OTB10  # noqa: E402

WNN7 = "/Volumes/20260401-WDBlack-SN850X-2TB/wnn7"
# The tree arm A (C144Q) flies: controller ABI 87.
BASE_COMMIT = "b912c22a"
ARM_A_TAG = "C-S2-d_wposx2_a87_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_trpl2h5otb10az_full_s1"
FZ_TOKEN = "+fzerr:K2:-2.9:+4.9"
LAYOUTS = ("otb10", "a", "b")
# Arm B(c) (prereg Amendment 2): fixed fz_err cuts above the accelerometer noise; the tree before the flag existed.
CUTS_C = "-2.9:-1.6:-0.9:-0.5:-0.25:0.25:0.5:0.9:2.0:4.9"
FZ_TOKEN_C = "+fzerr:fixed:-2.9:-1.6:-0.9:-0.5:-0.25:0.25:0.5:0.9:2:4.9"
PRE_C_COMMIT = "ad9096a2"


def _argv(layout: str) -> list[str]:
	argv = shlex.split(OTB10_ARGV)
	if layout in ("a", "b", "c"):
		argv[argv.index(TWINS_OTB10)] = TWINS_ARM_A
		argv += ["--obs-accz-twin", ACCZ]
	if layout in ("b", "c"):
		argv += ["--obs-thrust-err"]
	if layout == "c":
		argv += ["--obs-thrust-err-cuts", CUTS_C]
	return argv


def _probe(layout: str):
	"""(args, ec, spec) resolved the way phased_ga resolves a run before its grid."""
	from wnn.control import phased_ga as pg
	from wnn.control.controller_grid_search import ControllerGridSearch
	args = pg.build_arg_parser().parse_args(_argv(layout))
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


def dump_resolve(layout: str) -> dict:
	"""Everything a run's address function and resolution depend on, JSON-exact (floats by repr)."""
	from wnn.control import phased_ga as pg
	from wnn.control.feature_layout import feature_names, outer_twins_kw
	from wnn.seeds import resolve_seed_set
	args, ec, spec = _probe(layout)
	s = resolve_seed_set(base=args.base_seed, run_index=0, train=args.train_seed, test=args.test_seed, val=args.val_seed)
	thr = pg._test_thresholds(args, ec, spec, 0, s.train, use_score=True)
	public = {k: repr(v) for k, v in sorted(vars(args).items()) if not k.startswith("_")}
	return {"thresholds": [repr(float(t)) for t in thr], "names": list(feature_names(spec)),
	        "bpf": int(spec.bits_per_feature), "twin_src": list(outer_twins_kw(spec)),
	        "token": pg.calibration_from_args(args).token(), "track_token": pg.track_token(args, ec),
	        "ctbr": repr(sorted(args._ctbr.items())), "_passed": args_passed(pg.build_arg_parser(), _argv(layout)),
	        "args": public, "_src": os.path.dirname(pg.__file__)}


def dump_score(tag: str) -> dict:
	"""A published winner, its train-seed thresholds, scored on CPU: TEST unit 1, 10 episodes."""
	from wnn.control.evaluator import ControllerEvaluator
	from wnn.control.phased_ga import _ctl_load, _rg_config, _resolve_ctbr, _test_thresholds
	from wnn.control_bench.paths import BenchPaths
	from wnn.control_bench.registry.run_log import run_args
	from wnn.seeds import resolve_seed_set
	_, a, ec = run_args(tag)
	_resolve_ctbr(a, ec)
	pay = _ctl_load(str(BenchPaths.from_env().winner(tag)))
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


def _dump_in(pythonpath: str, *mode: str) -> dict:
	env = dict(os.environ, PYTHONPATH=pythonpath)
	r = subprocess.run([sys.executable, os.path.abspath(__file__), *mode], env=env, capture_output=True, text=True, cwd="/tmp")
	if r.returncode != 0:
		raise RuntimeError(f"{mode} @ {pythonpath}: rc={r.returncode}\n{r.stderr[-3000:]}")
	return P.decode_last_line(r.stdout)


def _src() -> str:
	return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def _here() -> str:
	"""This tree on its own (ABI-88) wheel."""
	return os.pathsep.join((os.environ.get("CTRL144B_NEW_SITE", f"{WNN7}/site88_ctrl144b"), _src()))


def _base() -> str:
	if os.environ.get("CTRL144B_BASE_PYTHONPATH"):
		return os.environ["CTRL144B_BASE_PYTHONPATH"]
	site, src = f"{WNN7}/site87_wnn11", f"{WNN7}/src_ctrl144a/src"
	if os.path.isdir(site) and os.path.isdir(src):
		return os.pathsep.join((site, src))
	return base_pythonpath("CTRL144B_BASE_PYTHONPATH", BASE_COMMIT)


def _blocks(d: dict) -> dict:
	bpf = d["bpf"]
	return {n: [float(t) for t in d["thresholds"][i * bpf:(i + 1) * bpf]] for i, n in enumerate(d["names"])}


def _refuses(fn, exc) -> bool:
	try:
		fn()
	except exc:
		return True
	return False


def test_thrust_err_ladder():
	from wnn.control.input_outer_range import InputOuterRange
	from wnn.control.thrust_err import KEEP, REACH_DN, REACH_UP, thrust_err_cuts, token
	rng = np.random.default_rng(144)
	for _ in range(20):
		mags = np.sort(rng.uniform(0.01, 2.0, 5))
		base = np.concatenate([-mags[::-1], mags])
		c = thrust_err_cuts(base)
		assert len(c) == 10 and np.all(np.diff(c) > 0), c
		assert c[0] == -REACH_DN and c[-1] == REACH_UP, "the outermost cuts are exactly -2.9 / +4.9"
		assert np.array_equal(c[5 - KEEP:5 + KEEP], base[5 - KEEP:5 + KEEP]), "the K=2 inner pairs are the fitted ones"
		up, dn = c[5 + KEEP - 1:], -c[:5 - KEEP + 1][::-1]
		assert np.allclose(up[1:] / up[:-1], up[1] / up[0]) and np.allclose(dn[1:] / dn[:-1], dn[1] / dn[0]), "geometric"
		for b in (0.4, 0.9, 2.5):
			assert np.array_equal(InputOuterRange.reach(base, 2, b), InputOuterRange.reach_sides(base, 2, b, b))
	assert token() == "K2:-2.9:+4.9"
	assert _refuses(lambda: thrust_err_cuts(np.linspace(-1, 1, 4)), ValueError), "a ladder with no outer pair"
	print("✓ fz_err ladder: K=2 fitted inner pairs kept, outer cuts geometric to exactly -2.9 / +4.9 m/s^2; "
	      "reach_sides(B, B) == reach(B) bit for bit")


def test_layout_family_zero_ref():
	from dataclasses import replace
	from wnn.control.evaluator import ControllerSpec
	from wnn.control.feature_layout import FAMILY, ZERO_REFERENCED, AxisFamily, feature_layout, thrust_err_kw
	assert FAMILY["fz_err"] == AxisFamily.THRUST and "fz_err" in ZERO_REFERENCED
	spec = ControllerSpec(num_motors=4, levels_per_motor=2, bits_per_feature=10, input_window_k=1, state_neurons=0,
	                      state_bits_per_neuron=0, output_bits_per_neuron=4, obs_peraxis_p=True, obs_peraxis_i=True,
	                      obs_vz=True, obs_pos_err_xy=True, obs_vel_xy=True, obs_vel_err_xy=True, obs_acc_ref_xy=True,
	                      obs_outer_twins=TWINS_ARM_A, obs_accz_twin=ACCZ)
	on = replace(spec, obs_thrust_err=True)
	lo, ln = feature_layout(spec), feature_layout(on)
	assert ln[:-1] == lo and ln[-1].name == "fz_err" and ln[-1].family == AxisFamily.THRUST and ln[-1].zero_ref
	assert lo[-1].name == "acc_z_o" and (thrust_err_kw(spec), thrust_err_kw(on)) == (False, True)
	assert on.num_features() == spec.num_features() + 1
	print("✓ layout: fz_err is the LAST row (after acc_z_o), family T, zero-referenced; thrust_err_kw")


def test_cli_token_and_export_refusal():
	from types import SimpleNamespace
	from wnn.control import phased_ga as pg
	from wnn.control.tracking import resolve_track_args
	parse = pg.build_arg_parser().parse_args
	assert parse(_argv("a")).obs_thrust_err is False
	resolve_track_args(parse(_argv("b")))
	for drop in (["--obs-tilt-ref-err"], ["--att-err-ref", "tilt"]):
		argv = _argv("b")
		i = argv.index(drop[0])
		del argv[i:i + len(drop)]
		assert _refuses(lambda: resolve_track_args(parse(argv)), SystemExit), f"must refuse without {drop}"
	no_ev = [t for t in _argv("b") if t != "--obs-vel-err-xy"]
	assert _refuses(lambda: resolve_track_args(parse(no_ev)), SystemExit), "must refuse without --obs-vel-err-xy"
	assert pg._tail_extra_token(parse(_argv("a"))) == "+twins:" + TWINS_ARM_A.replace(",", "+") + "+acczt:" + ACCZ
	assert pg._tail_extra_token(parse(_argv("b"))) == pg._tail_extra_token(parse(_argv("a"))) + FZ_TOKEN
	sys.path.insert(0, os.path.join(os.path.dirname(_src()), "scripts"))
	from export_controller_c import _feature_refusals
	base = dict(obs_pwm=False, dhat_ff=False, decouple_outputs=False, dhat_b=None, obs_yaw_trim_err=False,
	            obs_yaw_trim_err_p=False, obs_yaw_lead=None, obs_vel_err_xy=False, obs_acc_ref_xy=False,
	            obs_pos_err_xy_i=None, obs_outer_twins=None, obs_accz_twin=None, obs_thrust_err=False)
	assert _feature_refusals(SimpleNamespace(**base)) == []
	why = _feature_refusals(SimpleNamespace(**{**base, "obs_thrust_err": True}))
	assert len(why) == 1 and why[0].startswith("obs_thrust_err"), why
	print(f"✓ CLI: refuses --obs-thrust-err without the tilt law / att-err-ref tilt / ev rows; token gains '{FZ_TOKEN}' "
	      "only when on; the MCU exporter REFUSES fz_err")


def _geometry(layout: str):
	from wnn.control.feature_layout import feature_layout
	from wnn.control.feature_quanta import Geometry
	_, _, spec = _probe(layout)
	ln = feature_layout(spec)
	return Geometry(names=tuple(d.name for d in ln), families=tuple(int(d.family) for d in ln), bpf=10, frames=1)


def _tables(quanta: str, corr: str, geo):
	from wnn.control.feature_quanta import build_tables
	return build_tables(f"{os.path.dirname(_src())}/experiments/controller/wnn11/{quanta}.yaml", corr, geo, set(), None, 4)


def test_fsn_tables_v2():
	from wnn.control.fsn_combine import combine
	from wnn.control.fsn_coupling import CouplingTable, load_json
	otb10, a, b = (_geometry(x) for x in LAYOUTS)
	for c1, c2 in (("p1b_nmi_v1", "p1b_nmi_v2"), ("p1b_physics_v1", "p1b_physics_v2"), ("", "")):
		assert _tables("quanta_v1", c1, otb10) == _tables("quanta_v2", c2, otb10), f"OTB10 moved under quanta_v2 / {c2}"
	ta = _tables("quanta_v2", "p1b_nmi_v2", a)
	for t in ta:
		i = t.names.index("acc_z")
		f_o, f_z = a.names.index("acc_z_o"), a.names.index("acc_z")
		want = [f_o * 10 + k for k in range(5)] + [f_z * 10 + k for k in range(10)] + [f_o * 10 + k for k in range(5, 10)]
		assert t.unit_bits[i] == want and "acc_z_o" not in t.names, "acc_z_o merged into acc_z, threshold order"
		assert "fz_err" not in t.names
	tb = _tables("quanta_v2", "p1b_nmi_v2", b)
	t = tb[0]
	u = t.names.index("fz_err")
	assert t.unit_bits[u] == [b.names.index("fz_err") * 10 + k for k in range(10)]
	assert (t.quantum[u], t.mirror_centres[u]) == (3, 5)
	n = len(t.names)
	assert t.corr[u * n + t.names.index("vz")] == 0.5 and t.corr[u * n + t.names.index("coll_cmd")] == 0.5, "0.5 * H"
	assert t.corr[u * n + t.names.index("ar_x")] == 0.3, "0.5 * M"
	phys2 = load_json("physics_v2")
	for v1, v2, alpha in (("p1b_physics_v1", "p1b_physics_v2", 1.0), ("p1b_nmi_v1", "p1b_nmi_v2", 0.5)):
		t1, t2 = CouplingTable.from_json(load_json(v1)), CouplingTable.from_json(load_json(v2))
		k = len(t1.names)
		assert t2.names[:k] == t1.names and t2.names[k:] == ["fz_err"]
		for bank in t1.tables:
			assert np.array_equal(t2.tables[bank][:k, :k], t1.tables[bank]), f"{v2} {bank}: a v1 entry moved"
	ph = combine(phys2, None, 1.0)
	p2 = CouplingTable.from_json(load_json("p1b_physics_v2"))
	assert all(np.array_equal(np.round(ph.tables[bk], 6), p2.tables[bk]) for bk in ph.tables), "p1b_physics_v2 reproducible"
	assert _refuses(lambda: _tables_bad_marker(b), ValueError)
	print("✓ WNN-11 tables: quanta_v2 == quanta_v1 on the OTB10 layout (every bank; nmi / physics / no correlation); "
	      "arm A: acc_z_o merged into acc_z (20 levels, threshold order); arm B: fz_err unit T q3 mirror 5, 0.5*H to "
	      "vz / coll_cmd; p1b_*_v2 keep every v1 entry verbatim, p1b_physics_v2 reproducible")


def _tables_bad_marker(geo):
	from wnn.control.feature_quanta import build_bank
	bank = {"name": "T", "units": [{"name": "x", "rows": [["fz_err", "all", "maybe"]]}]}
	return build_bank(bank, 2, geo, set(), None, None)


def test_flag_off_is_abi87():
	base_pp = _base()
	for layout in ("otb10", "a"):
		old, new = _dump_in(base_pp, "--dump", layout), _dump_in(_here(), "--dump", layout)
		assert old["_src"] != new["_src"], "both dumps imported the same source tree"
		assert set(old) == set(new)
		assert_flag_off_equal(old, new, f"flag OFF ({layout}) vs the ABI-87 tree")
		assert "fz_err" not in new["names"]
		print(f"✓ flag OFF ({layout}) == the ABI-87 tree: {len(old['thresholds'])} thresholds, {len(old['names'])} rows, "
		      f"twin sources {old['twin_src']}, tokens and {len(old['args'])} parsed arguments identical")
	from wnn.control_bench.paths import BenchPaths
	for tag in (OTB10_TAG, ARM_A_TAG):
		if not os.path.exists(str(BenchPaths.from_env().winner(tag))):
			print(f"  (skip: {tag} has no published winner yet)")
			continue
		so, sn = _dump_in(base_pp, "--dump-score", tag), _dump_in(_here(), "--dump-score", tag)
		assert so["thresholds"] == sn["thresholds"], f"{tag}: the winner's address function moved"
		assert so["metrics"] == sn["metrics"], {k: (so["metrics"][k], sn["metrics"].get(k)) for k in so["metrics"]
		                                        if so["metrics"][k] != sn["metrics"].get(k)}
		print(f"✓ flag OFF: the published {tag[-30:]} winner scores byte-identically on CPU in both trees "
		      f"(unit 99990101, 10 episodes, {len(sn['metrics'])} metric fields)")


def test_flag_on_arm_b():
	from wnn.control.thrust_err import KEEP, REACH_DN, REACH_UP
	a, b = _dump_in(_here(), "--dump", "a"), _dump_in(_here(), "--dump", "b")
	assert b["names"] == a["names"] + ["fz_err"], b["names"][len(a["names"]):]
	ba, bb = _blocks(a), _blocks(b)
	moved = [n for n in ba if ba[n] != bb[n]]
	assert moved == [], moved
	fz = np.array(bb["fz_err"])
	assert fz[0] == -REACH_DN and fz[-1] == REACH_UP and np.all(np.diff(fz) > 0), fz
	inner = fz[5 - KEEP:5 + KEEP]
	assert np.allclose(inner[:KEEP], -inner[KEEP:][::-1]), "the kept inner pairs are the centred (symmetric) fit"
	assert b["twin_src"] == a["twin_src"] and b["token"] == a["token"] and b["ctbr"] == a["ctbr"]
	assert b["track_token"] == a["track_token"] + FZ_TOKEN
	moved_args = {k for k in b["args"] if b["args"][k] != a["args"][k]}
	assert moved_args == {"obs_thrust_err"}, moved_args
	print(f"✓ arm B: fz_err appended (Rust-sampled calibration on the ABI-88 wheel), the other {len(ba)} rows "
	      f"byte-identical to arm A; token {FZ_TOKEN}")
	print(f"    fz_err: {[round(x, 3) for x in fz]}")


def test_fixed_cuts_parse_and_refusals():
	from wnn.control.thrust_err import parse_fixed_cuts, thrust_err_cuts, token
	base = np.linspace(-1.0, 1.0, 10)
	assert np.array_equal(thrust_err_cuts(base, CUTS_C), np.array([float(c) for c in CUTS_C.split(":")]))
	assert np.array_equal(thrust_err_cuts(base, None), thrust_err_cuts(base)), "None = the data-placed ladder"
	assert token(CUTS_C) == FZ_TOKEN_C[len("+fzerr:"):] and token(None) == token() == "K2:-2.9:+4.9"
	bad = {"wrong count": "-2.9:-0.5:0.5:4.9", "unsorted": "-2.9:-1.6:-0.5:-0.9:-0.25:0.25:0.5:0.9:2.0:4.9",
	       "repeated": "-2.9:-1.6:-0.9:-0.5:-0.25:0.25:0.5:0.5:2.0:4.9",
	       "inside the noise band": "-2.9:-1.6:-0.9:-0.5:-0.1:0.25:0.5:0.9:2.0:4.9",
	       "first not -2.9": "-3.0:-1.6:-0.9:-0.5:-0.25:0.25:0.5:0.9:2.0:4.9",
	       "last not +4.9": "-2.9:-1.6:-0.9:-0.5:-0.25:0.25:0.5:0.9:2.0:5.0",
	       "not a float": "-2.9:-1.6:x:-0.5:-0.25:0.25:0.5:0.9:2.0:4.9"}
	for why, cuts in bad.items():
		assert _refuses(lambda: parse_fixed_cuts(cuts, 10), ValueError), f"must refuse ({why}): {cuts}"
		assert _refuses(lambda: thrust_err_cuts(base, cuts), ValueError), f"the fit must refuse too ({why})"
	assert parse_fixed_cuts("-2.9:-0.2:0.2:4.9", 4) == (-2.9, -0.2, 0.2, 4.9), "+-0.2 itself is outside the open band"
	assert _refuses(lambda: thrust_err_cuts(np.linspace(-1, 1, 8), CUTS_C), ValueError), "per fit: count = base count"
	print("✓ fixed fz_err cuts: returned verbatim; refused on count / order / reach / noise band / parse; token "
	      f"'{FZ_TOKEN_C}'")


def test_cli_fixed_cuts():
	from wnn.control import phased_ga as pg
	from wnn.control.tracking import resolve_track_args
	parse = pg.build_arg_parser().parse_args
	assert parse(_argv("b")).obs_thrust_err_cuts is None
	args = parse(_argv("c"))
	assert args.obs_thrust_err_cuts == CUTS_C, "argparse reads the leading-minus colon list as the value"
	resolve_track_args(args)
	no_b = [t for t in _argv("c") if t != "--obs-thrust-err"]
	assert _refuses(lambda: resolve_track_args(parse(no_b)), SystemExit), "must refuse without --obs-thrust-err"
	for cuts in ("-2.9:-0.5:0.5:4.9", "-2.9:-1.6:-0.9:-0.5:0.1:0.25:0.5:0.9:2.0:4.9",
	             "-2.9:-1.6:-0.9:-0.25:-0.5:0.25:0.5:0.9:2.0:4.9"):
		argv = _argv("c")
		argv[argv.index(CUTS_C)] = cuts
		assert _refuses(lambda: resolve_track_args(parse(argv)), SystemExit), f"must refuse {cuts}"
	assert pg._tail_extra_token(parse(_argv("c"))) == pg._tail_extra_token(parse(_argv("a"))) + FZ_TOKEN_C
	assert pg._tail_extra_token(parse(_argv("b"))) == pg._tail_extra_token(parse(_argv("a"))) + FZ_TOKEN
	print("✓ CLI B(c): parses the cuts; refuses without --obs-thrust-err / wrong count / noise band / unsorted; "
	      f"token gains '{FZ_TOKEN_C}' instead of '{FZ_TOKEN}'")


def test_flag_on_arm_c():
	b, c = _dump_in(_here(), "--dump", "b"), _dump_in(_here(), "--dump", "c")
	assert c["names"] == b["names"] and c["names"][-1] == "fz_err"
	bb, bc = _blocks(b), _blocks(c)
	moved = [n for n in bb if bb[n] != bc[n]]
	assert moved == ["fz_err"], moved
	assert bc["fz_err"] == [float(x) for x in CUTS_C.split(":")], bc["fz_err"]
	assert c["twin_src"] == b["twin_src"] and c["token"] == b["token"] and c["ctbr"] == b["ctbr"]
	assert c["track_token"] == b["track_token"].replace(FZ_TOKEN, FZ_TOKEN_C)
	moved_args = {k for k in c["args"] if c["args"][k] != b["args"][k]}
	assert moved_args == {"obs_thrust_err_cuts"}, moved_args
	print(f"✓ arm B(c): fz_err ladder == the fixed cuts, the other {len(bb) - 1} rows byte-identical to arm B")
	print(f"    fz_err (B):    {[round(x, 4) for x in bb['fz_err']]}")
	print(f"    fz_err (B(c)): {bc['fz_err']}")


def _pre_c() -> str:
	"""The tree before --obs-thrust-err-cuts, on THIS tree's ABI-88 wheel (a Python-only change)."""
	src = os.environ.get("CTRL144C_PRE_SRC") or source_tree(PRE_C_COMMIT)
	return os.pathsep.join((os.environ.get("CTRL144B_NEW_SITE", f"{WNN7}/site88_ctrl144b"), src))


def test_flag_absent_is_pre_c():
	pre = _pre_c()
	for layout in LAYOUTS:
		old, new = _dump_in(pre, "--dump", layout), _dump_in(_here(), "--dump", layout)
		assert old["_src"] != new["_src"], "both dumps imported the same source tree"
		assert set(old) == set(new)
		assert_flag_off_equal(old, new, f"--obs-thrust-err-cuts absent ({layout}) vs the pre-B(c) tree")
		print(f"✓ flag absent ({layout}) == the pre-B(c) tree {PRE_C_COMMIT}: {len(old['thresholds'])} thresholds, "
		      f"{len(old['names'])} rows, tokens and {len(old['args'])} parsed arguments identical")


if __name__ == "__main__":
	if len(sys.argv) >= 3 and sys.argv[1].startswith("--dump"):
		with contextlib.redirect_stdout(io.StringIO()):
			d = dump_score(sys.argv[2]) if sys.argv[1] == "--dump-score" else dump_resolve(sys.argv[2])
		print(P.encode(d))
		sys.exit(0)
	test_thrust_err_ladder()
	test_layout_family_zero_ref()
	test_cli_token_and_export_refusal()
	test_fsn_tables_v2()
	test_flag_on_arm_b()
	test_fixed_cuts_parse_and_refusals()
	test_cli_fixed_cuts()
	test_flag_on_arm_c()
	test_flag_absent_is_pre_c()
	test_flag_off_is_abi87()
	print("ALL CTRL-144 arm B / B(c) (fz_err) tests passed")
