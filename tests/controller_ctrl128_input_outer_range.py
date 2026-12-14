"""CTRL-128 (CTRL-127 lever 1, --input-outer-range), Python side (no wheel / ABI change: the thermometer ladder is
fitted in Python, evaluator._thresholds_from_samples, and crosses PyO3 only as the flat threshold list).

  * InputOuterRange: parse / token round trip; reach() keeps the K innermost cut pairs (and an odd ladder's middle
    cut) EXACTLY, puts the last cut of each half at +-B, spaces the moved cuts geometrically from the outermost kept
    cut (one ratio), linearly when that kept cut is on the other side of 0, and leaves a side alone whose kept cut
    already reaches B; refusals (bad spec, K < 1, B <= 0, unknown / duplicate group, K >= bpf/2, missing rows);
  * flag OFF is today's TRPL2H5, measured across two source trees, each on its own wheel: for the flown TRPL2H5 s1
    argv (below, save paths dropped) the fitted thresholds, the calibration token, the resolved ctbr dict and every
    parsed argument are EQUAL between BASE_COMMIT (the tree before CTRL-128) and this tree (assert_flag_off_equal);
  * flag ON moves exactly the named rows (found BY NAME): each moved row is reach(its flag-off ladder), so its K
    inner pairs are byte-identical to flag OFF; every other row is byte-identical; the token gains ',outer:<spec>';
  * the CLI refuses a group whose rows the run lacks and a K that leaves nothing to move; the registry knows the
    key, the dashboard adapter refuses it (phased_ga-only).

Run: PYTHONPATH=src python tests/controller_ctrl128_input_outer_range.py   (or python -m pytest tests/<this file>)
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

# The flown TRPL2H5 s1 argv (logs/controller/ctrl48/C-S2-d_wposx2_a84_..._l2bnmp_mocap_trpl2h5_full_s1.out), save
# paths dropped.
TRPL2H5_ARGV = "--levels 16 --lamarckian --max-cells-strict --conns-gens 5 --conns-patience 3 --memory-gens 120 --memory-patience 2 --pop 50 --num-eval-folds 5 --check-interval 2 --magnitude-aware-patience --eval-episodes 100 --memory-eval-episodes 200 --steps 5000 --tilt 5.0 --fit-aggregation zscore --zrank-clamp 3.0 --gate-stable 0.70 --gate-err 8.0 --delta-gamma 1.0 --grid-bits 24 --grid-output-neurons 256 --test-episodes 100 --holdout-pop-sample 8 --runs 1 --memory-mode BINARY --airframe cf21_brushless --disturbance L4C --teacher mpcof --obs-peraxis-p --obs-peraxis-i --no-obs-peraxis-yaw --obs-yaw-err --obs-yaw-err-i --obs-collective-cmd --obs-alt-err --obs-vz --translation --reward-lambda-alt 0 --grid-state-neurons 0 --max-state-neurons 0 --skip-stages connections,bits --max-output-neurons 512 --max-cells 1000000000 --teacher-hover derived --xy-offset 0.5 --obs-pos-err-xy --obs-vel-xy --att-err-ref tilt --neurons-gens 15 --neurons-patience 3 --eval-mem-budget auto --rotor-drag 0.78 --motor-lag-s 0.20 --output-mode ctbr --action-repeat 10 --ctbr-delta-law --delta-leak 0.7 --delta-max 0.6 --rg-gate off --fit-weight-err-sq 0.2557 --fit-weight-stable 0.2045 --fit-weight-steady 0.3580 --fit-weight-pos 0.1818 --receptive-fields axis --rf-cross 0.2 --calib-episodes 200 --drop-constant-features --test-seeds 99990101 99990102 99990103 99990104 99990105 99990106 99990107 99990108 99990109 99990110 99990111 99990112 99990113 99990114 99990115 99990116 99990117 99990118 99990119 99990120 99990121 99990122 99990123 99990124 99990125 99990126 99990127 99990128 99990129 99990130 99990131 99990132 99990133 99990134 99990135 --base-seed 31337001 --obs-att-bias-pred --write-rule vote --vote-share 0.1 --val-units 20 --select-tail p99 --yaw-centred-ladder dense --yaw-integral-leak 0.9995 --obs-tilt-ref-err --zrank-pos-floor auto --obs-yaw-from-att-est --delta-max-yaw 0.5 --ctbr-gamma 1 2 2 3 --gyro-z-ladder dense --gyro-xy-ladder dense_hold --anchor-mass nominal --teacher-privileged --teacher-drop-infeasible --pos-sensor-noise 0.001 0.01 --alt-sensor-noise 0.001 0.01 --pos-sensor-delay 10 --pos-sensor-rate 100 --alt-sensor-rate 100 --pos-sensor-drop 0.07 --track fig8 --track-T-range 3.5 20 --track-hold-frac 0.25 --track-ramp-frac 0.25 --track-ramp-s 1.0 --track-rotate --track-lead-s 0.15 --track-max-tilt-deg 40 --track-crash-m 1.0 --track-teacher ff --track-eval-T 5.5 --track-test fig8:15,5.5,3.5 --track-laps 4 --obs-vel-err-xy --obs-acc-ref-xy --track-input-range ar=0.1:7,ev=0.01:2 --track-T-dist fastmix:0.3:3.5:4.5 --alt-integral pi"
TRPL2H5_TOKEN = "eps:200,regime:flown,ladder:quantile,yaw:dense,tilt:dense,gyroz:dense,gyroxy:dense_hold,track:ar=0.1:7+ev=0.01:2"
SPEC = "abp=2:0.4,pos=2:0.9,vel=2:2.5,ev=2:1.5,ar=2:6.5"
ON_FLAG = ["--input-outer-range", SPEC]
ROWS = ["e_x", "e_y", "v_x", "v_y", "abp_r", "abp_p", "ev_x", "ev_y", "ar_x", "ar_y"]   # layout order
# The tree before CTRL-128 (controller ABI 85).
BASE_COMMIT = "1ca337f4"


def _probe(extra: list[str]):
	"""(args, ec, spec) resolved the way phased_ga resolves a run before its grid."""
	from wnn.control import phased_ga as pg
	from wnn.control.controller_grid_search import ControllerGridSearch
	args = pg.build_arg_parser().parse_args(shlex.split(TRPL2H5_ARGV) + extra)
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


def dump(extra: list[str]) -> dict:
	"""Everything a run's address function and resolution depend on, JSON-exact (floats by repr)."""
	from wnn.control import phased_ga as pg
	from wnn.control.feature_layout import feature_names
	from wnn.seeds import resolve_seed_set
	args, ec, spec = _probe(extra)
	s = resolve_seed_set(base=args.base_seed, run_index=0, train=args.train_seed, test=args.test_seed, val=args.val_seed)
	thr = pg._test_thresholds(args, ec, spec, 0, s.train, use_score=True)
	public = {k: repr(v) for k, v in sorted(vars(args).items()) if not k.startswith("_")}
	passed = args_passed(pg.build_arg_parser(), shlex.split(TRPL2H5_ARGV) + extra)
	return {"thresholds": [repr(float(t)) for t in thr], "names": list(feature_names(spec)),
	        "bpf": int(spec.bits_per_feature), "token": pg.calibration_from_args(args).token(),
	        "ctbr": repr(sorted(args._ctbr.items())), "_passed": passed, "args": public,
	        "_src": os.path.dirname(pg.__file__)}


def _dump_in(pythonpath: str, extra: list[str]) -> dict:
	env = dict(os.environ, PYTHONPATH=pythonpath)
	r = subprocess.run([sys.executable, os.path.abspath(__file__), "--dump", *extra], env=env,
	                   capture_output=True, text=True, cwd="/tmp")
	if r.returncode != 0:
		raise RuntimeError(f"dump @ {pythonpath}: rc={r.returncode}\n{r.stderr[-3000:]}")
	return P.decode_last_line(r.stdout)


def _here() -> str:
	return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def _blocks(d: dict) -> dict:
	bpf = d["bpf"]
	return {n: [float(t) for t in d["thresholds"][i * bpf:(i + 1) * bpf]] for i, n in enumerate(d["names"])}


def _moved(off: dict, on: dict) -> list[str]:
	b_off, b_on = _blocks(off), _blocks(on)
	return [n for n in b_off if b_off[n] != b_on[n]]


def _refuses(fn, exc) -> bool:
	try:
		fn()
	except exc:
		return True
	return False


def _check_reach(base, keep: int, bound: float) -> np.ndarray:
	"""reach() of one ladder, with every structural property asserted."""
	from wnn.control.input_outer_range import InputOuterRange as R
	c = np.asarray(base, dtype=float)
	x = R.reach(c, keep, bound)
	n = len(c) // 2 - keep
	assert len(x) == len(c) and np.all(np.diff(x) > 0), (c, keep, bound, x)
	assert np.array_equal(x[n:len(c) - n], c[n:len(c) - n]), "the K inner pairs (+ an odd middle) are kept exactly"
	return x


def test_reach_shape():
	from wnn.control.input_outer_range import InputOuterRange as R
	c = np.array([-0.1, -0.0359, -0.0121, -0.00211, 0.00236, 0.0128, 0.0382, 0.0981])   # TRPL2H5 s1 abp_r
	x = _check_reach(c, 2, 0.4)
	assert x[0] == -0.4 and x[-1] == 0.4, "the last cut of each half is +-B"
	assert np.isclose(x[-2] / c[-3], 0.4 / x[-2]) and np.isclose(x[1] / c[2], -0.4 / x[1]), "one ratio per side"
	x1 = _check_reach(c, 1, 0.4)
	assert np.allclose(x1[5:] / x1[4:7], (0.4 / c[4]) ** (1 / 3)), "K=1: three geometric cuts per side"
	odd = np.array([-0.3, -0.1, -0.01, 0.0, 0.02, 0.1, 0.25])
	xo = _check_reach(odd, 1, 1.0)
	assert xo[3] == 0.0 and xo[0] == -1.0 and xo[-1] == 1.0, "odd ladder: middle cut kept, ends at +-B"
	skew = np.array([-0.226, -0.125, -0.0757, -0.0371, -0.00233, 0.0425, 0.0898, 0.171])   # e_x s1: both inner cuts < 0
	xs = _check_reach(skew, 1, 0.9)
	assert np.allclose(np.diff(xs[4:]), np.diff(xs[4:])[0]) and xs[-1] == 0.9, "upper kept cut < 0: linear to +B"
	assert np.isclose(xs[2] / xs[3], xs[1] / xs[2]) and xs[0] == -0.9, "lower kept cut < 0: geometric to -B"
	wide = np.array([-2.0, -1.0, -0.5, -0.1, 0.1, 0.5, 1.0, 2.0])
	xw = _check_reach(wide, 2, 0.4)
	assert np.array_equal(xw, wide), "a side whose kept cut already reaches B keeps its base outer cuts"
	assert _refuses(lambda: R.reach(c, 4, 0.4), ValueError), "K = bpf/2 leaves nothing to move"
	print("✓ reach: K inner pairs (+ odd middle) kept exactly, last cut +-B, one ratio per side, linear across 0, "
	      "a side already past B untouched")


def test_spec_parse_and_refusals():
	from wnn.control.input_outer_range import InputOuterRange as R
	r = R.parse(SPEC)
	assert r.token() == "abp=2:0.4+pos=2:0.9+vel=2:2.5+ev=2:1.5+ar=2:6.5"
	assert r.group_of("abp_p") == (2, 0.4) and r.group_of("e_y") == (2, 0.9) and r.group_of("roll_err") is None
	assert sorted(r.features()) == sorted(ROWS)
	for bad in ("", "abp", "abp=2", "abp=0:0.4", "abp=-1:0.4", "abp=2:0", "abp=2:-1", "abp=2:inf", "abp=1.5:0.4",
	            "zz=2:1", "abp=2:0.4,abp=1:0.3", "abp=x:0.4"):
		assert _refuses(lambda: R.parse(bad), ValueError), f"must refuse {bad!r}"
	r.check_bpf(8)
	R.parse("abp=4:0.4").check_bpf(10)
	assert _refuses(lambda: R.parse("abp=4:0.4").check_bpf(8), ValueError), "K=4 of 8 cuts moves nothing"
	r.check_layout(ROWS + ["roll_err"])
	assert _refuses(lambda: r.check_layout([n for n in ROWS if n != "abp_p"]), ValueError), "abp rows missing"
	print("✓ spec: parse / token round trip; refusals (bad spec, K < 1, B <= 0, unknown / duplicate group, "
	      "K >= bpf/2, missing rows)")


def test_calibration_token():
	from wnn.control.input_outer_range import InputOuterRange as R
	from wnn.control.threshold_calibration import ThresholdCalibration
	assert ThresholdCalibration().token() == ThresholdCalibration(outer_range=None).token()
	assert (ThresholdCalibration(outer_range=R.parse(SPEC)).token()
	        == ThresholdCalibration().token() + ",outer:abp=2:0.4+pos=2:0.9+vel=2:2.5+ev=2:1.5+ar=2:6.5")
	print("✓ the calibration token gains ',outer:<spec>' only when set")


def test_cli_refusals():
	from wnn.control import phased_ga as pg
	from wnn.control.input_outer_range import resolve_input_outer_range
	base = shlex.split(TRPL2H5_ARGV)
	parse = pg.build_arg_parser().parse_args
	assert parse(base).input_outer_range is None
	resolve_input_outer_range(parse(base + ON_FLAG))
	no_abp = [t for t in base if t != "--obs-att-bias-pred"]
	resolve_input_outer_range(parse(no_abp + ["--input-outer-range", "pos=2:0.9"]))
	for extra, argv in ((ON_FLAG, no_abp), (["--input-outer-range", "abp=4:0.4"], base),
	                    (["--input-outer-range", "zz=2:1"], base)):
		args = parse(argv + extra)
		assert _refuses(lambda: resolve_input_outer_range(args), SystemExit), f"must refuse {extra}"
	resolve_input_outer_range(parse(base + ["--bits-per-feature", "10", "--input-outer-range", "abp=4:0.4"]))
	print("✓ CLI refuses a group whose rows the run lacks (abp without --obs-att-bias-pred), K >= bpf/2, a bad spec")


def test_registry_and_adapter_refusal():
	from wnn.control.flow_adapter import _refuse_unbuilt_keys
	from wnn.ram.experiments.params import KNOWN_PARAMS
	key = "controller_input_outer_range"
	assert key in KNOWN_PARAMS, key
	_refuse_unbuilt_keys({key: None})
	assert _refuses(lambda: _refuse_unbuilt_keys({key: SPEC}), ValueError), "the adapter must refuse it"
	print("✓ registry knows controller_input_outer_range; the dashboard adapter refuses it (phased_ga-only)")


def test_flag_off_is_trpl2h5():
	base_pp = base_pythonpath("CTRL128_BASE_PYTHONPATH", BASE_COMMIT)
	old, new = _dump_in(base_pp, []), _dump_in(_here(), [])
	assert old["_src"] != new["_src"], "both dumps imported the same source tree"
	assert set(old) == set(new)
	assert_flag_off_equal(old, new, "flag OFF vs the pre-CTRL-128 tree")
	assert new["token"] == TRPL2H5_TOKEN, new["token"]
	assert [n for n in new["names"] if n in ROWS] == ROWS, new["names"]
	print(f"✓ flag OFF == TRPL2H5 s1: {len(old['thresholds'])} thresholds, calib token {old['token']}, ctbr dict and "
	      f"{len(old['args'])} parsed arguments identical across the two trees ({old['_src']} vs {new['_src']})")


def test_flag_on_moves_named_rows_only():
	from wnn.control.input_outer_range import InputOuterRange as R
	off, on = _dump_in(_here(), []), _dump_in(_here(), ON_FLAG)
	assert _moved(off, on) == ROWS, _moved(off, on)
	b_off, b_on, r = _blocks(off), _blocks(on), R.parse(SPEC)
	for n in ROWS:
		k, bound = r.group_of(n)
		assert b_on[n] == [float(x) for x in R.reach(b_off[n], k, bound)], (n, b_on[n])
		assert b_on[n][2:6] == b_off[n][2:6], f"{n}: the 2 inner pairs moved"
	assert on["token"] == TRPL2H5_TOKEN + ",outer:abp=2:0.4+pos=2:0.9+vel=2:2.5+ev=2:1.5+ar=2:6.5", on["token"]
	assert on["ctbr"] == off["ctbr"], "flag ON changed the resolved ctbr"
	moved_args = {k for k in on["args"] if on["args"][k] != off["args"][k]}
	assert moved_args == {"input_outer_range"}, moved_args
	only_abp = _dump_in(_here(), ["--input-outer-range", "abp=2:0.4"])
	assert _moved(off, only_abp) == ["abp_r", "abp_p"], _moved(off, only_abp)
	print(f"✓ --input-outer-range {SPEC}: exactly {len(ROWS)} rows moved, each = reach(flag-off ladder) with its inner "
	      f"2 pairs byte-identical; the other {len(b_off) - len(ROWS)} rows byte-identical; abp=... alone moves abp only")
	for n in ROWS:
		print(f"    {n}: {[round(x, 4) for x in b_off[n]]} -> {[round(x, 4) for x in b_on[n]]}")


if __name__ == "__main__":
	if len(sys.argv) >= 2 and sys.argv[1] == "--dump":
		with contextlib.redirect_stdout(io.StringIO()):
			d = dump(sys.argv[2:])
		print(P.encode(d))
		sys.exit(0)
	test_reach_shape()
	test_spec_parse_and_refusals()
	test_calibration_token()
	test_cli_refusals()
	test_registry_and_adapter_refusal()
	test_flag_on_moves_named_rows_only()
	test_flag_off_is_trpl2h5()
	print("ALL CTRL-128 input-outer-range tests passed")
