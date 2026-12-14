"""CTRL-107 lever 1 (--track-input-range), Python side (no wheel / ABI change: the thermometer ladder is
fitted in Python, evaluator._thresholds_from_samples, and crosses PyO3 only as the flat threshold list).

  * TrackInputRange: parse / token round trip; the cuts are symmetric, strictly increasing, the innermost
    pair is exactly +-C, consecutive magnitudes share one ratio r = (B/C)^(1/h), the outermost is B/r < B
    (B = the overload point, the top of the last bin); an odd ladder adds one 0; refusals (bad spec, C >= B,
    unknown / duplicate group, a layout without the named rows);
  * flag OFF is today's TR, measured across two source trees, each on its own wheel: for the flown TR s1 argv
    (below, save paths dropped) the fitted thresholds, the calibration token, the resolved ctbr dict and every
    parsed argument are EQUAL between the pre-CTRL-107 tree on its ABI-82 wheel and this tree on the installed
    wheel;
  * flag ON moves exactly the named rows (found BY NAME) to TrackInputRange.cuts; every other row's
    thresholds are byte-identical to flag OFF; the token gains ',track:<spec>';
  * the CLI refuses a group whose rows the run lacks; the registry knows the key, the adapter refuses it.

The pre-CTRL-107 tree is BASE_COMMIT (the parent of c69da8b3, CTRL-107 lever 1; controller ABI 82); unless
$CTRL107_BASE_PYTHONPATH is set it is provisioned by tests/_base_tree.py (git archive + its own ABI-82 wheel).

Run: PYTHONPATH=src python tests/controller_ctrl107_track_input_range.py   (or python -m pytest tests/<this file>)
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

# The flown TR s1 argv (logs/controller/ctrl48/C-S2-d_wposx2_a78_..._l2bnmp_mocap_tr_full_s1.out, deduped by
# wnn.control_bench.experiment.argv_rebuild), save paths dropped.
TR_ARGV = "--levels 16 --lamarckian --max-cells-strict --conns-gens 5 --conns-patience 3 --memory-gens 120 --memory-patience 2 --pop 50 --num-eval-folds 5 --check-interval 2 --magnitude-aware-patience --eval-episodes 100 --memory-eval-episodes 200 --steps 2000 --tilt 5.0 --fit-aggregation zscore --zrank-clamp 3.0 --gate-stable 0.70 --gate-err 8.0 --delta-gamma 1.0 --grid-bits 24 --grid-output-neurons 256 --test-episodes 100 --holdout-pop-sample 8 --runs 1 --memory-mode BINARY --airframe cf21_brushless --disturbance L4C --teacher mpcof --obs-peraxis-p --obs-peraxis-i --no-obs-peraxis-yaw --obs-yaw-err --obs-yaw-err-i --obs-collective-cmd --obs-alt-err --obs-vz --translation --reward-lambda-alt 0 --grid-state-neurons 0 --max-state-neurons 0 --skip-stages connections,bits --max-output-neurons 512 --max-cells 1000000000 --teacher-hover derived --xy-offset 0.5 --obs-pos-err-xy --obs-vel-xy --att-err-ref tilt --neurons-gens 15 --neurons-patience 3 --eval-mem-budget auto --rotor-drag 0.78 --motor-lag-s 0.20 --output-mode ctbr --action-repeat 10 --ctbr-delta-law --delta-leak 0.7 --delta-max 0.6 --rg-gate off --fit-weight-err-sq 0.2557 --fit-weight-stable 0.2045 --fit-weight-steady 0.3580 --fit-weight-pos 0.1818 --receptive-fields axis --rf-cross 0.2 --calib-episodes 200 --drop-constant-features --test-seeds 99990101 99990102 99990103 99990104 99990105 99990106 99990107 99990108 99990109 99990110 99990111 99990112 99990113 99990114 99990115 99990116 99990117 99990118 99990119 99990120 99990121 99990122 99990123 99990124 99990125 99990126 99990127 99990128 99990129 99990130 99990131 99990132 99990133 99990134 99990135 --base-seed 31337001 --obs-att-bias-pred --write-rule vote --vote-share 0.1 --val-units 20 --select-tail p99 --yaw-centred-ladder dense --yaw-integral-leak 0.9995 --obs-tilt-ref-err --zrank-pos-floor auto --obs-yaw-from-att-est --delta-max-yaw 0.5 --ctbr-gamma 1 2 2 3 --gyro-z-ladder dense --gyro-xy-ladder dense_hold --anchor-mass nominal --teacher-privileged --teacher-drop-infeasible --pos-sensor-noise 0.001 0.01 --alt-sensor-noise 0.001 0.01 --pos-sensor-delay 10 --pos-sensor-rate 100 --alt-sensor-rate 100 --pos-sensor-drop 0.07 --track fig8 --track-T-range 3.5 20 --track-hold-frac 0.25 --track-ramp-frac 0.25 --track-ramp-s 1.0 --track-rotate --track-lead-s 0.15 --track-max-tilt-deg 40 --track-crash-m 1.0 --track-teacher ff --track-eval-T 5.5 --track-test fig8:15,5.5,3.5 --track-laps 4 --obs-vel-err-xy --obs-acc-ref-xy"
TR_TOKEN = "eps:200,regime:flown,ladder:quantile,yaw:dense,tilt:dense,gyroz:dense,gyroxy:dense_hold"
SPEC = "ar=0.1:7,ev=0.01:2"
ON_FLAG = ["--track-input-range", SPEC]
TRACK_ROWS = ["ev_x", "ev_y", "ar_x", "ar_y"]
# The pre-CTRL-107 tree: the parent of c69da8b3 (CTRL-107 lever 1: --track-input-range), controller ABI 82.
BASE_COMMIT = "0c3e9d1d"
NEW_KEYS = ("track_input_range",)   # absent from the pre-CTRL-107 tree's namespace
# Later keys excluded ONLY at their default (off): a non-default value stays in the identity check.
# CTRL-107 lever 2 (--track-T-dist, ABI 83): "loguniform" = off.
OFF_DEFAULT_KEYS = {"track_T_dist": "loguniform", "track_att_ref": "led"}  # CTRL-117: led = off


def _probe(extra: list[str]):
	"""(args, ec, spec) resolved the way phased_ga resolves a run before its grid."""
	from wnn.control import phased_ga as pg
	from wnn.control.controller_grid_search import ControllerGridSearch
	args = pg.build_arg_parser().parse_args(shlex.split(TR_ARGV) + extra)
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
	public = {k: repr(v) for k, v in sorted(vars(args).items()) if not k.startswith("_") and k not in NEW_KEYS
	          and not (k in OFF_DEFAULT_KEYS and v == OFF_DEFAULT_KEYS[k])}
	return {"thresholds": [repr(float(t)) for t in thr], "names": list(feature_names(spec)),
	        "bpf": int(spec.bits_per_feature), "token": pg.calibration_from_args(args).token(),
	        "ctbr": repr(sorted(args._ctbr.items())), "_passed": args_passed(pg.build_arg_parser(), shlex.split(TR_ARGV) + extra), "args": public, "_src": os.path.dirname(pg.__file__)}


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


def test_ladder_shape():
	from wnn.control.track_input_range import TrackInputRange as T
	r = T.parse(SPEC)
	assert r.token() == "ar=0.1:7+ev=0.01:2" and T.parse("ev=0.01:2,ar=0.1:7").token() == "ev=0.01:2+ar=0.1:7"
	assert r.group_of("ar_y") == (0.1, 7.0) and r.group_of("ev_x") == (0.01, 2.0) and r.group_of("e_x") is None
	assert T.parse("ar=0.1:7").features() == ("ar_x", "ar_y")
	for c, b in ((0.1, 7.0), (0.01, 2.0), (0.5, 0.6)):
		for bpf in (2, 6, 8, 10):
			x = T.cuts(c, b, bpf)
			h = bpf // 2
			assert len(x) == bpf and np.all(np.diff(x) > 0), (c, b, bpf, x)
			assert np.array_equal(x, -x[::-1]), "symmetric"
			mags = x[h:]
			assert mags[0] == c, "the innermost pair is exactly +-C"
			r_ = (b / c) ** (1.0 / h)
			assert np.allclose(mags[1:] / mags[:-1], r_), "one ratio between consecutive cuts"
			assert np.isclose(mags[-1] * r_, b) and mags[-1] < b, "B is the top of the last bin"
		x = T.cuts(c, b, 9)
		assert len(x) == 9 and x[4] == 0.0 and np.all(np.diff(x) > 0), "odd ladder: one cut at 0"
	assert np.allclose(T.cuts(0.1, 7.0, 8)[4:], [0.1, 0.2893, 0.8367, 2.42], atol=1e-4)
	assert np.allclose(T.cuts(0.01, 2.0, 8)[4:], [0.01, 0.0376, 0.1414, 0.5318], atol=1e-4)
	for bad in ("", "ar", "ar=0.1", "ar=7:0.1", "ar=0:7", "ar=0.1:0.1", "ar=-1:7", "xy=0.1:7", "ar=0.1:7,ar=0.2:7",
	            "ar=a:7", "ar=0.1:inf"):
		assert _refuses(lambda: T.parse(bad), ValueError), f"must refuse {bad!r}"
	r.check_layout(["e_x", "ev_x", "ev_y", "ar_x", "ar_y"])
	assert _refuses(lambda: r.check_layout(["e_x", "ev_x", "ev_y"]), ValueError), "ar rows missing"
	assert _refuses(lambda: T.cuts(0.1, 7.0, 1), ValueError), "bpf 1 has no pair"
	print("✓ ladder: symmetric, strictly increasing, innermost +-C, one ratio r = (B/C)^(1/h), outermost B/r; "
	      "odd adds 0; refusals; ar 0.1/0.289/0.837/2.42, ev 0.01/0.0376/0.141/0.532")


def test_calibration_token():
	from wnn.control.threshold_calibration import ThresholdCalibration
	from wnn.control.track_input_range import TrackInputRange as T
	assert ThresholdCalibration().token() == ThresholdCalibration(track_range=None).token()
	assert (ThresholdCalibration(track_range=T.parse(SPEC)).token()
	        == ThresholdCalibration().token() + ",track:ar=0.1:7+ev=0.01:2")
	print("✓ the calibration token gains ',track:<spec>' only when set")


def test_cli_refusals():
	from wnn.control import phased_ga as pg
	from wnn.control.tracking import resolve_track_args
	tr = shlex.split(TR_ARGV)
	parse = pg.build_arg_parser().parse_args
	assert parse(tr).track_input_range is None
	resolve_track_args(parse(tr + ON_FLAG))   # the TR recipe carries both row groups
	no_ar = [t for t in tr if t != "--obs-acc-ref-xy"]
	resolve_track_args(parse(no_ar + ["--track-input-range", "ev=0.01:2"]))
	for extra, argv in ((ON_FLAG, no_ar), (["--track-input-range", "ar=7:0.1"], tr), (["--track-input-range", "zz=1:2"], tr)):
		args = parse(argv + extra)
		assert _refuses(lambda: resolve_track_args(args), SystemExit), f"must refuse {extra}"
	print("✓ CLI refuses a group whose rows the run lacks (ar without --obs-acc-ref-xy) and a bad spec")


def test_registry_and_adapter_refusal():
	from wnn.control.flow_adapter import _refuse_unbuilt_keys
	from wnn.ram.experiments.params import KNOWN_PARAMS
	key = "controller_track_input_range"
	assert key in KNOWN_PARAMS, key
	_refuse_unbuilt_keys({key: None})
	assert _refuses(lambda: _refuse_unbuilt_keys({key: SPEC}), ValueError), "the adapter must refuse it"
	print("✓ registry knows controller_track_input_range; the dashboard adapter refuses it (phased_ga-only)")


def test_flag_on_moves_track_rows_only():
	from wnn.control.track_input_range import TrackInputRange as T
	off, on = _dump_in(_here(), []), _dump_in(_here(), ON_FLAG)
	assert _moved(off, on) == TRACK_ROWS, _moved(off, on)
	b = _blocks(on)
	for n, (c, bb) in (("ar_x", (0.1, 7.0)), ("ar_y", (0.1, 7.0)), ("ev_x", (0.01, 2.0)), ("ev_y", (0.01, 2.0))):
		assert b[n] == [float(x) for x in T.cuts(c, bb, on["bpf"])], (n, b[n])
	assert on["token"] == TR_TOKEN + ",track:ar=0.1:7+ev=0.01:2", on["token"]
	assert on["args"] == off["args"] and on["ctbr"] == off["ctbr"], "flag ON changed another resolved setting"
	only_ar = _dump_in(_here(), ["--track-input-range", "ar=0.1:7"])
	assert _moved(off, only_ar) == ["ar_x", "ar_y"], _moved(off, only_ar)
	bo = _blocks(off)
	print("✓ --track-input-range " + SPEC + ": exactly ev_x/ev_y/ar_x/ar_y moved; the other "
	      f"{len(bo) - 4} rows byte-identical; ar=... alone moves ar only; token {on['token']}")
	for n in TRACK_ROWS:
		print(f"    {n}: {[round(x, 3) for x in bo[n]]} -> {[round(x, 4) for x in b[n]]}")


def test_flag_off_is_tr():
	base_pp = base_pythonpath("CTRL107_BASE_PYTHONPATH", BASE_COMMIT)
	old, new = _dump_in(base_pp, []), _dump_in(_here(), [])
	assert old["_src"] != new["_src"], "both dumps imported the same source tree"
	assert set(old) == set(new)
	assert_flag_off_equal(old, new, "flag OFF vs the pre-CTRL-107 tree")
	assert new["token"] == TR_TOKEN, new["token"]
	assert new["names"][-4:] == TRACK_ROWS, new["names"][-4:]
	print(f"✓ flag OFF == TR s1: {len(old['thresholds'])} thresholds, calib token {old['token']}, ctbr dict and "
	      f"{len(old['args'])} parsed arguments identical across the two trees ({old['_src']} vs {new['_src']})")


if __name__ == "__main__":
	if len(sys.argv) >= 2 and sys.argv[1] == "--dump":
		with contextlib.redirect_stdout(io.StringIO()):
			d = dump(sys.argv[2:])
		print(P.encode(d))
		sys.exit(0)
	test_ladder_shape()
	test_calibration_token()
	test_cli_refusals()
	test_registry_and_adapter_refusal()
	test_flag_off_is_tr()
	test_flag_on_moves_track_rows_only()
	print("ALL CTRL-107 track-input-range tests passed")
