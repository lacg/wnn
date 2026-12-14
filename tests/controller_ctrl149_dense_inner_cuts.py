"""CTRL-149 A1 (--dense-inner-cuts), Python side (no wheel change: the ladder is fitted in Python).

  * flag OFF is today's TWTM, measured across two source trees on the SAME wheel: for the flown TWTM s1 recipe
    (save paths dropped) the fitted thresholds, the calibration token, the resolved ctbr dict and every parsed
    argument are EQUAL between $CTRL149_BASE_PYTHONPATH (the CTRL-148 tree, origin/ctrl148-precision) and this tree;
  * flag ON ('gyro_xy=0.026:0.08:0.25:0.8,tilt=0.2:0.45:1.2') moves the gyro_x / gyro_y / roll_err / pitch_err
    blocks ONLY: gyro inner 4 pairs exactly +-(0.026, 0.08, 0.25, 0.80) rad/s and its 5th (quantile) pair UNCHANGED
    (the last fixed cut is still 0.80); tilt inner 3 pairs exactly +-(0.20, 0.45, 1.2) deg, its 2 quantile pairs
    re-fitted beyond 1.2 deg and still increasing; same 37 rows x 10 cuts; provenance appends ',inner:...';
  * parse / refusals (unknown group, non-increasing, count change, ladder off); registry knows the key, the
    dashboard adapter refuses it (phased_ga-only).

Run: CTRL149_BASE_PYTHONPATH=<ctrl148 src> PYTHONPATH=<site94>:src python tests/controller_ctrl149_dense_inner_cuts.py
"""

from __future__ import annotations

import _dump_protocol as P  # tests/: the child->parent dump line (WNN-12)
import math
import os
import shlex
import subprocess
import sys

import numpy as np

# The flown TWTM s1 argv (logs/controller/ctrl48/C-S2-d_wposx2_a89_..._trpl2h5otb10twtm_full_s1.out), deduped, saves dropped.
TWTM_ARGV = "--levels 16 --lamarckian --max-cells-strict --conns-gens 5 --conns-patience 3 --memory-gens 120 --memory-patience 2 --pop 50 --num-eval-folds 5 --check-interval 2 --magnitude-aware-patience --eval-episodes 100 --memory-eval-episodes 200 --steps 5000 --tilt 5.0 --fit-aggregation zscore --zrank-clamp 3.0 --gate-stable 0.70 --gate-err 8.0 --delta-gamma 1.0 --grid-bits 24 --grid-output-neurons 256 --test-episodes 100 --holdout-pop-sample 8 --runs 1 --memory-mode BINARY --airframe cf21_brushless --disturbance L4C --teacher mpcof --obs-peraxis-p --obs-peraxis-i --no-obs-peraxis-yaw --obs-yaw-err --obs-yaw-err-i --obs-collective-cmd --obs-alt-err --obs-vz --translation --reward-lambda-alt 0 --grid-state-neurons 0 --max-state-neurons 0 --skip-stages connections,bits,memory --max-output-neurons 512 --max-cells 1000000000 --teacher-hover derived --xy-offset 0.5 --obs-pos-err-xy --obs-vel-xy --att-err-ref tilt --neurons-gens 15 --neurons-patience 3 --eval-mem-budget auto --rotor-drag 0.78 --motor-lag-s 0.20 --output-mode ctbr --action-repeat 10 --ctbr-delta-law --delta-leak 0.7 --delta-max 0.6 --rg-gate off --fit-weight-err-sq 0.2557 --fit-weight-stable 0.2045 --fit-weight-steady 0.3580 --fit-weight-pos 0.1818 --receptive-fields axis --rf-cross 0.2 --calib-episodes 200 --drop-constant-features --test-seeds 99990101 99990102 99990103 99990104 99990105 99990106 99990107 99990108 99990109 99990110 99990111 99990112 99990113 99990114 99990115 99990116 99990117 99990118 99990119 99990120 99990121 99990122 99990123 99990124 99990125 99990126 99990127 99990128 99990129 99990130 99990131 99990132 99990133 99990134 99990135 --base-seed 31337001 --obs-att-bias-pred --write-rule vote --vote-share 0.1 --val-units 20 --select-tail p99 --yaw-centred-ladder dense --yaw-integral-leak 0.9995 --obs-tilt-ref-err --zrank-pos-floor auto --obs-yaw-from-att-est --delta-max-yaw 0.5 --ctbr-gamma 1 2 2 3 --gyro-z-ladder dense --gyro-xy-ladder dense_hold --anchor-mass nominal --teacher-privileged --teacher-drop-infeasible --pos-sensor-noise 0.001 0.01 --alt-sensor-noise 0.001 0.01 --pos-sensor-delay 10 --pos-sensor-rate 100 --alt-sensor-rate 100 --pos-sensor-drop 0.07 --track fig8 --track-T-range 3.5 20 --track-hold-frac 0.25 --track-ramp-frac 0.25 --track-ramp-s 1.0 --track-rotate --track-lead-s 0.15 --track-max-tilt-deg 40 --track-crash-m 1.0 --track-teacher ff --track-eval-T 5.5 --track-test fig8:15,5.5,3.5 --track-laps 4 --obs-vel-err-xy --obs-acc-ref-xy --track-input-range ar=0.1:7,ev=0.01:2 --track-T-dist fastmix:0.3:3.5:4.5 --alt-integral pi --input-outer-range abp=2:0.4,pos=2:0.9,vel=2:2.5,ev=2:1.5,ar=2:6.5 --obs-outer-twins gyro=0.8:4.5,att=0.15:0.65,atti=11:60,acc=0.67:1.7,vz=0.11:0.7 --bits-per-feature 10 --train-tw-tail-mix 0:1.7:0.3:2.5 --train-mass-jitter 0.38"
SPEC = "gyro_xy=0.026:0.08:0.25:0.8,tilt=0.2:0.45:1.2"
FLAG = ["--dense-inner-cuts", SPEC]
GYRO = (0.026, 0.08, 0.25, 0.80)
TILT_DEG = (0.20, 0.45, 1.2)
# WNN-18 (13/12/2026): on the merged main the base tree may predate the other default-off arms' keys too (CTRL-150
# rf_twin_share, CTRL-151 select_hold, CTRL-152 teacher_pos_omega / train_err_ref); flag-off compares the rest.
NEW_KEYS = ("dense_inner_cuts", "rf_twin_share", "select_hold", "teacher_pos_omega", "train_err_ref")


def _probe(extra: list[str]):
	"""(args, ec, spec) resolved the way phased_ga resolves a run before its grid."""
	from wnn.control import phased_ga as pg
	from wnn.control.controller_grid_search import ControllerGridSearch
	args = pg.build_arg_parser().parse_args(shlex.split(TWTM_ARGV) + extra)
	ec = pg.episode_config_from_args(args)
	args._conn_policy, args._conn_policy_min = "spread", 2
	pg.resolve_ctrl46_args(args)
	pg._resolve_ctbr(args, ec)
	args._dhat_b = None
	gs = ControllerGridSearch.__new__(ControllerGridSearch)
	gs._args, gs._ec, gs._rng_master = args, ec, np.random.default_rng(7)
	gs._valid_pairs, spec = gs._compute_valid_pairs()
	return args, ec, spec


def dump(extra: list[str]) -> dict:
	"""Everything a run's address function and resolution depend on (floats by repr)."""
	from wnn.control import phased_ga as pg
	from wnn.control.feature_layout import feature_names
	from wnn.seeds import resolve_seed_set
	args, ec, spec = _probe(extra)
	s = resolve_seed_set(base=args.base_seed, run_index=0, train=args.train_seed, test=args.test_seed, val=args.val_seed)
	thr = pg._test_thresholds(args, ec, spec, 0, s.train, use_score=True)
	public = {k: repr(v) for k, v in sorted(vars(args).items()) if not k.startswith("_") and k not in NEW_KEYS}
	return {"thresholds": [repr(float(t)) for t in thr], "names": list(feature_names(spec)),
	        "bpf": int(spec.bits_per_feature), "token": pg.calibration_from_args(args).token(),
	        "ctbr": repr(sorted(args._ctbr.items())), "args": public}


def _dump_in(pythonpath: str, extra: list[str], site_env: str = "CTRL149_SITE") -> dict:
	# WNN-18: CTRL149_BASE_SITE (default = CTRL149_SITE) lets the base tree run on its own ABI's wheel.
	site = os.environ.get(site_env) or os.environ.get("CTRL149_SITE", "")
	env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (site, pythonpath) if p))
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


def test_parse_and_refusals():
	from wnn.control.dense_inner_cuts import DenseInnerCuts
	from wnn.control.threshold_calibration import ThresholdCalibration
	c = DenseInnerCuts.parse(SPEC)
	assert c.cuts_for("gyro_x") == GYRO and c.cuts_for("v_x") is None
	assert np.allclose(c.cuts_for("pitch_err"), [math.radians(d) for d in TILT_DEG])
	assert c.token() == "gyro_xy=0.026:0.08:0.25:0.8+tilt=0.2:0.45:1.2"
	for bad in ("yaw=0.1:0.2", "gyro_xy=0.08:0.026:0.25:0.8", "gyro_xy=0:0.08", "gyro_xy", "gyro_xy=0.1,gyro_xy=0.2",
	            "tilt=0.2:x"):
		try:
			DenseInnerCuts.parse(bad)
		except ValueError:
			continue
		raise AssertionError(f"accepted {bad!r}")
	try:
		c.override("gyro_x", (0.004, 0.013, 0.026))   # count change
	except ValueError:
		pass
	else:
		raise AssertionError("accepted a count change")
	try:
		c.override("gyro_x", None)                     # not on a dense ladder
	except ValueError:
		pass
	else:
		raise AssertionError("accepted a row off the dense ladder")
	try:
		ThresholdCalibration(inner_cuts=c, tilt_dense=True)   # gyro_xy ladder off
	except ValueError:
		pass
	else:
		raise AssertionError("calibration accepted inner cuts on an off ladder")
	assert ThresholdCalibration(inner_cuts=c, tilt_dense=True, gyro_xy_ladder="dense_hold").token().endswith(
		",inner:gyro_xy=0.026:0.08:0.25:0.8+tilt=0.2:0.45:1.2")
	print("✓ parse / token / refusals (unknown group, order, zero, empty, duplicate, count change, ladder off)")


def test_flag_moves_gyro_and_tilt_only():
	off, on = _dump_in(_here(), []), _dump_in(_here(), FLAG)
	assert sorted(_moved(off, on)) == ["gyro_x", "gyro_y", "pitch_err", "roll_err"], _moved(off, on)
	b_off, b_on = _blocks(off), _blocks(on)
	assert len(on["thresholds"]) == len(off["thresholds"]) and on["names"] == off["names"]
	for n in ("gyro_x", "gyro_y"):
		assert b_on[n][1:-1] == [-c for c in reversed(GYRO)] + list(GYRO), (n, b_on[n])
		assert b_on[n][0] == b_off[n][0] and b_on[n][-1] == b_off[n][-1], (n, "5th pair moved")
	for n in ("roll_err", "pitch_err"):
		deg = np.degrees(b_on[n])
		assert np.allclose(deg[2:8], [-1.2, -0.45, -0.2, 0.2, 0.45, 1.2]), (n, deg)
		assert np.all(np.diff(b_on[n]) > 0) and deg[-2] > 1.2, (n, deg)
	assert on["token"] == off["token"] + ",inner:gyro_xy=0.026:0.08:0.25:0.8+tilt=0.2:0.45:1.2", on["token"]
	assert on["args"] == off["args"] and on["ctbr"] == off["ctbr"], "flag ON changed another resolved setting"
	for n in ("gyro_x", "roll_err"):
		f = 1.0 if n.startswith("gyro") else 180.0 / math.pi
		print(f"  {n}: OFF +{np.round(np.array(b_off[n][5:]) * f, 4).tolist()} -> ON +{np.round(np.array(b_on[n][5:]) * f, 4).tolist()}")
	print(f"✓ --dense-inner-cuts: gyro_x/y, roll/pitch_err moved; the other {len(b_off) - 4} ladders byte-identical; "
	      f"token ...{on['token'][-60:]}")


def test_flag_off_is_twtm():
	base_pp = os.environ.get("CTRL149_BASE_PYTHONPATH")
	if not base_pp:
		raise SystemExit("set CTRL149_BASE_PYTHONPATH to the CTRL-148 (origin/ctrl148-precision) src tree")
	old, new = _dump_in(base_pp, [], "CTRL149_BASE_SITE"), _dump_in(_here(), [])
	assert set(old) == set(new)
	for key in old:
		assert old[key] == new[key], f"flag OFF: {key} moved between the CTRL-148 tree and this tree"
	print(f"✓ flag OFF == TWTM: {len(new['thresholds'])} thresholds, calib token, ctbr dict and "
	      f"{len(new['args'])} parsed arguments identical across the two trees")


def test_registry_and_adapter_refusal():
	from wnn.control.flow_adapter import _refuse_unbuilt_keys
	from wnn.ram.experiments.params import KNOWN_PARAMS
	key = "controller_dense_inner_cuts"
	assert key in KNOWN_PARAMS
	_refuse_unbuilt_keys({key: None})
	try:
		_refuse_unbuilt_keys({key: SPEC})
	except ValueError:
		print("✓ registry knows the key; the dashboard adapter refuses it (phased_ga-only)")
		return
	raise AssertionError("the dashboard adapter must refuse controller_dense_inner_cuts")


if __name__ == "__main__":
	if len(sys.argv) >= 2 and sys.argv[1] == "--dump":
		import contextlib
		import io
		with contextlib.redirect_stdout(io.StringIO()):
			d = dump(sys.argv[2:])
		print(P.encode(d))
		sys.exit(0)
	test_parse_and_refusals()
	test_registry_and_adapter_refusal()
	test_flag_moves_gyro_and_tilt_only()
	test_flag_off_is_twtm()
	print("ALL CTRL-149 dense-inner-cuts tests passed")
