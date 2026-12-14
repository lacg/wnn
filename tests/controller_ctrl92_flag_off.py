"""CTRL-92 (ABI 72): the PRIVILEGED DAgger teacher — the cf21 FLAG-OFF pin vs the PREVIOUS build (ABI 70, the
installed wheel) on the flown l2bnm recipe (the CTRL-86 harness: G+T / l2b argv + --anchor-mass nominal, the same
shrink, the same dump), plus the flag plumbing through the wheel:
  previous: BASE_COMMIT (the parent of 43423818, CTRL-92 / ABI 72) on its own ABI-70 wheel; unless
            $CTRL92_BASE_PYTHONPATH is set it is provisioned by tests/_base_tree.py;
  this:     $CTRL92_NEW_PYTHONPATH (default <repo>/src on the installed wheel).

  1. flag off == the previous build: feature names, fitted thresholds, calibration token, resolved ctbr, every
     parsed argument the two trees share (tests/_base_tree.assert_flag_off_equal; the two new keys must resolve to False), provenance, 40 steps of features, the
     Lamarckian write-back digest after one short DAgger and the GA-search scorer rows (default device: Metal, pinned in the child).
  2. --teacher-privileged moves only what the mpcof TEACHER touches (the DAgger labels -> the train digest); the
     student's names / features / ctbr and the PID-flown calibration thresholds stay; the genome it trains scores
     the same on CPU and Metal (the student is unchanged; the teacher never runs on Metal). --teacher-drop-infeasible on the l2b training plant (every episode
     feasible) is the privileged run bit for bit.
  3. registry: KNOWN_PARAMS + flow-adapter refusal, provenance teacher_priv= (absent off), the wheel's
     RewardGatedConfigPacked / score_classical_baseline accept and refuse the new kwargs.

Run: PYTHONPATH=src python tests/controller_ctrl92_flag_off.py   (or python -m pytest tests/<this file>)
"""

from __future__ import annotations

import _dump_protocol as P  # tests/: the child->parent dump line (WNN-12)
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import controller_ctrl86_flag_off as H  # noqa: E402  the CTRL-86 harness (argv, shrink, dump)
from _base_tree import assert_flag_off_equal, base_pythonpath  # noqa: E402
from controller_ctrl89_flag_off import previous_build_pair  # noqa: E402

L2BNM = ["--anchor-mass", "nominal"]
VARIANTS = {"off": L2BNM, "priv": L2BNM + ["--teacher-privileged"],
            "drop": L2BNM + ["--teacher-privileged", "--teacher-drop-infeasible"]}
# The previous build: the parent of 43423818 (CTRL-92: privileged DAgger teacher, controller ABI 72).
BASE_COMMIT = "50565a8a"
BASE_ABI = 70
# Arguments whose resolution the dump reports in `_new`.
NEW_KEYS = ("anchor_mass", "train_motor_asym_mag", "train_motor_lag_range", "train_inertia_jitter", "train_latency_range",
            "train_mass_jitter", "train_noise_scale", "train_motor_asym_range",
            "teacher_privileged", "teacher_drop_infeasible")  # + the ABI-72 keys


def dump(variant: str) -> dict:
	H.VARIANTS = {variant: VARIANTS[variant]}
	H.NEW_KEYS = H.NEW_KEYS + NEW_KEYS
	d = H.dump(variant)
	args, ec = H._args(VARIANTS[variant])
	d["_new"] = {k: repr(getattr(args, k, None)) for k in ("teacher_privileged", "teacher_drop_infeasible")}
	d["_priv"] = repr((getattr(ec, "teacher_privileged", None), getattr(ec, "teacher_drop_infeasible", None)))
	try:
		from wnn.control.evaluator import teacher_priv_token
		if teacher_priv_token(ec):
			d["prov"] = {**d["prov"], "teacher_priv": teacher_priv_token(ec)}
	except ImportError:  # a pre-72 tree has no teacher_priv_token
		pass
	return d


def _dump_in(pythonpath: str, variant: str, cpu: bool = False) -> dict:
	# The device is pinned, never inherited: a module imported earlier in a pytest session may have set
	# WNN_CONTROLLER_GPU_EVAL=0 for the whole session (the GPU-vs-CPU checks would then compare CPU with CPU).
	env = dict(os.environ, PYTHONPATH=pythonpath, WNN_CONTROLLER_GPU_EVAL="0" if cpu else "1")
	r = subprocess.run([sys.executable, os.path.abspath(__file__), "--dump", variant], env=env,
	                   capture_output=True, text=True, cwd="/tmp")
	if r.returncode != 0:
		raise RuntimeError(f"{variant} @ {pythonpath}: rc={r.returncode}\n{r.stderr[-3000:]}")
	return P.decode_last_line(r.stdout)


def _new_pythonpath() -> str:
	return os.environ.get("CTRL92_NEW_PYTHONPATH", H._here())


def test_flag_off_is_previous_build():
	base_pp = base_pythonpath("CTRL92_BASE_PYTHONPATH", BASE_COMMIT)
	old, new = _dump_in(base_pp, "off"), _dump_in(_new_pythonpath(), "off")
	o, n = previous_build_pair(old, new, "CTRL92_BASE_ABI")
	assert o == BASE_ABI or os.environ.get("CTRL92_BASE_PYTHONPATH"), (o, BASE_ABI)
	assert set(old) == set(new)
	assert_flag_off_equal(old, new, f"off: ABI {o} vs this tree (ABI {n})")
	assert new["_priv"] == "(False, False)", new["_priv"]
	assert new["_new"] == {"teacher_privileged": "False", "teacher_drop_infeasible": "False"}, new["_new"]
	print(f"✓ flag off (l2bnm) == ABI {o} (this tree ABI {n}): names ({len(new['names'])}), thresholds "
	      f"({len(new['thresholds'])}), token, ctbr, args ({len(new['args'])}), provenance, features "
	      f"({len(new['features'])} steps), train digest {new['train_digest']}, scorer rows "
	      f"{new['scorer_rows'][0]['mean_attitude_error_deg']}; both new flags False")


def test_privileged_moves_the_teacher_only():
	pp = _new_pythonpath()
	off, gpu, cpu = _dump_in(pp, "off"), _dump_in(pp, "priv"), _dump_in(pp, "priv", cpu=True)
	# The calibration sampler flies the PID reference (no privileged law): the thresholds stay.
	for key in ("names", "token", "ctbr", "features", "thresholds"):
		assert gpu[key] == off[key], f"--teacher-privileged moved {key} (student / PID-flown calibration)"
	assert gpu["train_digest"] != off["train_digest"], "--teacher-privileged did not move the DAgger labels — dead plumbing"
	assert gpu["thresholds"] == cpu["thresholds"] and gpu["train_digest"] == cpu["train_digest"]
	for k in ("mean_attitude_error_deg", "stable_rate", "mean_altitude_error_m"):
		g, c = float(gpu["scorer_rows"][0][k]), float(cpu["scorer_rows"][0][k])
		assert abs(g - c) <= max(1e-3, 2e-2 * abs(c)), f"search row {k}: gpu {g} cpu {c}"
	assert gpu["prov"] == {**off["prov"], "teacher_priv": "privileged"}, gpu["prov"]
	drop = _dump_in(pp, "drop", cpu=True)
	for key in H.BEHAVIOUR:
		if key != "prov":
			assert drop[key] == cpu[key], f"--teacher-drop-infeasible dropped a feasible l2b episode ({key} moved)"
	assert drop["prov"]["teacher_priv"] == "privileged+drop_infeasible", drop["prov"]
	print(f"✓ --teacher-privileged: student names / features / ctbr + PID-flown thresholds unchanged; train digest moves "
	      f"({cpu['train_digest']}); search err gpu {float(gpu['scorer_rows'][0]['mean_attitude_error_deg']):.4f} "
	      f"cpu {float(cpu['scorer_rows'][0]['mean_attitude_error_deg']):.4f} (off "
	      f"{float(off['scorer_rows'][0]['mean_attitude_error_deg']):.4f}); + --teacher-drop-infeasible == privileged "
	      "on the all-feasible l2b plant")


def test_registry_provenance_wheel():
	from wnn.ram.experiments.params import KNOWN_PARAMS
	from wnn.control.flow_adapter import controller_spec_from_params
	from wnn.control.provenance import collect_provenance
	import wnn.control._accel as ra
	keys = ("controller_teacher_privileged", "controller_teacher_drop_infeasible")
	assert set(keys) <= KNOWN_PARAMS
	for key in keys:
		try:
			controller_spec_from_params({key: True})
		except ValueError as e:
			assert "not built" in str(e), e
		else:
			raise AssertionError(f"{key}: the flow adapter did not refuse it")
	assert "teacher_priv=privileged " in collect_provenance("x", teacher_priv="privileged").line()
	assert "teacher_priv" not in collect_provenance("x").line()
	assert int(ra.require_accel().ABI_VERSION) == int(ra.EXPECTED_ABI) >= 72, (ra.EXPECTED_ABI,)
	base = dict(translation=True, af_mass=0.0393, af_k_thrust=0.2, motor_lag_s=0.2, dist_enabled=True, teacher=4)
	cfg = ra.RewardGatedConfigPacked(**base, teacher_privileged=True, teacher_drop_infeasible=True)
	assert cfg.teacher_privileged and cfg.teacher_drop_infeasible
	off = ra.RewardGatedConfigPacked()
	assert (off.teacher_privileged, off.teacher_drop_infeasible) == (False, False)
	for bad, why in (({**base, "teacher_drop_infeasible": True}, "drop without privileged"),
	                 ({**base, "dist_enabled": False, "teacher_privileged": True}, "no weather"),
	                 ({**base, "translation": False, "teacher_privileged": True}, "no translation"),
	                 ({**base, "teacher_privileged": True, "teacher": 0}, "a pid teacher")):
		try:
			ra.RewardGatedConfigPacked(**bad)
		except ValueError:
			pass
		else:
			raise AssertionError(why)
	print(f"✓ KNOWN_PARAMS + flow-adapter refusal, provenance teacher_priv= (absent off), wheel ABI {ra.EXPECTED_ABI} "
	      "RewardGatedConfigPacked(teacher_privileged=, teacher_drop_infeasible=) accepted / refused")


if __name__ == "__main__":
	if len(sys.argv) == 3 and sys.argv[1] == "--dump":
		import contextlib, io
		with contextlib.redirect_stdout(io.StringIO()):
			d = dump(sys.argv[2])
		print(P.encode(d))
		sys.exit(0)
	test_registry_provenance_wheel()
	test_flag_off_is_previous_build()
	test_privileged_moves_the_teacher_only()
	print("\nCTRL-92: cf21 flag-off pin vs the previous build + privileged-teacher plumbing passed.")
