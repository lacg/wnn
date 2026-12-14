"""CTRL-92 (ABI 72): the PRIVILEGED DAgger teacher — the cf21 FLAG-OFF pin vs the PREVIOUS build (ABI 70, the
installed wheel) on the flown l2bnm recipe (the CTRL-86 harness: G+T / l2b argv + --anchor-mass nominal, the same
shrink, the same dump), plus the flag plumbing through the wheel:
  previous: $CTRL92_BASE_PYTHONPATH (the previous src tree; its wheel = the venv's installed one);
            $CTRL92_BASE_ABI pins which ABI that must be (optional; else any ABI below this tree's);
  this:     this tree with its own (built, NOT installed) wheel first on PYTHONPATH.

  1. flag off == the previous build: feature names, fitted thresholds, calibration token, resolved ctbr, every
     parsed argument (minus the two new keys, which must resolve to False), provenance, 40 steps of features, the
     Lamarckian write-back digest after one short DAgger and the GA-search scorer rows (default device).
  2. --teacher-privileged moves only what the mpcof TEACHER touches (the DAgger labels -> the train digest); the
     student's names / features / ctbr and the PID-flown calibration thresholds stay; the genome it trains scores
     the same on CPU and Metal (the student is unchanged; the teacher never runs on Metal). --teacher-drop-infeasible on the l2b training plant (every episode
     feasible) is the privileged run bit for bit.
  3. registry: KNOWN_PARAMS + flow-adapter refusal, provenance teacher_priv= (absent off), the wheel's
     RewardGatedConfigPacked / score_classical_baseline accept and refuse the new kwargs.

Run: CTRL92_BASE_PYTHONPATH=/tmp/ctrl92_base/src \\
     PYTHONPATH=/tmp/ctrl92_site:src python tests/controller_ctrl92_flag_off.py
"""

from __future__ import annotations

import _dump_protocol as P  # tests/: the child->parent dump line (WNN-12)
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import controller_ctrl86_flag_off as H  # noqa: E402  the CTRL-86 harness (argv, shrink, dump)
from controller_ctrl89_flag_off import previous_build_pair  # noqa: E402

L2BNM = ["--anchor-mass", "nominal"]
VARIANTS = {"off": L2BNM, "priv": L2BNM + ["--teacher-privileged"],
            "drop": L2BNM + ["--teacher-privileged", "--teacher-drop-infeasible"]}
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
	env = dict(os.environ, PYTHONPATH=pythonpath)
	if cpu:
		env["WNN_CONTROLLER_GPU_EVAL"] = "0"
	r = subprocess.run([sys.executable, os.path.abspath(__file__), "--dump", variant], env=env,
	                   capture_output=True, text=True, cwd="/tmp")
	if r.returncode != 0:
		raise RuntimeError(f"{variant} @ {pythonpath}: rc={r.returncode}\n{r.stderr[-3000:]}")
	return P.decode_last_line(r.stdout)


def test_flag_off_is_previous_build() -> dict:
	base_pp = os.environ.get("CTRL92_BASE_PYTHONPATH")
	if not base_pp:
		raise SystemExit("set CTRL92_BASE_PYTHONPATH to the previous build's src tree (its wheel = the venv's)")
	new_pp = os.environ.get("PYTHONPATH", H._here())
	old, new = _dump_in(base_pp, "off"), _dump_in(new_pp, "off")
	o, n = previous_build_pair(old, new, "CTRL92_BASE_ABI")
	for key in old:
		if not key.startswith("_"):
			assert old[key] == new[key], f"off: {key} moved between ABI {o} and ABI {n}"
	assert new["_priv"] == "(False, False)", new["_priv"]
	assert new["_new"] == {"teacher_privileged": "False", "teacher_drop_infeasible": "False"}, new["_new"]
	print(f"✓ flag off (l2bnm) == ABI {o} (this tree ABI {n}): names ({len(new['names'])}), thresholds "
	      f"({len(new['thresholds'])}), token, ctbr, args ({len(new['args'])}), provenance, features "
	      f"({len(new['features'])} steps), train digest {new['train_digest']}, scorer rows "
	      f"{new['scorer_rows'][0]['mean_attitude_error_deg']}; both new flags False")
	return new


def test_privileged_moves_the_teacher_only(off: dict):
	pp = os.environ.get("PYTHONPATH", H._here())
	gpu, cpu = _dump_in(pp, "priv"), _dump_in(pp, "priv", cpu=True)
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
	off = test_flag_off_is_previous_build()
	test_privileged_moves_the_teacher_only(off)
	print("\nCTRL-92: cf21 flag-off pin vs the previous build + privileged-teacher plumbing passed.")
