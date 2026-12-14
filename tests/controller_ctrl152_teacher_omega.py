"""CTRL-152 (--teacher-pos-omega, controller ABI 97), Python side. The Rust side is pinned by
controller/ctrl152_teacher_omega_tests.rs (cargo test -p ram_controller --lib --no-default-features ctrl152).

  * flag OFF: the TWTM s1 recipe resolves to teacher_pos_omega None; every trainer / reference config gets NO
    `teacher_pos_omega` kwarg (the ABI-94 call, byte-identical) and the student law is (g, 1, 1, clamp);
  * flag ON (2): ONLY EpisodeConfig.teacher_pos_omega changes; the trainer config carries teacher_pos_omega = 2 with
    pos_omega (the G5 reference) still 1; the student law is (g, 2, 1, clamp); the classical rival's fields fly 2 and
    keep pos_omega_n = 1 as their reference;
  * refusals (<= 0, NaN, no horizontal channel) at argv; the registry knows the dashboard key.

Run: PYTHONPATH=<site97_ctrl152>:src python tests/controller_ctrl152_teacher_omega.py
"""

from __future__ import annotations

import contextlib
import dataclasses as dc
import io
import shlex
import sys

from controller_ctrl149_dense_inner_cuts import TWTM_ARGV

W = 2.0


def _ec(extra: list[str]):
	from wnn.control import phased_ga as pg
	from wnn.control.tracking import resolve_track_args
	args = pg.build_arg_parser().parse_args(shlex.split(TWTM_ARGV) + extra)
	with contextlib.redirect_stdout(io.StringIO()):
		resolve_track_args(args)
		ec = pg.episode_config_from_args(args)
	return args, ec


def test_off_is_byte_identical():
	from wnn.control.evaluator import _train_asym_kwargs, reference_packed_config
	_, ec = _ec([])
	assert ec.teacher_pos_omega is None
	assert "teacher_pos_omega" not in _train_asym_kwargs(ec), "flag off must add no trainer kwarg"
	assert ec.tilt_ref_shape()[1:3] == (1.0, 1.0)
	cfg = reference_packed_config(ec, "mpcof")
	assert (cfg.pos_omega, cfg.teacher_pos_omega) == (1.0, 0.0)


def test_on_moves_the_teacher_only():
	from wnn.control.evaluator import reference_packed_config
	from wnn.control_bench.scoring import indi_fixture as F
	a0, e0 = _ec([])
	a1, e1 = _ec(["--teacher-pos-omega", str(W)])
	diff = {f.name for f in dc.fields(e0) if getattr(e0, f.name) != getattr(e1, f.name)}
	assert diff == {"teacher_pos_omega"}, diff
	assert e1.tilt_ref_shape() == (e0.tilt_ref_shape()[0], W, 1.0, e0.tilt_ref_shape()[3])
	cfg = reference_packed_config(e1, "mpcof")
	assert (cfg.pos_omega, cfg.teacher_pos_omega) == (1.0, W), "teacher at W, G5 reference at 1"
	a1.test_episodes = 4
	f = F.fields(a1, e1, 99990101)
	assert (f["pos_omega_n"], f["teacher_pos_omega"]) == (1.0, W), "the rival flies W, scored on the 1 rad/s reference"


def test_option_b_selection_reference():
	"""D1 option B: --train-err-ref teacher moves the run's own G5 reference (trainer gate, GA-search / VAL / in-run
	scorers, in-run rivals) to the teacher's law; the control_bench READ resets it to the fixed law, and the own-law
	column (ALLIN_ERR_REF=own) reads it back. Python passes the omega only; Rust builds the reference."""
	import os
	from wnn.control_bench.scoring import stress_cells as C
	from wnn.control_bench.scoring import indi_fixture as F
	_, e0 = _ec(["--teacher-pos-omega", str(W)])
	a1, e1 = _ec(["--teacher-pos-omega", str(W), "--train-err-ref", "teacher"])
	assert "pos_omega" not in e0.att_ref_kwargs(), "option A: the fixed reference, byte-identical call"
	assert e1.att_ref_kwargs() == {"att_err_tilt_ref": True, "pos_omega": W}
	a1.test_episodes = 4
	f = F.fields(a1, e1, 99990101)
	assert (f["pos_omega_n"], f["teacher_pos_omega"]) == (W, W), "in-run rival: flies W, scored on W"
	os.environ.pop("ALLIN_ERR_REF", None)
	assert "pos_omega" not in C.read_err_ref(e1).att_ref_kwargs(), "THE read is on the fixed law"
	os.environ["ALLIN_ERR_REF"] = "own"
	try:
		assert C.read_err_ref(e1).att_ref_kwargs()["pos_omega"] == W and C.err_ref_tag() == "+ref-own"
		assert "pos_omega" not in C.read_err_ref(_ec([])[1]).att_ref_kwargs(), "own law of a 1 rad/s run = the fixed law"
	finally:
		os.environ.pop("ALLIN_ERR_REF", None)
	try:
		_ec(["--train-err-ref", "teacher"])
	except SystemExit:
		pass
	else:
		raise AssertionError("--train-err-ref teacher without --teacher-pos-omega must be refused (inert)")


def test_refusals_and_registry():
	from wnn.ram.experiments.params import KNOWN_PARAMS
	for bad in ("0", "-1", "nan"):
		try:
			_ec(["--teacher-pos-omega", bad])
		except SystemExit:
			continue
		raise AssertionError(f"--teacher-pos-omega {bad} must be refused")
	_, ec = _ec([])
	try:
		dc.replace(ec, teacher_pos_omega=W, max_initial_xy_offset_m=0.0).teacher_pos_omega_kwargs()
	except ValueError:
		pass
	else:
		raise AssertionError("no horizontal channel must be refused")
	assert "controller_teacher_pos_omega" in KNOWN_PARAMS and "controller_train_err_ref" in KNOWN_PARAMS


if __name__ == "__main__":
	for name, fn in list(globals().items()):
		if name.startswith("test_"):
			fn()
			print(f"ok {name}", flush=True)
	sys.exit(0)
