"""CTRL-147: the Python half of the teacher-free groundwork (needs the ABI-92 controller wheel).

  1. TeacherFreeGuard: every teacher entry point raises TeacherCallError inside the block (counted), the score-only
     scorers stay callable, and everything is restored on exit;
  2. RewardWriteConfig: the arms' eps schedules (R-Q constant floor, R-B 0.25 -> 0.05 linear), refusals;
  3. calibration regime "self" is a regime (ThresholdCalibration accepts it, the token carries it);
  4. the grid-spec refactor: ControllerGridSearch._spec delegates to grid_point_spec (one builder).
Run: python tests/control_bench_ctrl147_teacher_free_test.py   (or pytest)
"""
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import wnn.control._accel as A  # noqa: E402
from wnn.control.evaluator import ControllerEvaluator  # noqa: E402
from wnn.control.reward_write_config import RewardWriteConfig  # noqa: E402
from wnn.control.teacher_free_guard import (ACCEL_TEACHER_ENTRIES, EVALUATOR_TEACHER_METHODS,  # noqa: E402
                                            TeacherCallError, TeacherFreeGuard)
from wnn.control.threshold_calibration import CALIB_REGIMES, ThresholdCalibration  # noqa: E402


def test_guard_blocks_every_teacher_entry_and_restores():
	before = {n: getattr(A, n) for n in ACCEL_TEACHER_ENTRIES if hasattr(A, n)}
	assert len(before) == len(ACCEL_TEACHER_ENTRIES), "a guarded name is missing from the wheel"
	ev_before = {n: getattr(ControllerEvaluator, n) for n in EVALUATOR_TEACHER_METHODS}
	with TeacherFreeGuard() as g:
		for n in ACCEL_TEACHER_ENTRIES:
			try:
				getattr(A, n)()
				raise AssertionError(f"{n} did not raise")
			except TeacherCallError as e:
				assert "--teacher none" in str(e)
		for n in EVALUATOR_TEACHER_METHODS:
			try:
				getattr(ControllerEvaluator, n)(None, [])
				raise AssertionError(f"{n} did not raise")
			except TeacherCallError:
				pass
		assert len(g.calls) == len(ACCEL_TEACHER_ENTRIES) + len(EVALUATOR_TEACHER_METHODS)
		# the score-only paths and the teacher-free entry points stay open
		for n in ("score_controllers_cpu", "score_controllers_metal", "reward_write_iteration", "reward_write_greedy_eval",
		          "sample_self_flown_features", "record_student_addresses", "reward_write_iteration_accumulate"):
			assert not getattr(getattr(A, n), "__name__", "") == "blocked", n
	assert {n: getattr(A, n) for n in before} == before
	assert {n: getattr(ControllerEvaluator, n) for n in EVALUATOR_TEACHER_METHODS} == ev_before


def test_reward_write_config_schedules():
	q = RewardWriteConfig.for_arm("rq", iterations=300)
	assert q.memory_mode == "QUAD_WEIGHTED" and q.eps_at(0) == q.eps_at(299) == 0.05
	b = RewardWriteConfig.for_arm("rb", iterations=301)
	assert b.memory_mode == "BINARY"
	assert abs(b.eps_at(0) - 0.25) < 1e-12 and abs(b.eps_at(300) - 0.05) < 1e-12 and abs(b.eps_at(150) - 0.15) < 1e-12
	assert q.episode_steps(0.001) == 5000
	for bad in (dict(arm="x"), dict(arm="rq", eps_start=0.6), dict(arm="rq", iterations=0)):
		try:
			RewardWriteConfig(**bad)
			raise AssertionError(f"{bad} accepted")
		except ValueError:
			pass


def test_r2_config_arms():
	from wnn.control.reward_write_config import R2_DECLARED_ITERATIONS, gate_iterations
	q = RewardWriteConfig.for_arm("r2q")
	b = RewardWriteConfig.for_arm("r2b")
	assert q.accumulate and b.accumulate and q.memory_mode == "QUAD_WEIGHTED" and b.memory_mode == "BINARY"
	assert q.iterations == b.iterations == R2_DECLARED_ITERATIONS == gate_iterations("r2q") == 20000
	assert (q.z_commit, q.min_iters, q.diag_z, q.diag_every, q.eval_every) == (3.0, 100, 2.0, 100, 100)
	assert q.eps_at(0) == 0.05 and abs(b.eps_at(0) - 0.25) < 1e-12 and abs(b.eps_at(19999) - 0.05) < 1e-12
	assert not RewardWriteConfig.for_arm("rq").accumulate and gate_iterations("rq") == 300
	for bad in (dict(arm="rq", accumulate=True), dict(arm="r2q", accumulate=False), dict(arm="r2q", accumulate=True, min_iters=0)):
		try:
			RewardWriteConfig(**bad)
			raise AssertionError(f"{bad} accepted")
		except ValueError:
			pass
	led = A.RewardEvidenceLedger()
	assert led.cells == 0 and led.pending == 0 and led.split_half(2.0)[0] == 0


def test_calibration_regime_self():
	assert "self" in CALIB_REGIMES
	c = ThresholdCalibration(regime="self", episodes=200)
	assert "regime:self" in c.token() and c.mix_tilts_deg() == []


def test_grid_spec_single_builder():
	from wnn.control import controller_grid_search as G
	src = inspect.getsource(G.ControllerGridSearch._spec)
	assert "grid_point_spec(self._args, self._ec, sn, b, ob, on)" in src


if __name__ == "__main__":
	for name, fn in list(globals().items()):
		if name.startswith("test_"):
			fn()
			print(f"ok {name}")
