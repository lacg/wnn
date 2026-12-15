"""CTRL-147: `--teacher none` on the Python side — a context that makes every teacher entry point raise.

The Rust half (controller/teacher_guard.rs) panics at every teacher BUILDER on TEACHER_NONE, and the teacher-free
Rust entry points (reward_writes.rs) fly under it, so a teacher can never be built inside them. This guard closes
the Python half of the same promise for a teacher-free run (design docs/ctrl147_teacher_free_wnn_design.md §0, T1-T5):
inside `with TeacherFreeGuard():`, a call to any of

  * the DAgger / imitation trainers and their label samplers (T1): dagger_train_inplace, dagger_train_mlp,
    sample_student_features, sample_student_records, sample_imitation_records (CTRL-154), calibrate_control_gains;
  * the teacher-flown address recorder (T2): record_address_universe;
  * the teacher-flown calibration sampler (T3): sample_calibration_features (fit_calibration's "flown" /
    "train_mix" regimes reach it; regime "self" does not);
  * the classical rivals and teacher classes: score_classical_baseline, trace_classical_baseline,
    score_position_teacher, AttitudePidRs / AttitudeLqrRs / AttitudeMpcRs / AttitudeLqiRs / AttitudeMpcOfRs;
  * the teacher-trained, teacher-referenced search fitness (T4/T5): ControllerEvaluator.evaluate_batch /
    evaluate_for_adaptation (each genome is DAgger-trained, then ranked on the teacher-referenced composite)

raises TeacherCallError (loud, never a silent default) and is counted in `calls`. The SCORE-only paths stay open
(score_controllers_cpu / _metal, ControllerEvaluator.score_genomes): they fly the student and only MEASURE — the
teacher-referenced columns (stable / err / steady) are reported labelled as such, never optimised.

Patching is by module attribute (the ScorerTap pattern of control_bench): callers that reach the accelerator as
`_accel.<name>` / `ra.<name>` (every wnn.control call site does) see the guard.
"""

from __future__ import annotations

ACCEL_TEACHER_ENTRIES = (
	"dagger_train_inplace", "dagger_train_mlp", "sample_student_features", "sample_student_records", "sample_imitation_records",
	"calibrate_control_gains", "record_address_universe", "sample_calibration_features",
	"score_classical_baseline", "trace_classical_baseline", "score_position_teacher",
	"AttitudePidRs", "AttitudeLqrRs", "AttitudeMpcRs", "AttitudeLqiRs", "AttitudeMpcOfRs",
)
EVALUATOR_TEACHER_METHODS = ("evaluate_batch", "evaluate_for_adaptation")


class TeacherCallError(RuntimeError):
	"""A teacher-free run reached a teacher path."""


class TeacherFreeGuard:
	"""`with TeacherFreeGuard() as g:` — every teacher entry point raises; g.calls lists the attempts."""

	def __init__(self):
		self.calls: list = []
		self._saved: list = []

	def _blocker(self, name: str):
		def blocked(*_a, **_k):
			self.calls.append(name)
			raise TeacherCallError(f"CTRL-147 --teacher none: {name} is a teacher path (labels / teacher-flown "
			                       "calibration or recorder / classical baseline / teacher-referenced search fitness)")
		return blocked

	def _patch(self, owner, name: str, label: str) -> None:
		if hasattr(owner, name):
			self._saved.append((owner, name, getattr(owner, name)))
			setattr(owner, name, self._blocker(label))

	def __enter__(self) -> "TeacherFreeGuard":
		import wnn.control._accel as A
		from wnn.control.evaluator import ControllerEvaluator
		for name in ACCEL_TEACHER_ENTRIES:
			self._patch(A, name, f"_accel.{name}")
		for name in EVALUATOR_TEACHER_METHODS:
			self._patch(ControllerEvaluator, name, f"ControllerEvaluator.{name}")
		return self

	def __exit__(self, *exc) -> None:
		for owner, name, real in reversed(self._saved):
			setattr(owner, name, real)
		self._saved.clear()


__all__ = ["TeacherFreeGuard", "TeacherCallError", "ACCEL_TEACHER_ENTRIES", "EVALUATOR_TEACHER_METHODS"]
