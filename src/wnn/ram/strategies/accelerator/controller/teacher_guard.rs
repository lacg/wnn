//! CTRL-147 (ABI 91): `--teacher none` — the teacher-free guarantee, by construction.
//!
//! A teacher enters the controller in exactly one way: an `optimal::Teacher` is BUILT (every
//! label, every expert-driven step, every teacher-flown calibration or universe rollout, every
//! classical-baseline score starts there). Two builders exist — `AirframeRs::teacher` (the
//! trainer's, the calibration sampler's, the CTBR regime validation's) and
//! `Teacher::from_id_with_hover` / `from_id_lagged` (the scorers', the legacy attitude path) —
//! and `TeacherBank::get_mut` in front of the first. Each calls `on_build(id)`:
//!   * id == TEACHER_NONE  -> PANIC with a loud message (a teacher-free run reached a teacher
//!     path: never a silent default). Before this guard an unknown id silently became PID
//!     (`Teacher::from_id_with_hover`'s `_` arm, `TeacherBank`'s clamp);
//!   * test builds count every build on the calling thread (`builds()`), so a test can run a
//!     whole teacher-free pipeline on one thread and assert that NO teacher was built at all —
//!     not merely that none was asked for under the NONE id.
//!
//! `teacher_free(cfg)` is the config a teacher-free pipeline flies: the NONE id, no schedule /
//! blend, no privileged teacher, the student drives, no exploration noise. The reward-write
//! trainer, its greedy evaluation, the self-flown calibration sampler and the student-driven
//! address recorder (reward_writes.rs) all apply it on entry, so any teacher call inside them
//! panics instead of training on a teacher.

use crate::dagger_train::RewardGatedConfigPacked;

/// The teacher id of a teacher-free run (Python: RewardGatedConfig.teacher = "none"). Outside
/// every real id range (0..=4) and every TeacherBank slot.
pub const TEACHER_NONE: u8 = 255;

#[cfg(test)]
thread_local! {
	static BUILDS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Called by every teacher builder. Panics on TEACHER_NONE.
#[inline]
pub(crate) fn on_build(id: u8, site: &str)
{
	#[cfg(test)]
	BUILDS.with(|b| b.set(b.get() + 1));
	if id == TEACHER_NONE
	{
		panic!(
			"CTRL-147 --teacher none: a teacher was requested ({site}) — a teacher-free pipeline reached a \
			 teacher path (labels / teacher-flown calibration / teacher-flown recorder / classical baseline). \
			 Refused loudly: never a silent PID default."
		);
	}
}

/// TEST-ONLY: teacher builds on THIS thread so far.
#[cfg(test)]
pub(crate) fn builds() -> u64
{
	BUILDS.with(|b| b.get())
}

/// The teacher-free version of a training config (module doc).
pub(crate) fn teacher_free(cfg: &RewardGatedConfigPacked) -> RewardGatedConfigPacked
{
	let mut c = cfg.clone();
	c.teacher = TEACHER_NONE;
	c.teacher_schedule.clear();
	c.teacher_blend.clear();
	c.teacher_privileged = false;
	c.teacher_drop_infeasible = false;
	c.expert_drives = false;
	c.explore_eps = 0.0;
	c
}

#[cfg(test)]
mod tests
{
	use super::*;

	#[test]
	fn teacher_none_panics_at_every_builder()
	{
		let cfg = crate::abi38_pins::prod_cfg(0.0, 4);
		let free = teacher_free(&cfg);
		assert_eq!(free.teacher, TEACHER_NONE);
		assert!(!free.teacher_privileged && !free.expert_drives && free.teacher_schedule.is_empty() && free.teacher_blend.is_empty());
		let af = crate::dagger_train::AirframeRs::from_cfg(&free);
		let msg = |r: std::thread::Result<()>| -> String {
			let e = r.expect_err("a NONE teacher was built");
			e.downcast_ref::<String>().cloned().unwrap_or_default()
		};
		let m = msg(std::panic::catch_unwind(|| {
			let _ = af.teacher(TEACHER_NONE);
		}));
		assert!(m.contains("--teacher none"), "{m}");
		// the bank used to CLAMP an unknown id to PID — NONE must not be clamped
		let m = msg(std::panic::catch_unwind(|| {
			let mut bank = crate::dagger_train::TeacherBank::new(af);
			let _ = bank.get_mut(TEACHER_NONE);
		}));
		assert!(m.contains("--teacher none"), "{m}");
		// the scorer-side builder: its `_` arm used to fall back to PID
		let m = msg(std::panic::catch_unwind(|| {
			let _ = crate::optimal::Teacher::from_id(TEACHER_NONE, 0.001, 0.046, 2.0e-8, 0.05, [1.66e-5, 1.66e-5, 2.93e-5], 9.81);
		}));
		assert!(m.contains("--teacher none"), "{m}");
		// a real id still builds, and is counted
		let before = builds();
		let _ = af.teacher(4);
		assert!(builds() > before);
	}
}
