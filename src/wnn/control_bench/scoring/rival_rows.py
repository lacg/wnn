"""One classical rival row on one TEST unit, captured (WNN-7: ONE rival_call; ctrl83/score_cell.py and
ctrl93/long_score.py each had one).

The two copies differed in: long_score's added a steps check and an `axes` flag; score_cell's drew `a.test_episodes`
when no cell was given (== pool_episodes(a, None), so identical). Both armed the same CTRL-110/114 sinks
(LitCapture == FailCall). Merged with BOTH checks: `axes=False` is the old call (teacher_metrics' default), and the
steps check holds for every caller by construction (the draw takes ec.steps_per_episode).
"""
import numpy as np

from wnn.control_bench.fair.hook import armed
from wnn.control_bench.scoring.capture import FailCall
from wnn.control_bench.scoring.gates import die
from wnn.control_bench.scoring.lit import lit_unit
from wnn.control_bench.scoring.published import pool_episodes


def rival_call(a, ec, unit, rv, cell=None, axes=False):
	"""(metrics dict + "lit", captured (args, kwargs), real scorer, accepted count) of one rival row on one unit;
	cell = the floored cell whose T/W selection applies (None = the call as drawn)."""
	from wnn.control import classical_baseline as CB
	_, tid, hold, est, label = rv
	hold = int(a.action_repeat) if hold is None else hold
	cap = FailCall("score_classical_baseline", cell, "rival")
	try:
		draw = CB.HoldoutDraw(seed=unit, episodes=pool_episodes(a, cell), steps=ec.steps_per_episode,
		                      eval_folds=a.num_eval_folds)
		with armed(rv[0]):
			r = CB.teacher_metrics(ec, draw, CB.TeacherFeed(use_estimator=est), tid, hold, label, axes=axes)
	finally:
		cap.restore()
	if len(cap.calls) != 1:
		die(f"rival {rv[0]} made {len(cap.calls)} scorer calls, expected 1")
	if len(cap.calls[0][0][1]) != 4 * a.test_episodes:
		die(f"rival {rv[0]} u{unit}: flew {len(cap.calls[0][0][1]) // 4} episodes, expected {a.test_episodes}")
	if int(cap.calls[0][0][3]) != int(ec.steps_per_episode):
		die(f"rival {rv[0]} u{unit}: steps {cap.calls[0][0][3]} != {ec.steps_per_episode}")
	r = {**r, "lit": lit_unit(cap.fl, cap.lit, a.test_episodes, f"rival {rv[0]} u{unit}")}
	return r, cap.calls[0], cap.real, (cap.kept[0] if cap.kept else None)


def rival_episodes(real, call, n):
	"""Per-episode (err deg, stable) by prefix differencing: e_k = k*m_k - (k-1)*m_(k-1)."""
	aa, kk = call
	q0, w0 = list(aa[1]), list(aa[2])
	per_ep = [k for k, v in kk.items() if isinstance(v, (list, tuple)) and len(v) == n]
	errs, stab, prev_e, prev_s = [], [], 0.0, 0.0
	for k in range(1, n + 1):
		kw = {**kk, **{key: list(kk[key])[:k] for key in per_ep}}
		r = real(aa[0], q0[:4 * k], w0[:3 * k], *aa[3:], **kw)
		se, ss = r[1] * k, r[0] * k
		errs.append(se - prev_e); stab.append(ss - prev_s)
		prev_e, prev_s = se, ss
	return np.array(errs), np.array(stab)
