"""CTRL-186: patience for a teacher-free training, on the GREEDY learning curve (fixed TRAIN draws; never VAL, never TEST).

The rule is the GA's own EarlyStoppingTracker, reused: every CHECK_EVERY iterations it is given 1 / (mean greedy return of the last
WINDOW curve points), lower = better, so its min_improvement_pct reads as "% more return". A check without that gain costs one
patience, a check with it gives one back; the run stops when patience runs out. The curve is noisy point by point (32 episodes),
hence the window.
"""
from collections import deque

from wnn.ram.strategies.connectivity.framework.early_stopping import EarlyStoppingConfig, EarlyStoppingTracker

WINDOW, CHECK_EVERY = 5, 500


class ReturnPatience:
	def __init__(self, checks: int, min_gain_pct: float, log=print):
		self.config = EarlyStoppingConfig(patience=int(checks), check_interval=1, min_improvement_pct=float(min_gain_pct))
		self.tracker = EarlyStoppingTracker(self.config, log, method_name="rw patience")
		self.points: deque = deque(maxlen=WINDOW)
		self.started = False

	def stop_after(self, it: int, greedy_return: float) -> bool:
		"""One learning-curve point; True when the run should stop here."""
		if it <= 0:
			return False
		self.points.append(float(greedy_return))
		if len(self.points) < WINDOW or it % CHECK_EVERY:
			return False
		cost = 1.0 / max(sum(self.points) / len(self.points), 1e-9)
		if not self.started:
			self.started = True
			self.tracker.reset(cost)
			return False
		return bool(self.tracker.check(it, cost))


__all__ = ["ReturnPatience", "WINDOW", "CHECK_EVERY"]
