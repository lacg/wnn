"""CTRL-170 heading arm: RewardWriteTrainer whose R3 iteration carries heading_weight (heading_reward_config.py).

Only the TRAINING reward moves. The greedy learning curve and the VAL sf_return stay SimpleFlight's return, so they compare
with the plain R3 runs number for number.
"""
import math
from functools import partial
from types import SimpleNamespace

from wnn.control.reward_write_trainer import RewardWriteTrainer


class HeadingRewardTrainer(RewardWriteTrainer):
	def __init__(self, controller, packed_cfg, config, log=print):
		if config.start_yaw_deg is not None:
			packed_cfg.max_initial_yaw_rad = math.radians(float(config.start_yaw_deg))
		super().__init__(controller, packed_cfg, config, log=log)

	def _ra(self):
		ra = super()._ra()
		if not getattr(ra, "R3_HEADING", False):
			raise SystemExit("heading arm: this ram_controller wheel has no heading term (R3_HEADING)")
		extra = dict(heading_weight=float(self.config.heading_weight))
		if self.config.binary_credit != "window":
			if not getattr(ra, "R3_BINARY_CREDIT", False):
				raise SystemExit("heading arm: this ram_controller wheel has no binary_credit (R3_BINARY_CREDIT)")
			extra["binary_credit"] = self.config.binary_credit
		names = ("RewardEvidenceLedger", "output_bank_asymmetry")
		return SimpleNamespace(**{n: getattr(ra, n) for n in names},
		                       reward_write_iteration_bank=partial(ra.reward_write_iteration_bank, **extra))


__all__ = ["HeadingRewardTrainer"]
