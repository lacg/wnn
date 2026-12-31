"""CTRL-170 heading arm: RewardWriteTrainer whose R3 iteration carries heading_weight, and rate_weight when set (heading_reward_config.py).

Only the TRAINING reward moves. The greedy learning curve and the VAL sf_return stay SimpleFlight's return, so they compare
with the plain R3 runs number for number.

CTRL-186: with config.patience the run may stop before config.iterations (return_patience.py); `on_compare` is called once, at
config.compare_at, with the memory as it then stands. Neither touches the iterations themselves.

CTRL-211: config.start_tilt_deg = the tilted starts of every config.start_tilt_every-th iteration; the seeds and every other draw stay.
"""
import dataclasses
import math
from functools import partial
from types import SimpleNamespace

from wnn.control.reward_write_trainer import RewardWriteTrainer
from wnn.control_bench.teacher_free.return_patience import ReturnPatience


class _PatienceOut(Exception):
	"""Ends the base trainer's loop between two iterations."""


class HeadingRewardTrainer(RewardWriteTrainer):
	def __init__(self, controller, packed_cfg, config, log=print):
		if config.start_yaw_deg is not None:
			packed_cfg.max_initial_yaw_rad = math.radians(float(config.start_yaw_deg))
		if config.train_mass_range is not None:
			if not hasattr(packed_cfg, "set_train_mass_range"):
				raise SystemExit("heading arm: this ram_controller wheel has no uneven training mass range (TRAIN_MASS_RANGE)")
			packed_cfg.set_train_mass_range(*(float(v) for v in config.train_mass_range))
		if config.train_lag_delay_trade:
			if not hasattr(packed_cfg, "set_train_lag_delay_trade"):
				raise SystemExit("heading arm: this ram_controller wheel cannot trade the training lag against the delay (TRAIN_LAG_DELAY_TRADE)")
			packed_cfg.set_train_lag_delay_trade()
		if config.ordinary_day is not None:
			from wnn.control_bench.ordinary_day.cells import CONDITIONS
			packed_cfg.set_ordinary_day(CONDITIONS[config.ordinary_day].fields(wear_per_flight=True))
		super().__init__(controller, packed_cfg, config, log=log)
		self.patience = ReturnPatience(config.patience, config.patience_gain_pct, log=log) if config.patience else None
		self.on_compare = None
		self.tilted = dataclasses.replace(config, tilt_deg=float(config.start_tilt_deg)) if config.start_tilt_deg is not None else None
		self.out_of_patience = False

	def greedy(self, label: int) -> dict:
		row = super().greedy(label)
		if label == self.config.compare_at and self.on_compare is not None:
			self.on_compare()
		if self.patience is not None and self.patience.stop_after(label, row["greedy_return"]):
			self.out_of_patience = True
		return row

	def step(self, it: int) -> dict:
		if self.out_of_patience and it >= int(self.config.compare_at or 0):
			raise _PatienceOut
		return super().step(it)

	def _accumulate(self, it: int, eps: float):
		if self.tilted is None or not self.config.flies_tilted(it):
			return super()._accumulate(it, eps)
		own, self.config = self.config, self.tilted
		try:
			return {**super()._accumulate(it, eps), "start_tilt_deg": self.tilted.tilt_deg}   # the history's mark of a tilted iteration
		finally:
			self.config = own

	def train(self) -> list:
		try:
			return super().train()
		except _PatienceOut:
			self.log(f"[rw] out of patience: stopped after {len(self.history)} of at most {self.config.iterations} it")
			return self.history

	def _ra(self):
		ra = super()._ra()
		if not getattr(ra, "R3_HEADING", False):
			raise SystemExit("heading arm: this ram_controller wheel has no heading term (R3_HEADING)")
		extra = dict(heading_weight=float(self.config.heading_weight))
		if self.config.heading_half_deg is not None:
			if not getattr(ra, "R3_HEADING_HALF", False):
				raise SystemExit("heading arm: this ram_controller wheel has no half-anchored heading term (R3_HEADING_HALF)")
			extra["heading_half"] = math.radians(float(self.config.heading_half_deg))
		if self.config.binary_credit != "window":
			if not getattr(ra, "R3_BINARY_CREDIT", False):
				raise SystemExit("heading arm: this ram_controller wheel has no binary_credit (R3_BINARY_CREDIT)")
			extra["binary_credit"] = self.config.binary_credit
		if self.config.rate_weight:
			if not getattr(ra, "R3_RATE", False):
				raise SystemExit("heading arm: this ram_controller wheel has no roll/pitch-rate term (R3_RATE)")
			extra.update(rate_weight=float(self.config.rate_weight), rate_half=float(self.config.rate_half))
			if self.config.rate_against != "rest":
				if not getattr(ra, "R3_RATE_PATH", False):
					raise SystemExit("heading arm: this ram_controller wheel cannot measure the rate against the path (R3_RATE_PATH)")
				extra["rate_against"] = self.config.rate_against
		if self.config.near_weight:
			if not getattr(ra, "R3_NEAR", False):
				raise SystemExit("heading arm: this ram_controller wheel has no near-path term (R3_NEAR)")
			extra.update(near_weight=float(self.config.near_weight), near_half=float(self.config.near_half_m))
		if self.config.lean_weight:
			if not getattr(ra, "R3_LEAN", False):
				raise SystemExit("heading arm: this ram_controller wheel has no lean term (R3_LEAN)")
			extra.update(lean_weight=float(self.config.lean_weight), lean_half=math.radians(float(self.config.lean_half_deg)))
		names = ("RewardEvidenceLedger", "output_bank_asymmetry")
		return SimpleNamespace(**{n: getattr(ra, n) for n in names},
		                       reward_write_iteration_bank=partial(ra.reward_write_iteration_bank, **extra))


__all__ = ["HeadingRewardTrainer"]
