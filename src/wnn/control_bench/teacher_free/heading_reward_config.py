"""CTRL-170 heading arm: R3's trainer knobs plus the weight of the heading term in the training reward.

SimpleFlight's reward (controller/sf_reward.rs) pays position, uprightness and a low yaw rate, not the heading. The arm adds
heading_weight * exp(-|heading|), gated by the position term (sf_reward.rs `heading_reward`); 0 = the declared R3. It lives
here, not in wnn.control, because src/wnn/control is pinned while the CTRL-167 paper set flies.

start_yaw_deg (docs/ctrl170_prereg.md section 11): the TRAINING episodes start with a heading drawn within +- this angle; None =
the paired run's own start (+- 5 deg). The learning curve's episodes start the same way; the ladder, VAL and TEST do not move.

binary_credit (section 16): the cells a BINARY decision credits; window = the declared R3 (the levels at the present command),
bank = every cell of the bank (controller/binary_credit.rs).

train_mix (section 18): the task of the TRAINING episodes; hold = every episode a hold (the declared R3), base = the paired
run's own mix of holds and figure-8s (run_setup.setup hold=False). Learning curve too; the ladder, VAL and TEST do not move.
"""
from dataclasses import dataclass

from wnn.control.reward_write_config import RewardWriteConfig


@dataclass(frozen=True)
class HeadingRewardConfig(RewardWriteConfig):
	heading_weight: float = 0.0
	start_yaw_deg: float | None = None
	binary_credit: str = "window"
	train_mix: str = "hold"

	def __post_init__(self):
		super().__post_init__()
		if not 0.0 < float(self.heading_weight) < float("inf"):
			raise ValueError(f"heading arm: heading_weight {self.heading_weight} must be finite and > 0 (0 = plain R3: RewardWriteConfig)")
		if self.start_yaw_deg is not None and not 0.0 < float(self.start_yaw_deg) <= 180.0:
			raise ValueError(f"heading arm: start_yaw_deg {self.start_yaw_deg} must be in (0, 180] (None = the paired run's own start)")
		if self.binary_credit not in ("window", "bank"):
			raise ValueError(f"heading arm: binary_credit {self.binary_credit!r} must be window or bank")
		if self.binary_credit != "window" and self.memory_mode != "BINARY":
			raise ValueError(f"heading arm: binary_credit is BINARY's, not arm {self.arm!r}'s")
		if self.train_mix not in ("hold", "base"):
			raise ValueError(f"heading arm: train_mix {self.train_mix!r} must be hold or base")
		if not self.perturb:
			raise ValueError(f"heading arm: only R3 carries the heading term, not arm {self.arm!r}")


__all__ = ["HeadingRewardConfig"]
