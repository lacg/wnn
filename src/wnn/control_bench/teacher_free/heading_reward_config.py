"""CTRL-170 heading arm: R3's trainer knobs plus the weight of the heading term in the training reward.

SimpleFlight's reward (controller/sf_reward.rs) pays position, uprightness and a low yaw rate, not the heading. The arm adds
heading_weight * exp(-|heading|), gated by the position term (sf_reward.rs `heading_reward`); 0 = the declared R3. It lives
here, not in wnn.control, because src/wnn/control is pinned while the CTRL-167 paper set flies.
"""
from dataclasses import dataclass

from wnn.control.reward_write_config import RewardWriteConfig


@dataclass(frozen=True)
class HeadingRewardConfig(RewardWriteConfig):
	heading_weight: float = 0.0

	def __post_init__(self):
		super().__post_init__()
		if not 0.0 < float(self.heading_weight) < float("inf"):
			raise ValueError(f"heading arm: heading_weight {self.heading_weight} must be finite and > 0 (0 = plain R3: RewardWriteConfig)")
		if not self.perturb:
			raise ValueError(f"heading arm: only R3 carries the heading term, not arm {self.arm!r}")


__all__ = ["HeadingRewardConfig"]
