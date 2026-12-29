"""CTRL-170 heading arm: R3's trainer knobs plus the weight of the heading term in the training reward.

SimpleFlight's reward (controller/sf_reward.rs) pays position, uprightness and a low yaw rate, not the heading. The arm adds
heading_weight * exp(-|heading|), gated by the position term (sf_reward.rs `heading_reward`); 0 = the declared R3. It lives
here, not in wnn.control, because src/wnn/control is pinned while the CTRL-167 paper set flies.

heading_half_deg (CTRL-194, section 32): the heading term's curve; None = that e^(-|heading|), which pays half only at 40 deg, a number =
2^(-|heading| / heading_half_deg), the GA fitness's own curve (controller/heading_term.rs). The weight and the position gate stay.

start_yaw_deg (docs/ctrl170_prereg.md section 11): the TRAINING episodes start with a heading drawn within +- this angle; None =
the paired run's own start (+- 5 deg). The learning curve's episodes start the same way; the ladder, VAL and TEST do not move.

binary_credit (section 16): the cells a BINARY decision credits; window = the declared R3 (the levels at the present command),
bank = every cell of the bank (controller/binary_credit.rs).

train_mix (section 18): the task of the TRAINING episodes; hold = every episode a hold (the declared R3), base = the paired
run's own mix of holds and figure-8s (run_setup.setup hold=False). Learning curve too; the ladder, VAL and TEST do not move.

train_mass_jitter (CTRL-184, section 22): the mass spread of the TRAINING episodes; None = the paired run's (+-15 %). Learning curve
too; the ladder, VAL and TEST do not move.

rate_weight, rate_half (CTRL-185): a second term of the TRAINING reward, rate_weight * 2^(-|roll/pitch rate| / rate_half), gated by
the position term like the heading's (sf_reward.rs `rate_reward`; the curve is the GA fitness's). rate_half in rad/s = where the term
pays half, needed with a weight; weight 0 = off. The learning curve, VAL and TEST do not move.

rate_against (CTRL-187, section 25): what that rate is measured against; rest = zero, so every rotation costs (CTRL-185), path = the
rate the target path itself needs (controller/path_rate.rs: the path's geometry, no controller). The same on a hold.

tilt_inputs (CTRL-188, section 27): what the roll / pitch error inputs and their integrals are measured against; law = the tilt
the classical 1 rad/s position law asks for (the paired run's own), level = level flight. The scorers read it from the artifact.

alt_inputs (CTRL-191, section 31): the altitude-error input; law = the error plus an integral weighted by the classical altitude law
(--alt-integral pi, the paired run's own), plain = the measured error alone. The scorers read it from the artifact.

finer_cuts (CTRL-198, section 39, finer_cuts.py): tilt_heading = ten more cuts on the roll, pitch and heading error inputs, inside their wide gap near zero;
height (CTRL-208, section 43) = the ten cuts of the height-error input moved to where trained flights are, no wire moves;
none = the paired run's own cuts. The scorers read it from the artifact.

patience (CTRL-186, return_patience.py): `iterations` is then a cap, and the run stops after this many checks of 500 iterations
without patience_gain_pct more greedy return; 0 = off. compare_at: the memory at that iteration is saved beside the final one
(it equals the memory of a run of exactly that length), and patience does not stop the run before it.
"""
from dataclasses import dataclass

from wnn.control.reward_write_config import RewardWriteConfig


@dataclass(frozen=True)
class HeadingRewardConfig(RewardWriteConfig):
	heading_weight: float = 0.0
	start_yaw_deg: float | None = None
	binary_credit: str = "window"
	train_mix: str = "hold"
	train_mass_jitter: float | None = None
	patience: int = 0
	patience_gain_pct: float = 0.2
	compare_at: int | None = None
	rate_weight: float = 0.0
	rate_half: float | None = None
	rate_against: str = "rest"
	tilt_inputs: str = "law"
	alt_inputs: str = "law"
	heading_half_deg: float | None = None
	finer_cuts: str = "none"

	def __post_init__(self):
		super().__post_init__()
		if not 0.0 < float(self.heading_weight) < float("inf"):
			raise ValueError(f"heading arm: heading_weight {self.heading_weight} must be finite and > 0 (0 = plain R3: RewardWriteConfig)")
		if self.heading_half_deg is not None and not 0.0 < float(self.heading_half_deg) <= 180.0:
			raise ValueError(f"heading arm: heading_half_deg {self.heading_half_deg} must be in (0, 180] (None = e^(-|heading|))")
		if self.start_yaw_deg is not None and not 0.0 < float(self.start_yaw_deg) <= 180.0:
			raise ValueError(f"heading arm: start_yaw_deg {self.start_yaw_deg} must be in (0, 180] (None = the paired run's own start)")
		if self.binary_credit not in ("window", "bank"):
			raise ValueError(f"heading arm: binary_credit {self.binary_credit!r} must be window or bank")
		if self.binary_credit != "window" and self.memory_mode != "BINARY":
			raise ValueError(f"heading arm: binary_credit is BINARY's, not arm {self.arm!r}'s")
		if self.train_mix not in ("hold", "base"):
			raise ValueError(f"heading arm: train_mix {self.train_mix!r} must be hold or base")
		if self.train_mass_jitter is not None and not 0.0 < float(self.train_mass_jitter) < 1.0:
			raise ValueError(f"heading arm: train_mass_jitter {self.train_mass_jitter} must be in (0, 1) (None = the paired run's own)")
		if int(self.patience) < 0 or not float(self.patience_gain_pct) > 0.0:
			raise ValueError(f"heading arm: patience {self.patience} must be >= 0 and its gain {self.patience_gain_pct} % > 0")
		if self.compare_at is not None and not (0 < int(self.compare_at) <= int(self.iterations) and int(self.compare_at) % int(self.eval_every) == 0):
			raise ValueError(f"heading arm: compare_at {self.compare_at} must be a learning-curve iteration within the {self.iterations}")
		if not 0.0 <= float(self.rate_weight) < float("inf"):
			raise ValueError(f"heading arm: rate_weight {self.rate_weight} must be finite and >= 0 (0 = no rate term)")
		if self.rate_weight and not (self.rate_half is not None and 0.0 < float(self.rate_half) < float("inf")):
			raise ValueError(f"heading arm: rate_half {self.rate_half} rad/s must be finite and > 0 with a rate_weight")
		if self.rate_half is not None and not self.rate_weight:
			raise ValueError("heading arm: rate_half needs a rate_weight > 0")
		if self.rate_against not in ("rest", "path"):
			raise ValueError(f"heading arm: rate_against {self.rate_against!r} must be rest or path")
		if self.rate_against != "rest" and not self.rate_weight:
			raise ValueError("heading arm: rate_against needs a rate_weight > 0")
		if self.tilt_inputs not in ("law", "level"):
			raise ValueError(f"heading arm: tilt_inputs {self.tilt_inputs!r} must be law or level")
		if self.alt_inputs not in ("law", "plain"):
			raise ValueError(f"heading arm: alt_inputs {self.alt_inputs!r} must be law or plain")
		if self.finer_cuts not in ("none", "tilt_heading", "height"):
			raise ValueError(f"heading arm: finer_cuts {self.finer_cuts!r} must be none, tilt_heading or height")
		if not self.perturb:
			raise ValueError(f"heading arm: only R3 carries the heading term, not arm {self.arm!r}")


__all__ = ["HeadingRewardConfig"]
