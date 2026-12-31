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
position (CTRL-208, section 43) = ten more cuts on each sideways position-error input;
height (CTRL-212, section 46) = the ten cuts of the height-error input moved to within 0.6 m, no wire moves; position_height = both; tilt_heading_position (CTRL-223) = the first two;
tilt_heading_position_rate (CTRL-224) = those and ten more cuts on each of the roll and pitch turn-rate inputs;
none = the paired run's own cuts. The scorers read it from the artifact.

train_mass_range, train_lag_range, train_delay_ms (CTRL-207, section 42): the drones of the TRAINING episodes, each a (lowest, highest) pair drawn
evenly per episode, both flights of a pair on one drone: the mass as factors of the nominal one (controller/train_mass_range.rs; the range need
not be symmetric, so it replaces train_mass_jitter), the motor lag in s, the command delay in ms (whole physics steps). None = the paired run's
own (one lag, no delay). train_lag_delay_trade: slow motors only with short delays (controller/lag_delay_trade.rs; together no controller flies them),
the pair even under the line from (slowest, least delay) to (quickest, longest delay); False = independent draws. The controller is told none of them. Learning curve too; the ladder, VAL and TEST do not move.

near_weight, near_half_m (CTRL-209, section 44): a term of the TRAINING reward for the last centimetres, near_weight * 2^(-distance / near_half_m),
gated by the position term (sf_reward.rs `near_reward`). near_half_m = the 3-D distance to the path (m) where it pays half, needed with a weight;
weight 0 = off. The learning curve, VAL and TEST do not move.

lean_weight, lean_half_deg (CTRL-227): a term of the TRAINING reward for the lean the path needs, lean_weight * 2^(-angle / lean_half_deg), gated by the
position term (sf_reward.rs `lean_reward`; the angle: lean_term.rs, the one the tilt vs path column scores; on a hold the tilt from level). lean_half_deg = where
it pays half, needed with a weight; weight 0 = off. The learning curve, VAL and TEST do not move.

start_tilt_deg, start_tilt_every (CTRL-211, section 45): every start_tilt_every-th iteration flies ALL its TRAINING episodes from a roll and a pitch
drawn within +- start_tilt_deg each, in place of the paired run's own +-30; given together, None = never. The learning curve keeps the paired run's
starts, so it and patience compare with the other runs; the ladder, VAL and TEST do not move.

hover_command (CTRL-218, section 48, nominal_hover.py): the hover command the controller assumes; varied = wrong by up to +-10 % per flight and told to
it as an input (the paired run's own), nominal = the nominal one in every flight, and no such input. The scorers read it from the artifact.

ordinary_day (CTRL-219, ordinary_day/condition.py): the name of the flight conditions of the TRAINING episodes; None = the paired run's own. It sets the
drones, the motors, the battery and the sensors' errors, so it replaces train_mass_jitter and the train_ ranges, and it needs the nominal hover command.
Learning curve too; the ladder does not move.

sideways_sum (CTRL-221, sideways_sum.py): two more inputs, the running sum of the measured sideways position error, world x and world y: near = cuts for
5 s training flights, wide = for 15 s; none = the paired
run's own inputs. The scorers read it from the artifact.

patience (CTRL-186, return_patience.py): `iterations` is then a cap, and the run stops after this many checks of 500 iterations
without patience_gain_pct more greedy return; 0 = off. compare_at: the memory at that iteration is saved beside the final one
(it equals the memory of a run of exactly that length), and patience does not stop the run before it.
"""
from dataclasses import dataclass

from wnn.control.reward_write_config import RewardWriteConfig
from wnn.control_bench.teacher_free.finer_cuts import FINER_CUTS
from wnn.control_bench.teacher_free.nominal_hover import HOVER_COMMANDS
from wnn.control_bench.teacher_free.sideways_sum import SIDEWAYS_SUMS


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
	train_mass_range: tuple[float, float] | None = None
	train_lag_range: tuple[float, float] | None = None
	train_delay_ms: tuple[float, float] | None = None
	train_lag_delay_trade: bool = False
	near_weight: float = 0.0
	near_half_m: float | None = None
	lean_weight: float = 0.0
	lean_half_deg: float | None = None
	start_tilt_deg: float | None = None
	start_tilt_every: int | None = None
	hover_command: str = "varied"
	ordinary_day: str | None = None
	sideways_sum: str = "none"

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
		if self.finer_cuts not in FINER_CUTS:
			raise ValueError(f"heading arm: finer_cuts {self.finer_cuts!r} must be one of {FINER_CUTS}")
		if self.hover_command not in HOVER_COMMANDS:
			raise ValueError(f"heading arm: hover_command {self.hover_command!r} must be one of {HOVER_COMMANDS}")
		if self.sideways_sum not in SIDEWAYS_SUMS:
			raise ValueError(f"heading arm: sideways_sum {self.sideways_sum!r} must be one of {SIDEWAYS_SUMS}")
		self._check_drones()
		self._check_ordinary_day()
		self._check_tilted_starts()
		if not 0.0 <= float(self.near_weight) < float("inf"):
			raise ValueError(f"heading arm: near_weight {self.near_weight} must be finite and >= 0 (0 = no near-path term)")
		if self.near_weight and not (self.near_half_m is not None and 0.0 < float(self.near_half_m) < float("inf")):
			raise ValueError(f"heading arm: near_half_m {self.near_half_m} m must be finite and > 0 with a near_weight")
		if self.near_half_m is not None and not self.near_weight:
			raise ValueError("heading arm: near_half_m needs a near_weight > 0")
		if not 0.0 <= float(self.lean_weight) < float("inf"):
			raise ValueError(f"heading arm: lean_weight {self.lean_weight} must be finite and >= 0 (0 = no lean term)")
		if self.lean_weight and not (self.lean_half_deg is not None and 0.0 < float(self.lean_half_deg) < float("inf")):
			raise ValueError(f"heading arm: lean_half_deg {self.lean_half_deg} must be finite and > 0 with a lean_weight")
		if self.lean_half_deg is not None and not self.lean_weight:
			raise ValueError("heading arm: lean_half_deg needs a lean_weight > 0")
		if not self.perturb:
			raise ValueError(f"heading arm: only R3 carries the heading term, not arm {self.arm!r}")


	def _check_ordinary_day(self) -> None:
		if self.ordinary_day is None:
			return
		from wnn.control_bench.ordinary_day.cells import CONDITIONS
		if self.ordinary_day not in CONDITIONS:
			raise ValueError(f"heading arm: ordinary_day {self.ordinary_day!r} must be one of {tuple(CONDITIONS)}")
		own = [n for n in ("train_mass_jitter", "train_mass_range", "train_lag_range", "train_delay_ms") if getattr(self, n) is not None]
		if own:
			raise ValueError(f"heading arm: ordinary_day sets the training drones; leave out {own}")
		if self.hover_command != "nominal":
			raise ValueError("heading arm: ordinary_day needs the nominal hover command (its readers fly no other)")

	def _check_tilted_starts(self) -> None:
		if (self.start_tilt_deg is None) != (self.start_tilt_every is None):
			raise ValueError("heading arm: start_tilt_deg and start_tilt_every go together")
		if self.start_tilt_deg is None:
			return
		if not 0.0 < float(self.start_tilt_deg) < 90.0:
			raise ValueError(f"heading arm: start_tilt_deg {self.start_tilt_deg} must be in (0, 90)")
		if int(self.start_tilt_every) < 1:
			raise ValueError(f"heading arm: start_tilt_every {self.start_tilt_every} must be >= 1")

	def flies_tilted(self, it: int) -> bool:
		"""Whether iteration `it` (from 0) flies the tilted starts: the second of every start_tilt_every, so that with 4 the rows the trainer logs (every
		100th) stay the paired run's own starts."""
		every = self.start_tilt_every
		return every is not None and it % int(every) == 1 % int(every)

	def _check_drones(self) -> None:
		for name, least in (("train_mass_range", None), ("train_lag_range", 0.0), ("train_delay_ms", 0.0)):
			pair = getattr(self, name)
			if pair is None:
				continue
			lo, hi = (float(v) for v in pair)
			if not ((lo > 0.0 if least is None else lo >= least) and lo < hi < float("inf")):
				raise ValueError(f"heading arm: {name} {pair} must be (lowest, highest), finite and not negative")
		if self.train_lag_delay_trade and (self.train_lag_range is None or self.train_delay_ms is None):
			raise ValueError("heading arm: train_lag_delay_trade needs a train_lag_range and a train_delay_ms")
		if self.train_mass_range is not None and self.train_mass_jitter is not None:
			raise ValueError("heading arm: train_mass_range replaces train_mass_jitter; give one of them")


__all__ = ["HeadingRewardConfig"]
