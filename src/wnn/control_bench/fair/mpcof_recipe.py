"""CTRL-219: MPCOF's four tuned numbers (docs/ctrl88_mpcof_tuning_prereg.md) as a recipe the fair rivals' tuning can fly, so every classical row is tuned by one
procedure on one score."""
from dataclasses import dataclass


@dataclass(frozen=True)
class MpcofRecipe:
	"""model_lag_s: the motor lag its model assumes; att_weight, rate_weight: the plan's weights on the attitude and the rate (the setpoint's is 1); observer_gain: per ms;
	xy_ki: CTRL-220's sum of the sideways position error, k_i = this times the position loop's omega³ (0 = none, and the wheel is not asked)."""
	model_lag_s: float = 0.25
	att_weight: float = 100.0
	rate_weight: float = 0.125
	observer_gain: float = 0.02
	xy_ki: float = 0.0

	def scorer_kwargs(self) -> dict:
		own = {"probe_xy_ki": self.xy_ki} if self.xy_ki else {}
		return {**own, "probe_bias_comp": True, "probe_mpc_weights": (self.att_weight, self.rate_weight, 1.0), "probe_observer_gain": self.observer_gain, "model_motor_lag_s": self.model_lag_s}


__all__ = ["MpcofRecipe"]
