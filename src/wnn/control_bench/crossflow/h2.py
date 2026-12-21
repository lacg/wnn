"""CTRL-172 report-only cell H2 (prereg FROZEN v3 §3.1): OUR plant, model structure and sensing, flown with Crazyflow's
independently identified CF2.1 Brushless parameters. H1 → H2 is the parameter mismatch; H2 → X1 the model-structure and
implementation mismatch (docs/ctrl172_cross_sim_check.md §5.1).

The factors multiply each world's plant AS ARMED for its episode (HomePlantBatch.rescale, Rust plant_rescale.rs), so an
all-in draw on H2 is our draw × (their nominal / our nominal): the mirror of D6 on X1. Every controller's model, the
nominal anchor and the sensing stay ours. Source values: airframe.py `cf21B_crazyflow` (mass, J, k_thrust, k_drag) and,
here, their small-signal rotor lag and rotor drag at hover, recomputed from their params by tests/test_ctrl172_h2.py.
"""
import dataclasses as dc


# Their rotor dynamics (rotor_dyn_coef) linearised at their hover rpm 15899.9: tau = 1 / (a + 2 b w0), up and down.
TAU_UP_S = 0.057065851968025084
TAU_DOWN_S = 0.062136474162561475
# Their drag_matrix xy / mass (1/s), against our linear rotor drag k_d (phased_ga.DEFAULT_ROTOR_DRAG); ours has no z term.
ROTOR_DRAG_XY = 0.49870133


@dc.dataclass(frozen=True)
class H2Factors:
	"""The HomePlantBatch.rescale arguments, in its order."""
	mass: float
	inertia: tuple
	thrust: float
	k_drag: float
	lag_up: float
	lag_down: float
	rotor_drag: float

	def args(self) -> tuple:
		return (self.mass, list(self.inertia), self.thrust, self.k_drag, self.lag_up, self.lag_down, self.rotor_drag)


def h2_factors(our_lag_s: float, our_rotor_drag: float) -> H2Factors:
	"""cf21B_crazyflow / cf21_brushless, the lag against the call's nominal settling time (T = 4 tau), the drag against
	the call's rotor drag."""
	from wnn.control.airframe import Airframe
	theirs, ours = Airframe.preset("cf21B_crazyflow"), Airframe.preset("cf21_brushless")
	if our_lag_s <= 0.0:
		raise SystemExit("ctrl172 H2: the call flies no rotor lag; H2 rescales a lagged plant")
	if our_rotor_drag <= 0.0:
		raise SystemExit("ctrl172 H2: the call flies no rotor drag; H2 rescales a dragged plant")
	return H2Factors(theirs.mass / ours.mass, tuple(t / o for t, o in zip(theirs.inertia, ours.inertia)),
	                 theirs.k_thrust / ours.k_thrust, theirs.k_drag / ours.k_drag, 4.0 * TAU_UP_S / our_lag_s,
	                 4.0 * TAU_DOWN_S / our_lag_s, ROTOR_DRAG_XY / our_rotor_drag)
