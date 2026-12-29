"""One level of the CTRL-205 mismatch test: which property of the drone is off, and by how much. A level names a scoring cell
`mm_<axis>_<value>[_c0][_e<flights>]` that scoring/stress_cells.py resolves, so every scorer flies it like any other cell.

Every axis but `all` starts from the EXACT nominal drone (no motor wear, nominal mass, lag 0.20 s, no command delay, datasheet sensor noise) and
moves one property. `all` moves every property of the standard all-in cell together: 1 = that cell itself, 2 = twice as far from nominal.
No controller is told anything: the mass moves as a payload on board from the first step, and every model keeps its own design values.
"""
import dataclasses as dc
import re

FLIGHTS = 20             # per unit and level (35 units: 700 flights, one flight = 0.14 points of succ %)
GRAVITY_CENTRE_MM = 1e-3
# The steady command's jitter, not 0: at 0 training.py's sample_vertical_ics_flat skips the draw, so the MASS drawn right after it would be another
# one and the flights would not be the same. hover x (1 + 1e-300 u) is the hover thrust to the last bit.
NO_THRUST_ERROR = 1e-300
CELL_RX = re.compile(r"^mm_([a-z]+)_([0-9.]+)(_c0)?(?:_e(\d+))?$")
AXES = ("nominal", "mass", "wear", "lag", "delay", "noise", "push", "all")


@dc.dataclass(frozen=True)
class MismatchLevel:
	axis: str
	value: float
	steady_command: bool = False   # True: the +-10 % per-flight thrust offset only the learned controllers receive is off
	episodes: int = FLIGHTS

	@staticmethod
	def is_cell(cell_id) -> bool:
		m = CELL_RX.match(str(cell_id))
		return m is not None and m.group(1) in AXES

	@staticmethod
	def from_cell(cell_id) -> "MismatchLevel":
		m = CELL_RX.match(cell_id)
		return MismatchLevel(m.group(1), float(m.group(2)), m.group(3) is not None, int(m.group(4) or FLIGHTS))

	def cell(self) -> str:
		return f"mm_{self.axis}_{self.value:g}" + ("_c0" if self.steady_command else "") + ("" if self.episodes == FLIGHTS else f"_e{self.episodes}")

	def levels(self) -> dict:
		"""The joint cell's levels, `value` times as far from nominal as the all-in cell's ({} for a one-factor level)."""
		if self.axis != "all":
			return {}
		s = self.value
		return dict(wear_range=(round(1.0 - 0.36 * s, 6), 1.0), mass=round(0.38 * s, 6), lag_range=(round(0.20 - 0.04 * s, 6), round(0.20 + 0.04 * s, 6)),
			noise=round(1.0 + 0.2 * s, 6), inertia=round(0.20 * s, 6), latency_ms=(round(8.0 * s, 6), round(12.0 * s, 6)), tw_floor=1.44)

	def transform(self, ec):
		"""The scored config: `ec` = a run's own nominal TEST config."""
		ec = self._joint(ec) if self.axis == "all" else self._one_factor(exact_nominal(ec))
		return dc.replace(ec, collective_cmd_jitter=NO_THRUST_ERROR) if self.steady_command else ec

	def _joint(self, ec):
		from wnn.control_bench.scoring import stress_cells as C
		ec = dc.replace(ec, disturbance=dc.replace(ec.disturbance, torque_scale_jitter=round(ec.disturbance.torque_scale_jitter * self.value, 6)))
		return C._zhang_joint(self.cell(), self.levels())(ec)

	def _one_factor(self, ec):
		from wnn.control_bench.scoring import stress_cells as C
		v = self.value
		if self.axis == "mass":
			return dc.replace(ec, payload_step_s=0.0, payload_mass_scale=v)
		if self.axis == "wear":
			return C._wear_range(round(1.0 - v, 6), 1.0)(ec)
		if self.axis == "lag":
			return C._lag(v)(ec)
		if self.axis == "delay":
			return dc.replace(ec, control_latency_ms=(v, v))
		if self.axis == "noise":
			return C._noise(v)(ec)
		if self.axis == "push":
			return dc.replace(ec, disturbance=dc.replace(ec.disturbance, tau_bias=(push_torque(ec, v), 0.0, 0.0)))
		return ec


def exact_nominal(ec):
	"""The drone every model is built on: no wear, no mass or torque spread, the design lag; the sensors keep their datasheet noise."""
	return dc.replace(ec, mass_jitter=0.0, disturbance=dc.replace(ec.disturbance, motor_asym_mag=0.0, torque_scale_jitter=0.0))


def push_torque(ec, mm):
	"""The steady roll torque (N·m) of a centre of gravity `mm` off centre at the nominal weight."""
	return float(ec.airframe.mass) * float(ec.airframe.gravity) * mm * GRAVITY_CENTRE_MM
