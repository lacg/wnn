"""CTRL-172 report-only cell XB1 (arm B, prereg FROZEN v3 §3.1): our OUTER policy flown over THEIR inner loop.

The stack still decides every step (its sensing, latency and outer decision are the arm-A ones), but instead of our
firmware rate loop + mixer, the plant receives the stack's held CTBR setpoint behind the control latency
(FlightStackBatch.setpoint(): [p, q, r rad/s BODY, collective pwm]) through Crazyflow Control.body_rate, i.e. their
Mellinger body-rate loop at its default 500 Hz (crazyflow/control/mellinger, gains as shipped for cf21B_500).

  collective   thrust N = 4 × their NOMINAL thrust curve at rpm = pwm·rpm_max (D5, the same map arm A applies per
               motor), the collective pwm clipped to [the episode's idle floor, 1] (our command range)
  rotor state  seeded on an episode's first step at rpm = collective pwm·rpm_max on every motor
  refusal      a live world whose setpoint is NaN (a motor-level controller has no CTBR setpoint) raises: such a
               controller cannot fly XB1, and it never silently falls back to arm A

Rate loop (prereg v3 amendment A1, Luiz 21/12/2026 ~09:10 EST): their body-rate mode, as shipped, keeps the firmware
Mellinger's attitude terms (kR, ki_m) ON, levelling the vehicle at its current yaw (rpy_des = (0, 0, yaw), kR / kw =
3.5 1/s, so ω settles at ≈ ω_sp − 7θ): a hidden level-seeking attitude controller under every arm-B row. XB1 (this
class, PURE_RATE) zeroes kR and ki_m — their docstring's pure body-rate configuration: the outer policy alone closes
attitude. The as-shipped loop flies as the labelled sensitivity row XB1s (crazyflow_rate_shipped_plant.py); XB1s − XB1
is reported as the leveller's effect. Everything else (frames, Z_OFFSET, D6 parameters, our disturbance torque,
specific force) is CrazyflowPlant's, unchanged.
"""
import numpy as np

from wnn.control_bench.crossflow.crazyflow_plant import CrazyflowPlant


class CrazyflowRatePlant(CrazyflowPlant):
	"""Arm B (XB1): the stack's delayed CTBR setpoint → Crazyflow Control.body_rate, their Mellinger rate loop with the
	attitude terms off (amendment A1)."""
	CONTROL = "body_rate"
	PURE_RATE = True   # amendment A1: kR = ki_m = 0 (False = their loop as shipped, XB1s)
	LEVELLER_GAINS = ("kR", "ki_m")

	def __init__(self, stack, k_thrust: float, arm_plus: float, k_drag: float, nominal_mass: float, nominal_lag_s: float):
		super().__init__(stack, k_thrust, arm_plus, k_drag, nominal_mass, nominal_lag_s)
		if self.PURE_RATE:
			self.sim.data = self.without_leveller(self.sim.data)
			self.sim.default_data = self.without_leveller(self.sim.default_data)   # reset() restores from it

	def without_leveller(self, data):
		"""data with the body-rate loop's attitude gains zeroed (kR = ki_m = 0); every other gain as shipped."""
		import jax.numpy as jnp
		br = data.controls.body_rate
		params = {**br.params, **{k: jnp.zeros_like(br.params[k]) for k in self.LEVELLER_GAINS}}
		return data.replace(controls=data.controls.replace(body_rate=br.replace(params=params)))

	def leveller_gains(self):
		"""{kR, ki_m} the body-rate loop flies (the record and the tests read it)."""
		p = self.sim.data.controls.body_rate.params
		return {k: [float(v) for v in np.asarray(p[k]).ravel()] for k in self.LEVELLER_GAINS}

	def arm(self):
		"""Their controller state (integrators, previous rates, control tick) restarts with every batch."""
		self.sim.reset()
		super().arm()

	def setpoint(self, live):
		"""(n, 4) [p, q, r, collective pwm] of the live worlds (ended worlds: zeros); refuses a NaN live setpoint."""
		sp = np.asarray(self.stack.setpoint(), dtype=np.float64).reshape(self.n, 4)
		bad = live & ~np.isfinite(sp).all(axis=1)
		if bad.any():
			raise ValueError(f"XB1 (arm B) refused: {int(bad.sum())} live worlds have no CTBR setpoint (a motor-level "
			                 f"controller cannot fly their body-rate loop)")
		sp = np.where(live[:, None], sp, 0.0)
		sp[:, 3] = np.clip(sp[:, 3], self.pwm_min, 1.0)
		return sp

	def collective_thrust(self, pwm):
		"""Collective thrust (N) of a collective pwm: 4 × their nominal curve at rpm = pwm·rpm_max (D5)."""
		return 4.0 * self.thrust_curve(np.asarray(pwm, dtype=np.float64) * self.rpm_max)

	def _seed_rpm(self, u, live):
		self._sp = self.setpoint(live)
		return np.repeat(self._sp[:, 3:4] * self.rpm_max, 4, axis=1)

	def _command(self, rpm, live):
		import jax.numpy as jnp
		del rpm
		sp = self._sp
		cmd = np.concatenate([sp[:, 0:3], self.collective_thrust(sp[:, 3])[:, None]], axis=1)
		cmd = np.where(live[:, None], cmd, 0.0)
		self.sim.body_rate_control(jnp.asarray(cmd[:, None, :], dtype=self.sim.data.states.quat.dtype))
