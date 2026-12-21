"""CTRL-172 report-only cells XM0 / XM1p (prereg FROZEN v3 §3.1): the outside anchor — THEIR Mellinger position loop
(Crazyflow Control.state, the firmware port, gains and controller mass as shipped for cf21B_500) flying OUR reference
on their plant, reading THEIR truth state (no sensor model, no latency).

The flight stack is a MEASUREMENT PASSENGER here: the runner builds it from the 'pid' rival's call of the same cell,
task and unit (stack_call.unit_call('pid', ...)), so the episodes, plant draws, reference, target, horizon, the
instability break and every measurement are the scorer's. Its own pwm is IGNORED except as the liveness signal (a
NaN row = the stack ended that episode). Each step the plant commands, per live world,

  [x, y, z, vx, vy, vz, ax, ay, az, qx, qy, qz, qw, wx, wy, wz]
  = [p_x, p_y, z_target + Z_OFFSET, v_x, v_y, 0, a_x, a_y, 0, 0, 0, 0, 1, 0, 0, 0]

from FlightStackBatch.reference_now() (the row of the step the last act() commanded; hold = the origin row): yaw
target 0 (our attitude reference's yaw convention, att_err_ref.rs), level body rates. Their state loop runs at its
default 100 Hz, the attitude loop at 500 Hz. The rotor state is seeded at their nominal hover (their mass, their
nominal thrust curve) on every motor.

Valid columns (prereg): succ %, pos, RMSE xy only. err / steady compare the truth attitude with OUR attitude
reference, which the Mellinger loop never sees, and the trace's command / setpoint columns are the passenger's.
"""
import numpy as np

from wnn.control_bench.crossflow.crazyflow_plant import G, Z_OFFSET, CrazyflowPlant, their_nominal


class CrazyflowMellingerPlant(CrazyflowPlant):
	"""Their Mellinger (Control.state) on our reference; the flight stack only measures (module doc)."""
	CONTROL = "state"

	def arm(self):
		"""Their controller state (position / attitude integrators, control ticks) restarts with every batch."""
		self.sim.reset()
		super().arm()

	def state_command(self, live):
		"""(n, 16) their state command of the live worlds (module doc); ended worlds hold their position at rest."""
		r = np.asarray(self.stack.reference_now(), dtype=np.float64).reshape(self.n, -1)
		cmd = np.zeros((self.n, 16))
		cmd[:, 0:2], cmd[:, 2] = r[:, 0:2], r[:, 6] + Z_OFFSET
		cmd[:, 3:5], cmd[:, 6:8] = r[:, 2:4], r[:, 4:6]
		cmd[:, 12] = 1.0
		hold = np.asarray(self.sim.data.states.pos[:, 0, :], dtype=np.float64)
		cmd[~live] = 0.0
		cmd[~live, 0:3], cmd[~live, 12] = hold[~live], 1.0
		return cmd

	def hover_rpm(self):
		"""Their nominal hover rpm per motor (their mass, their nominal thrust curve)."""
		c = np.asarray(self.nom.rpm2thrust, dtype=np.float64).ravel()[:3]
		f = their_nominal()[0] * G / 4.0
		return (-c[1] + np.sqrt(c[1] * c[1] - 4.0 * c[2] * (c[0] - f))) / (2.0 * c[2])

	def _seed_rpm(self, u, live):
		del u
		self._cmd = self.state_command(live)
		return np.full((self.n, 4), self.hover_rpm())

	def _command(self, rpm, live):
		import jax.numpy as jnp
		del rpm, live
		self.sim.state_control(jnp.asarray(self._cmd[:, None, :], dtype=self.sim.data.states.quat.dtype))
