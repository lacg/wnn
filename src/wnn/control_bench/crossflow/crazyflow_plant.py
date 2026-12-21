"""Crazyflow `cf21B_500` (first-principles dynamics, Control.rotor_vel, X frame) as a stepping plant for
FlightStackBatch (home_loop.py protocol). Only frame and unit maps live here (docs/ctrl172_cross_sim_check.md §1, §3.2):

  quaternion   theirs xyzw ↔ ours wxyz (both body→world, FLU body, world z up)
  position     their world z = ours + Z_OFFSET (their MuJoCo floor clip sits at z = -0.001; our episodes start
               near z = 0, so the foreign world is lifted, never clipped). Velocity and body rates are frame-equal.
  specific f.  ours = Rᵀ(dv/dt − g) from the step's velocity change (their default integrator is explicit
               Euler, so this is exactly the acceleration the step applied)
  actuator     D5: our '+' pwm → PlusToXRemix (the same wrench on the X frame under OUR thrust model) → rpm =
               pwm·rpm_max; their non-quadratic thrust curve and identified rotor dynamics stay untouched
  rotor state  seeded to the first command of each episode (our motor-lag filter is seeded the same way)
  disturbance  the stack's BODY torque (OUR seeded τ-bias + OU gust realisation) → their WORLD `torque` state

Parameters (D6): each world's episode plant (FlightStackBatch.episode_plant, EPISODE_PLANT layout) is applied
RELATIVE to their nominal: mass × m_ep/m_nom, J × inertia_scale / torque_scale (our D7 torque scale is a torque
multiplier; on their plant it becomes the equivalent inertia), per-motor rpm2thrust and rpm2torque × asym (our
wear scales k and so k_drag), rotor_dyn_coef × T_nom/T_ep (up and down separately), the pwm idle floor. A
nominal cell's episode plant is the identity, so the same code flies their defaults (X0 / X0s) and all-in (X1).
Payload cells (mass steps mid-episode) are refused: their mass schedule is not exported by the stack yet.

Control interface: this class is ARM A (Control.rotor_vel: our firmware rate loop + mixer decide the rotor
commands). The report-only cells reuse everything here and override only the two command hooks (`_seed_rpm`,
`_command`) and `CONTROL`: crazyflow_rate_plant.CrazyflowRatePlant (arm B, XB1: their Mellinger body-rate loop) and
crazyflow_mellinger_plant.CrazyflowMellingerPlant (XM0 / XM1p: their Mellinger position loop).
"""
import numpy as np

Z_OFFSET = 10.0   # m: the foreign world is lifted so the floor clip never touches an episode
G = 9.81          # m/s²: their gravity_vec (cf21B_500 params.toml), checked against the stack's at build

# EPISODE_PLANT layout (flight_stack_shared.rs).
EP_MASS, EP_INERTIA, EP_LAG_UP, EP_LAG_DOWN, EP_PWM_MIN, EP_ASYM, EP_LATENCY, EP_TORQUE_SCALE = 0, 1, 4, 5, 6, 7, 11, 12


def quat_rotate(q_xyzw, v):
	"""Rotate v (n, 3) by q (n, 4) xyzw body→world."""
	xyz, w = q_xyzw[:, :3], q_xyzw[:, 3:4]
	t = 2.0 * np.cross(xyz, v)
	return v + w * t + np.cross(xyz, t)


def quat_rotate_inv(q_xyzw, v):
	return quat_rotate(np.concatenate([-q_xyzw[:, :3], q_xyzw[:, 3:4]], axis=1), v)


TW_FLOOR = 1.44   # stress_cells ALL_LEVELS tw_floor (the training-support floor the `all` cell enforces on OUR thrust)


def their_nominal():
	"""(mass kg, thrust_max N per motor) of cf21B_500 from THEIR params file (first-principles)."""
	from crazyflow.dynamics import Dynamics, load_params
	p = load_params(Dynamics.first_principles, "cf21B_500")
	return float(p["mass"]), float(p["thrust_max"])


def foreign_tw(ep, nominal_mass: float, gravity: float = G):
	"""Per episode, the equal-thrust T/W ON THEIR PLANT, by the `all` floor's own definition (stress_cells.tw_equal_thrust:
	4 × the weakest motor's max thrust / weight): their thrust_max × min(wear) per motor at rpm_max (D5: pwm 1 = rpm_max),
	their mass × m_ep / m_nom. Depends only on the episode draws, never on a controller."""
	m_their, t_max = their_nominal()
	ep = np.asarray(ep, dtype=np.float64).reshape(-1, 20)
	mass = m_their * ep[:, EP_MASS] / float(nominal_mass)
	return 4.0 * t_max * ep[:, EP_ASYM:EP_ASYM + 4].min(axis=1) / (mass * gravity)


def lag_ratios(ep, lag_nom: float):
	"""Per world (spin-up, spin-down) rate multipliers T_nom / T_ep for their rotor dynamics. EPISODE_PLANT: lag up 0 =
	off (their identified dynamics untouched, ×1), lag down 0 = symmetric (the up lag)."""
	up_t = ep[:, EP_LAG_UP]
	down_t = np.where(ep[:, EP_LAG_DOWN] > 0.0, ep[:, EP_LAG_DOWN], up_t)
	ratio = lambda t: np.where((t > 0.0) & (lag_nom > 0.0), lag_nom / np.where(t > 0.0, t, 1.0), 1.0)
	return ratio(up_t), ratio(down_t)


class CrazyflowPlant:
	"""n_worlds Crazyflow cf21B_500 drones, one per stack world, stepping at the stack's dt (arm A: rotor_vel)."""
	CONTROL = "rotor_vel"   # crazyflow.control.Control member name; subclasses override it with their hooks

	def __init__(self, stack, k_thrust: float, arm_plus: float, k_drag: float, nominal_mass: float, nominal_lag_s: float):
		from crazyflow.control import Control
		from crazyflow.dynamics import Dynamics
		from crazyflow.sim import Sim
		from crazyflow.sim.sim import rotor_vel_limits
		import ram_controller as rc
		self.n, self.dt = int(stack.num_worlds), float(stack.dt)
		freq = int(round(1.0 / self.dt))
		self.sim = Sim(n_worlds=self.n, drone="cf21B_500", dynamics=Dynamics.first_principles, control=Control[self.CONTROL],
		               freq=freq, device="cpu")
		self.nom = self.sim.data.params
		if abs(float(self.nom.gravity_vec[-1]) + G) > 1e-6:
			raise ValueError(f"Crazyflow gravity {self.nom.gravity_vec} != -{G}")
		self.rpm_max = float(rotor_vel_limits(Dynamics.first_principles, "cf21B_500")[1])
		self.remix = rc.PlusToXRemix(k_thrust, arm_plus, k_drag, float(np.asarray(self.nom.L).ravel()[0]))
		self.m_nom, self.lag_nom = float(nominal_mass), float(nominal_lag_s)
		self.stack = stack
		self.first = np.ones(self.n, dtype=bool)
		self.v_prev = np.zeros((self.n, 3))
		self.f_body = np.zeros((self.n, 3))
		self.pwm_min = np.zeros(self.n)

	def arm(self):
		"""Arm every world on the stack's current batch: the shadow's initial truth + the episode plant."""
		import jax.numpy as jnp
		x = np.asarray(self.stack.truth(), dtype=np.float64).reshape(self.n, -1)
		ep = np.asarray(self.stack.episode_plant(), dtype=np.float64).reshape(self.n, -1)
		st = self.sim.data.states
		q = np.concatenate([x[:, 1:4], x[:, 0:1]], axis=1)
		pos = x[:, 7:10] + np.array([0.0, 0.0, Z_OFFSET])
		st = st.replace(quat=jnp.asarray(q[:, None, :], dtype=st.quat.dtype), ang_vel=jnp.asarray(x[:, None, 4:7], dtype=st.quat.dtype),
		                pos=jnp.asarray(pos[:, None, :], dtype=st.quat.dtype), vel=jnp.asarray(x[:, None, 10:13], dtype=st.quat.dtype),
		                rotor_vel=jnp.zeros_like(st.rotor_vel), torque=jnp.zeros_like(st.torque), force=jnp.zeros_like(st.force))
		self.sim.data = self.sim.data.replace(states=st, params=self._params(ep))
		self.first[:] = True
		self.v_prev = x[:, 10:13].copy()
		self.f_body = x[:, 13:16].copy()
		self.pwm_min = ep[:, EP_PWM_MIN].copy()

	def foreign_tw(self):
		"""Per world, the armed episode's T/W on their plant (foreign_tw)."""
		return foreign_tw(self.stack.episode_plant(), self.m_nom)

	def _params(self, ep):
		"""Their nominal parameters with each world's episode plant applied relative to it (module doc)."""
		import jax.numpy as jnp
		p, n = self.nom, self.n
		mass = np.asarray(p.mass).reshape(1) * ep[:, EP_MASS] / self.m_nom
		jd = np.diag(np.asarray(p.J))[None, :] * ep[:, EP_INERTIA:EP_INERTIA + 3] / ep[:, EP_TORQUE_SCALE:EP_TORQUE_SCALE + 3]
		J = np.zeros((n, 3, 3))
		J[:, [0, 1, 2], [0, 1, 2]] = jd
		asym = ep[:, EP_ASYM:EP_ASYM + 4]
		kf = np.asarray(p.rpm2thrust).reshape(1, 1, 3) * asym[:, :, None]
		kt = np.asarray(p.rpm2torque).reshape(1, 1, 3) * asym[:, :, None]
		rd = np.broadcast_to(np.asarray(p.rotor_dyn_coef).reshape(1, 1, 4), (n, 1, 4)).copy()
		up, down = lag_ratios(ep, self.lag_nom)
		rd[:, 0, 0:2] *= up[:, None]
		rd[:, 0, 2:4] *= down[:, None]
		f = lambda a: jnp.asarray(a[:, None, ...], dtype=p.J.dtype)
		return p.replace(mass=f(mass[:, None]), J=f(J), J_inv=f(np.linalg.inv(J)), rpm2thrust=f(kf), rpm2torque=f(kt),
		                 rotor_dyn_coef=f(rd))

	def truth(self):
		"""Our truth layout per world: [qw qx qy qz, ω body, pos, vel, specific force body]."""
		st = self.sim.data.states
		q = np.asarray(st.quat[:, 0, :], dtype=np.float64)
		out = np.concatenate([q[:, 3:4], q[:, 0:3], np.asarray(st.ang_vel[:, 0, :]), np.asarray(st.pos[:, 0, :]) - [0.0, 0.0, Z_OFFSET],
		                      np.asarray(st.vel[:, 0, :]), self.f_body], axis=1)
		return out.astype(np.float32).ravel()

	def step(self, pwm, dist_body):
		"""One physical step: '+' pwm (4 per world; NaN = an ended world, flown at zero) + our body disturbance."""
		import jax.numpy as jnp
		u = np.asarray(pwm, dtype=np.float32).reshape(self.n, 4)
		live = np.isfinite(u).all(axis=1)
		rpm = self._seed_rpm(u, live)
		st = self.sim.data.states
		q = np.asarray(st.quat[:, 0, :], dtype=np.float64)
		tw = quat_rotate(q, np.asarray(dist_body, dtype=np.float64).reshape(self.n, 3))
		rv = np.where(self.first[:, None] & live[:, None], rpm, np.asarray(st.rotor_vel[:, 0, :]))
		self.first &= ~live
		self.sim.data = self.sim.data.replace(states=st.replace(torque=jnp.asarray(tw[:, None, :], dtype=st.torque.dtype),
		                                                        rotor_vel=jnp.asarray(rv[:, None, :], dtype=st.rotor_vel.dtype)))
		self._command(rpm, live)
		self.sim.step(1)
		self._specific_force()

	def _seed_rpm(self, u, live):
		"""(n, 4) rpm: arm A's rotor command, also the rotor state an episode's first step starts from (D5: the '+'
		pwm remixed onto the X frame, floored at the episode's idle floor, rpm = pwm·rpm_max)."""
		x = np.asarray(self.remix.remix(np.where(live[:, None], u, 0.0).ravel()), dtype=np.float64).reshape(self.n, 4)
		x = np.maximum(x, self.pwm_min[:, None])
		return x * self.rpm_max

	def _command(self, rpm, live):
		"""Arm A: the rotor command itself (Control.rotor_vel)."""
		import jax.numpy as jnp
		del live
		self.sim.rotor_vel_control(jnp.asarray(rpm[:, None, :], dtype=self.sim.data.states.rotor_vel.dtype))

	def thrust_curve(self, rpm):
		"""Their NOMINAL per-motor thrust (N) at `rpm` (cf21B_500 rpm2thrust, polynomial by index; un-worn: the D5 map
		the controller believes, never the episode's wear)."""
		c = np.asarray(self.nom.rpm2thrust, dtype=np.float64).ravel()[:3]
		return c[0] + c[1] * rpm + c[2] * rpm * rpm

	def _specific_force(self):
		st = self.sim.data.states
		v = np.asarray(st.vel[:, 0, :], dtype=np.float64)
		a_world = (v - self.v_prev) / self.dt + np.array([0.0, 0.0, G])
		self.f_body = quat_rotate_inv(np.asarray(st.quat[:, 0, :], dtype=np.float64), a_world)
		self.v_prev = v
