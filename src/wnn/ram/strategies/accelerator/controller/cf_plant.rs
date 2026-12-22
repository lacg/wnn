//! CTRL-175 (ABI 116): Crazyflow 0.4.0's `cf21B_500` first-principles plant (dynamics.py + the explicit
//! Euler integrator + the floor clip), with every mapping of crossflow/crazyflow_plant.py: the '+' → X remix,
//! pwm → rpm, the rotor state seeded to the episode's first command, OUR body disturbance as THEIR world
//! torque, and the specific force read from the step's velocity change.
//!
//! STRICT f32 in the kernel's order: shaders/crazyflow.metal is this file op for op (det_math sin / cos), so a
//! closed-loop episode is the same trajectory bit for bit on CPU and Metal (ctrl175_twin_tests.rs). Against
//! the real simulator (XLA, its own sin / cos and summation order) the port agrees to rounding only; the
//! measured gap is in docs/ctrl175_crossflow_gpu.md.

use ram_core::det_math::{cos_det, sin_det};

use crate::cf_episode::CfEpisode;
use crate::cf_nominal::{CfNominal, Z_OFFSET};
use crate::cf_rate_loop::CfRateLoop;
use crate::controller::TRUTH_LEN;
use crate::x_remix::PlusToXRemix;

/// Their state: quaternion (x, y, z, w) body→world, BODY rates, WORLD position (lifted) and velocity, rpm.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CfState
{
	pub(crate) q: [f32; 4],
	pub(crate) w: [f32; 3],
	pub(crate) p: [f32; 3],
	pub(crate) v: [f32; 3],
	pub(crate) r: [f32; 4],
}

/// (dv, dω, d rpm).
type Deriv = ([f32; 3], [f32; 3], [f32; 4]);

pub(crate) struct CfPlant
{
	nom: CfNominal,
	ep: CfEpisode,
	remix: PlusToXRemix,
	s: CfState,
	/// BODY specific force of the last step (the accelerometer's truth).
	sf: [f32; 3],
	seeded: bool,
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3]
{
	[a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize(q: [f32; 4]) -> [f32; 4]
{
	let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
	q.map(|c| c / n)
}

/// scipy's as_matrix of a unit (x, y, z, w).
pub(crate) fn as_matrix(q: [f32; 4]) -> [[f32; 3]; 3]
{
	let [x, y, z, w] = q;
	let (x2, y2, z2, w2) = (x * x, y * y, z * z, w * w);
	let (xy, zw, xz, yw, yz, xw) = (x * y, z * w, x * z, y * w, y * z, x * w);
	[
		[x2 - y2 - z2 + w2, 2.0 * (xy - zw), 2.0 * (xz + yw)],
		[2.0 * (xy + zw), -x2 + y2 - z2 + w2, 2.0 * (yz - xw)],
		[2.0 * (xz - yw), 2.0 * (yz + xw), -x2 - y2 + z2 + w2],
	]
}

fn mul(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3]
{
	std::array::from_fn(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

fn mul_t(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3]
{
	std::array::from_fn(|i| m[0][i] * v[0] + m[1][i] * v[1] + m[2][i] * v[2])
}

/// scipy / jax compose_quat p ∘ q, (x, y, z, w).
pub(crate) fn compose(p: [f32; 4], q: [f32; 4]) -> [f32; 4]
{
	let c = cross([p[0], p[1], p[2]], [q[0], q[1], q[2]]);
	[
		p[3] * q[0] + q[3] * p[0] + c[0],
		p[3] * q[1] + q[3] * p[1] + c[1],
		p[3] * q[2] + q[3] * p[2] + c[2],
		p[3] * q[3] - p[0] * q[0] - p[1] * q[1] - p[2] * q[2],
	]
}

/// jax from_rotvec.
fn from_rotvec(v: [f32; 3]) -> [f32; 4]
{
	let a = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
	let a2 = a * a;
	let s = if a <= 1e-3 { 0.5 - a2 / 48.0 + a2 * a2 / 3840.0 } else { sin_det(a / 2.0) / a };
	[s * v[0], s * v[1], s * v[2], cos_det(a / 2.0)]
}

/// crazyflow_plant.py quat_rotate: v by q = (x, y, z, w) body→world.
fn quat_rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3]
{
	let u = [q[0], q[1], q[2]];
	let t = cross(u, v).map(|c| 2.0 * c);
	let c = cross(u, t);
	std::array::from_fn(|a| v[a] + q[3] * t[a] + c[a])
}

fn poly(k: [f32; 3], r: f32) -> f32
{
	k[0] + k[1] * r + k[2] * (r * r)
}

fn at_most(v: f32, hi: f32) -> f32
{
	if v > hi { hi } else { v }
}

fn at_least(v: f32, lo: f32) -> f32
{
	if v < lo { lo } else { v }
}

/// jnp.clip.
pub(crate) fn clip(v: f32, lo: f32, hi: f32) -> f32
{
	at_most(at_least(v, lo), hi)
}

impl CfPlant
{
	/// Armed on an episode's initial truth (AttitudeSim::export_truth layout).
	pub(crate) fn new(nom: CfNominal, ep: CfEpisode, x: &[f32; TRUTH_LEN]) -> Result<Self, String>
	{
		let s = CfState { q: [x[1], x[2], x[3], x[0]], w: [x[4], x[5], x[6]], p: [x[7], x[8], x[9] + Z_OFFSET], v: [x[10], x[11], x[12]], r: [0.0; 4] };
		let remix = PlusToXRemix::new_core(nom.k_thrust, nom.arm_plus, nom.k_drag, nom.arm)?;
		Ok(Self { nom, ep, remix, s, sf: [x[13], x[14], x[15]], seeded: false })
	}

	pub(crate) fn truth(&self) -> [f32; TRUTH_LEN]
	{
		let (q, w, p, v, f) = (self.s.q, self.s.w, self.s.p, self.s.v, self.sf);
		[q[3], q[0], q[1], q[2], w[0], w[1], w[2], p[0], p[1], p[2] - Z_OFFSET, v[0], v[1], v[2], f[0], f[1], f[2]]
	}

	/// Arm A (Control.rotor_vel): OUR '+' pwm (after the latency) is the rotor command.
	pub(crate) fn step_rotor(&mut self, pwm: [f32; 4], dist_body: [f32; 3])
	{
		let floor = self.ep.pwm_min;
		let rpm = self.remix.remix_one(pwm).map(|x| at_least(x, floor) * self.nom.rpm_max);
		self.advance(rpm, rpm, dist_body);
	}

	/// Arm B (Control.body_rate): the delayed setpoint [p, q, r (rad/s), collective pwm] through `inner`.
	pub(crate) fn step_rate(&mut self, inner: &mut CfRateLoop, sp: [f32; 4], dist_body: [f32; 3])
	{
		let rpm = clip(sp[3], self.ep.pwm_min, 1.0) * self.nom.rpm_max;
		let thrust = 4.0 * poly(self.nom.curve, rpm);
		let cmd = inner.command(&self.nom, self.s.q, self.s.w, [sp[0], sp[1], sp[2]], thrust);
		self.advance([rpm; 4], cmd, dist_body);
	}

	/// One Sim.step: rotor seed on the first step, command clip, explicit Euler, floor clip, specific force.
	fn advance(&mut self, seed: [f32; 4], cmd: [f32; 4], dist_body: [f32; 3])
	{
		if !self.seeded
		{
			self.s.r = seed;
			self.seeded = true;
		}
		let cmd = cmd.map(|c| clip(c, 0.0, self.nom.rpm_max));
		let v0 = self.s.v;
		let d = self.derivatives(cmd, quat_rotate(self.s.q, dist_body));
		self.integrate(d);
		if self.s.p[2] < -0.001
		{
			self.s.p[2] = -0.001;
			self.s.v = [0.0; 3];
		}
		self.specific_force(v0);
	}

	fn derivatives(&self, cmd: [f32; 4], dist_world: [f32; 3]) -> Deriv
	{
		let m = as_matrix(normalize(self.s.q));
		let r = self.s.r;
		let k = self.ep.rotor_dyn;
		let dr: [f32; 4] = std::array::from_fn(|i| {
			let (a, b) = if cmd[i] > r[i] { (k[0], k[1]) } else { (k[2], k[3]) };
			a * (cmd[i] - r[i]) + b * (cmd[i] * cmd[i] - r[i] * r[i])
		});
		let f: [f32; 4] = std::array::from_fn(|i| poly(self.ep.thrust[i], r[i]));
		(self.linear(&m, f[0] + f[1] + f[2] + f[3]), self.angular(&m, f, dr, dist_world), dr)
	}

	/// (thrust + gravity + body drag) / mass, WORLD.
	fn linear(&self, m: &[[f32; 3]; 3], total: f32) -> [f32; 3]
	{
		let vb = mul_t(m, self.s.v);
		let drag = mul(m, std::array::from_fn(|a| self.nom.drag[a] * vb[a]));
		let grav = [0.0, 0.0, -self.nom.gravity * self.ep.mass];
		std::array::from_fn(|a| (m[a][2] * total + grav[a] + drag[a]) / self.ep.mass)
	}

	/// J⁻¹(motor wrench + rotor inertia + disturbance − ω × Jω), BODY.
	fn angular(&self, m: &[[f32; 3]; 3], f: [f32; 4], dr: [f32; 4], dist_world: [f32; 3]) -> [f32; 3]
	{
		let (r, w, ep) = (self.s.r, self.s.w, &self.ep);
		let a = f.map(|v| v * self.nom.arm);
		let t: [f32; 4] = std::array::from_fn(|i| poly(ep.torque[i], r[i]));
		let i_p = self.nom.prop_inertia;
		let h = r.map(|v| i_p * (v * self.nom.rpm_to_rad));
		let dh = dr.map(|v| i_p * (v * self.nom.rpm_to_rad));
		let mom = -h[0] + h[1] - h[2] + h[3];
		let dmom = -dh[0] + dh[1] - dh[2] + dh[3];
		let db = mul_t(m, dist_world);
		let g = cross(w, std::array::from_fn(|k| ep.j[k] * w[k]));
		let tau = [
			(-a[0] - a[1] + a[2] + a[3]) + w[1] * mom + db[0] - g[0],
			(-a[0] + a[1] + a[2] - a[3]) + -w[0] * mom + db[1] - g[1],
			(-t[0] + t[1] - t[2] + t[3]) + dmom + db[2] - g[2],
		];
		std::array::from_fn(|k| ep.j_inv[k] * tau[k])
	}

	/// integration.py `_integrate`: every term from the old state.
	fn integrate(&mut self, (dv, dw, dr): Deriv)
	{
		let dt = self.nom.dt;
		let s = self.s;
		let rot = s.w.map(|w| if w.abs() < f32::MIN_POSITIVE { 0.0 } else { w } * dt);
		self.s = CfState {
			p: std::array::from_fn(|a| s.p[a] + s.v[a] * dt),
			q: normalize(compose(normalize(s.q), from_rotvec(rot))),
			v: std::array::from_fn(|a| s.v[a] + dv[a] * dt),
			w: std::array::from_fn(|a| s.w[a] + dw[a] * dt),
			r: std::array::from_fn(|i| s.r[i] + dr[i] * dt),
		};
	}

	/// Rᵀ(Δv / dt − g) of the step just taken, at the new attitude.
	fn specific_force(&mut self, v0: [f32; 3])
	{
		let (v, q, dt) = (self.s.v, self.s.q, self.nom.dt);
		let a = [(v[0] - v0[0]) / dt, (v[1] - v0[1]) / dt, (v[2] - v0[2]) / dt + self.nom.gravity];
		self.sf = quat_rotate([-q[0], -q[1], -q[2], q[3]], a);
	}

	/// TEST / PORT GATE: overwrite the whole state (the per-step comparison starts from identical states).
	pub(crate) fn set_state(&mut self, s: CfState)
	{
		self.s = s;
		self.seeded = true;
	}

	pub(crate) fn state(&self) -> CfState
	{
		self.s
	}
}
