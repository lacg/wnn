//! CTRL-219 (docs/ctrl219_ordinary_day_prereg.md): the ORDINARY DAY, one set of flight conditions every controller trains and flies on.
//!
//! OPT-IN: the flat kwarg `ordinary_day` (DAY_FIELDS below, in order) of score_controllers_cpu / score_controllers_metal /
//! score_classical_baseline, and RewardGatedConfigPacked.set_ordinary_day for every trainer. None = nothing here runs, every rollout is the
//! earlier one bit for bit. The mass, inertia, shared delay and per-drone wear keep their own arguments (mass draws, inertia_jitter,
//! control_latency_ms, dist_motor_asym); what they could not say is drawn here.
//!
//! A field ending in _shared is one uniform draw for the four motors, _motor one per motor, both as +- half-widths; the two multiply. The draws are
//! pure functions of the episode's weather seed on counter_rng layer LAYER, so the scorers, the classical rows, the GPU and the trainers draw alike.

use crate::battery::{Battery, FULL_THRUST_N};
use crate::controller::{disturbance_episode_seed, rotate_world_to_body, AttitudeSim};
use crate::day_plant::DayPlant;

const LAYER: u64 = 16;

/// The kwarg's fields, in order.
pub const DAY_FIELDS: [&str; 34] = [
	"thrust_shared", "thrust_motor", "gain_shared", "gain_motor", "torque_shared", "torque_motor", "lag_shared", "lag_motor",
	"wear_max", "cog_x_m", "cog_y_m", "drag_x", "drag_y",
	"att_mean_roll", "att_mean_pitch", "att_mean_yaw", "att_std_roll", "att_std_pitch", "att_std_yaw",
	"att_clip_roll", "att_clip_pitch", "att_clip_yaw", "att_half_roll", "att_half_pitch", "att_half_yaw",
	"vel_mean_x", "vel_mean_y", "vel_mean_z", "vel_std_x", "vel_std_y", "vel_std_z",
	"battery", "v_reset_lo", "v_reset_hi",
];

/// The kwarg's field names, in order.
#[pyo3::pyfunction]
pub fn ordinary_day_fields() -> Vec<&'static str>
{
	DAY_FIELDS.to_vec()
}

/// Per-axis error: mean + std x normal clipped to +-clip about 0 (KTH), plus uniform +-half (Graefe).
#[derive(Clone, Copy, Debug, PartialEq)]
struct AxisError
{
	mean: f64,
	std: f64,
	clip: f64,
	half: f64,
}

impl AxisError
{
	/// Degrees in, radians out.
	fn draw_rad(&self, seed: u64, k: u64) -> f64
	{
		let mut v = self.mean + self.std * normal(seed, k);
		if self.std > 0.0
		{
			v = v.clamp(-self.clip, self.clip);
		}
		(v + self.half * signed(seed, k + 1)).to_radians()
	}
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrdinaryDay
{
	/// (shared, per motor) half-widths.
	thrust: (f64, f64),
	gain: (f64, f64),
	torque: (f64, f64),
	lag: (f64, f64),
	wear_max: f64,
	cog_m: [f64; 2],
	drag: [f64; 2],
	attitude: [AxisError; 3],
	velocity_mean: [f64; 3],
	velocity_std: [f64; 3],
	v_reset: Option<(f64, f64)>,
	battery: Battery,
}

fn uniform(seed: u64, k: u64, sub: u64) -> f64
{
	ram_core::counter_rng::uniform(seed, 0, 0, LAYER, k, sub)
}

/// U(-1, 1).
fn signed(seed: u64, k: u64) -> f64
{
	2.0 * uniform(seed, k, 0) - 1.0
}

fn normal(seed: u64, k: u64) -> f64
{
	(-2.0 * (1.0 - uniform(seed, k, 1)).ln()).sqrt() * (std::f64::consts::TAU * uniform(seed, k, 2)).cos()
}

/// A shared and a per-motor factor, multiplied; draw k is the shared one, k + 1 .. k + 4 the motors'.
fn factors(seed: u64, k: u64, half: (f64, f64)) -> [f64; 4]
{
	let shared = 1.0 + half.0 * signed(seed, k);
	std::array::from_fn(|m| shared * (1.0 + half.1 * signed(seed, k + 1 + m as u64)))
}

/// Unit quaternion (w, x, y, z) of roll, pitch, yaw (rad, ZYX).
fn quaternion(roll: f64, pitch: f64, yaw: f64) -> [f32; 4]
{
	let ((sr, cr), (sp, cp), (sy, cy)) = ((roll / 2.0).sin_cos(), (pitch / 2.0).sin_cos(), (yaw / 2.0).sin_cos());
	[cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy].map(|v| v as f32)
}

impl OrdinaryDay
{
	/// The kwarg -> a validated spec. `k_thrust` = the vehicle's full thrust per motor (N): the battery's numbers belong to one vehicle.
	pub fn from_kwarg(kw: Option<&[f32]>, dt: f32, k_thrust: f32) -> Result<Option<OrdinaryDay>, String>
	{
		let Some(v) = kw
		else
		{
			return Ok(None);
		};
		if v.len() != DAY_FIELDS.len()
		{
			return Err(format!("ordinary_day: expected {} values {DAY_FIELDS:?}, got {}", DAY_FIELDS.len(), v.len()));
		}
		Self::check(v)?;
		let f: Vec<f64> = v.iter().map(|x| *x as f64).collect();
		let axis = |a: usize| AxisError { mean: f[13 + a], std: f[16 + a], clip: f[19 + a], half: f[22 + a] };
		let on = f[31] != 0.0;
		if on && (k_thrust - FULL_THRUST_N).abs() > 0.01
		{
			return Err(format!("ordinary_day: the battery's published numbers belong to {FULL_THRUST_N} N per motor, this vehicle has {k_thrust} N"));
		}
		Ok(Some(OrdinaryDay {
			thrust: (f[0], f[1]),
			gain: (f[2], f[3]),
			torque: (f[4], f[5]),
			lag: (f[6], f[7]),
			wear_max: f[8],
			cog_m: [f[9], f[10]],
			drag: [f[11], f[12]],
			attitude: [axis(0), axis(1), axis(2)],
			velocity_mean: [f[25], f[26], f[27]],
			velocity_std: [f[28], f[29], f[30]],
			v_reset: on.then_some((f[32], f[33])),
			battery: Battery::new(dt)?,
		}))
	}

	fn check(v: &[f32]) -> Result<(), String>
	{
		for (name, x) in DAY_FIELDS.iter().zip(v)
		{
			let signed_field = name.contains("mean");
			if !x.is_finite() || (!signed_field && *x < 0.0)
			{
				return Err(format!("ordinary_day: {name} = {x} must be finite{}", if signed_field { "" } else { " and >= 0" }));
			}
		}
		if let Some(i) = (0..9).chain(11..13).find(|i| v[*i] >= 1.0)
		{
			return Err(format!("ordinary_day: {} = {} must be below 1 (a fraction)", DAY_FIELDS[i], v[i]));
		}
		if v[9] > 0.03 || v[10] > 0.03
		{
			return Err(format!("ordinary_day: a centre of gravity {} / {} m off is outside the vehicle (in metres, at most 0.03)", v[9], v[10]));
		}
		if v[31] != 0.0 && !(2.8 < v[32] && v[32] <= v[33] && v[33] <= 4.25)
		{
			return Err(format!("ordinary_day: the reset voltage [{}, {}] must sit in (2.80, 4.25] V", v[32], v[33]));
		}
		Ok(())
	}

	/// The flight of weather seed `seed`.
	pub fn draw(&self, seed: u64) -> DayPlant
	{
		let wear: [f64; 4] = std::array::from_fn(|m| 1.0 - self.wear_max * uniform(seed, 20 + m as u64, 0));
		let worn = |f: [f64; 4]| -> [f32; 4] { std::array::from_fn(|m| (f[m] * wear[m]) as f32) };
		let [roll, pitch, yaw]: [f64; 3] = std::array::from_fn(|a| self.attitude[a].draw_rad(seed, 30 + 2 * a as u64));
		let q_tilt = quaternion(roll, pitch, 0.0);
		// Column c of the matrix = the image of unit vector c.
		let columns: [[f32; 3]; 3] = std::array::from_fn(|c| rotate_world_to_body(q_tilt, std::array::from_fn(|i| if i == c { 1.0 } else { 0.0 })));
		DayPlant {
			thrust: worn(factors(seed, 0, self.thrust)),
			torque: worn(factors(seed, 5, self.torque)),
			gain: factors(seed, 10, self.gain).map(|v| v as f32),
			lag: factors(seed, 15, self.lag).map(|v| v as f32),
			cog: std::array::from_fn(|a| (self.cog_m[a] * signed(seed, 24 + a as u64)) as f32),
			drag: std::array::from_fn(|a| (1.0 + self.drag[a] * signed(seed, 26 + a as u64)) as f32),
			tilt: std::array::from_fn(|r| std::array::from_fn(|c| columns[c][r])),
			q_tilt,
			q_heading: quaternion(0.0, 0.0, yaw),
			velocity: std::array::from_fn(|a| (self.velocity_mean[a] + self.velocity_std[a] * normal(seed, 40 + a as u64)) as f32),
			v_reset: self.v_reset.map(|(lo, hi)| (lo + (hi - lo) * uniform(seed, 50, 0)) as f32),
			battery: self.battery,
		}
	}

	/// The trainers' hook: this episode's day.
	pub fn arm(&self, sim: &mut AttitudeSim, seed: u64)
	{
		sim.arm_day(self.draw(seed));
	}
}

/// The scorers' entry (WNN on CPU and Metal, the classical rows): the kwarg -> one drawn day per episode, empty when off.
#[allow(clippy::too_many_arguments)]
pub fn scorer_days(kw: Option<&[f32]>, dt: f32, k_thrust: f32, translation: bool, dist_enabled: bool, dist_seed: u64, n: usize, site: &str) -> Result<Vec<DayPlant>, String>
{
	let Some(day) = OrdinaryDay::from_kwarg(kw, dt, k_thrust).map_err(|e| format!("{site}: {e}"))?
	else
	{
		return Ok(Vec::new());
	};
	if !translation || !dist_enabled
	{
		return Err(format!("{site}: ordinary_day needs translation=True and the weather on (its per-episode seed keys the draws)"));
	}
	Ok((0..n).map(|e| day.draw(disturbance_episode_seed(dist_seed, e as u64))).collect())
}
