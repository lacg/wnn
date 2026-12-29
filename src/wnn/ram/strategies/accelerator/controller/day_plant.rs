//! CTRL-219: ONE flight's ordinary day, drawn by ordinary_day.rs OrdinaryDay::draw, and what it does to the true drone and to the measurements.
//!
//! TRUE DRONE. Per motor: a thrust, a reaction-torque, a speed-gain and a lag factor. A centre of gravity off the motors' centre by (cx, cy) in the
//! body: dtau = -c x F, i.e. roll -cy F, pitch +cx F. The linear body drag times a factor on x and on y. The battery (battery.rs).
//! MEASUREMENTS, constant through the flight and the same for every controller. Attitude: q_measured = q_heading (world z) * q_true * q_tilt (body),
//! so the drone at rest reads the drawn roll, pitch and heading. The tilt part turns the measured specific force (the attitude filter corrects
//! towards it) and both parts sit in the attitude the filter and the heading start from; the gyro is untouched. Velocity: a world-frame offset on
//! the measured velocity (AttitudeSim::pos_obs).
//!
//! The Metal kernel reads `flat()` per episode (shaders/ordinary_day.metal).

use crate::battery::{Battery, BatteryState, BATTERY_CONSTS};
use crate::controller::{q_multiply, q_normalize};

/// Floats per episode in the kernel's record.
pub(crate) const DAY_FLOATS: usize = 37 + BATTERY_CONSTS;
/// Where the record holds the measured start attitude (filled by fill_start_attitudes).
const START_Q: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DayPlant
{
	/// Per motor, on the squared rotor speed: thrust and reaction torque (the wear is in both).
	pub(crate) thrust: [f32; 4],
	pub(crate) torque: [f32; 4],
	/// Per motor: rotor speed over the speed asked for, and the lag's settling time over the nominal one.
	pub(crate) gain: [f32; 4],
	pub(crate) lag: [f32; 4],
	/// The centre of gravity in the body (m): x forward, y left.
	pub(crate) cog: [f32; 2],
	pub(crate) drag: [f32; 2],
	/// Rows of the rotation from the body to the measured body frame (the tilt part).
	pub(crate) tilt: [[f32; 3]; 3],
	pub(crate) q_tilt: [f32; 4],
	pub(crate) q_heading: [f32; 4],
	/// Added to the measured world velocity (m/s).
	pub(crate) velocity: [f32; 3],
	/// The pack's voltage at rest; None = no battery model.
	pub(crate) v_reset: Option<f32>,
	pub(crate) battery: Battery,
}

/// What a flight changes: the rotor speeds behind the lag and the battery.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DayState
{
	pub(crate) plant: DayPlant,
	rotors: Option<[f32; 4]>,
	pub(crate) battery: BatteryState,
}

impl DayPlant
{
	/// The attitude every controller starts from when the true one is `q`.
	pub(crate) fn measured_attitude(&self, q: [f32; 4]) -> [f32; 4]
	{
		q_normalize(q_multiply(q_multiply(self.q_heading, q), self.q_tilt))
	}

	/// The specific force as measured (body frame).
	pub(crate) fn measured_force(&self, a: [f32; 3]) -> [f32; 3]
	{
		self.tilt.map(|r| r[0] * a[0] + r[1] * a[1] + r[2] * a[2])
	}

	/// What the privileged teacher may read (privileged.rs) with this day's motors: thrust and speed gain per motor, reaction torque, mean lag. The
	/// centre of gravity and the sagging battery are left to its disturbance observer, as every steady torque and slow gain is.
	pub(crate) fn as_true_plant(&self, truth: crate::privileged::TruePlant) -> crate::privileged::TruePlant
	{
		let mean = |v: [f32; 4]| v.iter().sum::<f32>() / 4.0;
		let mut out = truth;
		out.factor = std::array::from_fn(|m| truth.factor[m] * (self.thrust[m] * self.gain[m] * self.gain[m]) as f64);
		out.torque_scale[2] *= (mean(self.torque) / mean(self.thrust)) as f64;
		out.actuator.lag_up_s *= mean(self.lag);
		out.actuator.lag_down_s *= mean(self.lag);
		out
	}

	pub(crate) fn start(&self) -> DayState
	{
		DayState { plant: *self, rotors: None, battery: self.battery.start(self.v_reset.unwrap_or(4.2)) }
	}

	/// The kernel's record; the start attitude is identity until fill_start_attitudes.
	pub(crate) fn flat(&self) -> Vec<f32>
	{
		let mut v = Vec::with_capacity(DAY_FLOATS);
		for block in [self.thrust, self.torque, self.gain, self.lag]
		{
			v.extend(block);
		}
		v.extend(self.cog);
		v.extend(self.drag);
		v.extend(self.tilt.iter().flatten());
		v.extend(self.velocity);
		v.extend([1.0, 0.0, 0.0, 0.0]);
		v.push(self.v_reset.unwrap_or(0.0));
		v.extend(self.battery.flat());
		debug_assert_eq!(v.len(), DAY_FLOATS);
		v
	}
}

/// Write every episode's measured start attitude into the kernel's records (`stride` floats each, the day's at `at`).
pub(crate) fn fill_start_attitudes(blob: &mut [f32], stride: usize, at: usize, days: &[DayPlant], q0: &[f32])
{
	for (e, d) in days.iter().enumerate()
	{
		let q = d.measured_attitude([q0[e * 4], q0[e * 4 + 1], q0[e * 4 + 2], q0[e * 4 + 3]]);
		let i = e * stride + at + START_Q;
		blob[i..i + 4].copy_from_slice(&q);
	}
}

impl DayState
{
	/// The rotor speeds after one physics step on the clamped command: the firmware and the battery, the motor's speed gain, the lag.
	/// `lag_s` = the vehicle's settling times (up, down), 0 = no lag.
	pub(crate) fn actuate(&mut self, cmd: [f32; 4], lag_s: (f32, f32), dt: f32) -> [f32; 4]
	{
		let mut target = match self.plant.v_reset
		{
			Some(_) => self.plant.battery.step(&mut self.battery, cmd, self.rotors),
			None => cmd,
		};
		for (t, g) in target.iter_mut().zip(self.plant.gain)
		{
			*t *= g;
		}
		if lag_s.0 <= 0.0
		{
			self.rotors = Some(target);
			return target;
		}
		let mut w = self.rotors.unwrap_or(target);
		for m in 0..4
		{
			let t = if target[m] > w[m] { lag_s.0 } else { lag_s.1 };
			let a = 4.0 * dt / (t * self.plant.lag[m]).max(4.0 * dt);
			w[m] += a * (target[m] - w[m]);
		}
		self.rotors = Some(w);
		w
	}
}
