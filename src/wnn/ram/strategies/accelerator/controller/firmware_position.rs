//! CTRL-204: the stock Crazyflie position controller, position_controller_pid.c at crazyflie-firmware 65483228 (cf21bl), every gain
//! and limit as shipped (docs/papers/crazyflie_position_pid_firmware.md sections 3 and 4). Pure feedback: the path's velocity and
//! acceleration are never read.
//!
//! Units: metres and m/s in; the firmware's degrees and thrust counts exist only inside `decide`, which hands back radians and the
//! per-motor force in newtons. Frames: position errors turn into the yaw-aligned frame by the ESTIMATED yaw; the pitch handed back
//! is the standard right-handed one (the firmware's legacy pitch is its negative).

/// The loop's period (POSITION_RATE 100 Hz).
pub(crate) const EVERY_S: f64 = 0.01;
const POS_KP: f64 = 2.0;
const POS_Z_KI: f64 = 0.5;
const VEL_LIMIT: f64 = 1.0 * 1.10;
const VEL_XY: (f64, f64) = (25.0, 1.0);   // kp, ki: m/s -> deg
const VEL_Z: (f64, f64) = (25.0, 15.0);   // kp, ki: m/s -> counts / 1000
const TILT_LIMIT_DEG: f64 = 20.0;
const TILT_OVERHEAD: f64 = 1.10;
const THRUST_SCALE: f64 = 1000.0;
const THRUST_BASE: f64 = 30000.0;
const THRUST_MIN: f64 = 20000.0;
const COUNTS: f64 = 65535.0;
const I_LIMIT: f64 = 5000.0;

/// pid.c pidUpdate with kd = 0: integrate, clamp the integral, clamp the output (0 = none).
fn pi(integral: &mut f64, (kp, ki): (f64, f64), error: f64, limit: f64) -> f64
{
	*integral = (*integral + error * EVERY_S).clamp(-I_LIMIT, I_LIMIT);
	(kp * error + ki * *integral).clamp(-limit, limit)
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FirmwarePosition
{
	pos_z: f64,
	vel: [f64; 3],
}

impl FirmwarePosition
{
	pub(crate) fn reset(&mut self)
	{
		*self = FirmwarePosition::default();
	}

	/// WORLD position error e and velocity v, estimated yaw → ([roll, pitch] rad, force per motor N at `thrust_max` N full scale).
	pub(crate) fn decide(&mut self, e: [f64; 3], v: [f64; 3], yaw: f64, thrust_max: f64) -> ([f64; 2], f64)
	{
		let (s, c) = yaw.sin_cos();
		let body = |a: f64, b: f64| [a * c + b * s, -a * s + b * c];
		let (eb, vb) = (body(e[0], e[1]), body(v[0], v[1]));
		let want = eb.map(|x| (POS_KP * x).clamp(-VEL_LIMIT, VEL_LIMIT));
		let want_z = pi(&mut self.pos_z, (POS_KP, POS_Z_KI), e[2], VEL_LIMIT);
		let tilt = |i: &mut f64, x: f64| pi(i, VEL_XY, x, TILT_LIMIT_DEG * TILT_OVERHEAD).clamp(-TILT_LIMIT_DEG, TILT_LIMIT_DEG).to_radians();
		let pitch = tilt(&mut self.vel[0], want[0] - vb[0]);
		let roll = -tilt(&mut self.vel[1], want[1] - vb[1]);
		let raw = pi(&mut self.vel[2], VEL_Z, want_z - v[2], (COUNTS / 2.0).floor() / THRUST_SCALE);
		let counts = (raw * THRUST_SCALE + THRUST_BASE).max(THRUST_MIN).clamp(0.0, COUNTS);
		([roll, pitch], counts / COUNTS * thrust_max)
	}
}
