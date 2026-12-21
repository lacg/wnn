//! The Crazyflie flight firmware's cascaded attitude PID — Rust twin of
//! `wnn/control/pid_firmware.py`.
//!
//! WHY THIS EXISTS ALONGSIDE `AttitudePidRs`. That one is a SINGLE loop in radians
//! emitting PWM directly, with gains hand-tuned against the retired synthetic plant and
//! no citation. This is the controller the real vehicle flies: a CASCADE
//! (angle -> rate setpoint -> per-motor force) at 500 Hz whose gains come from
//! `bitcraze/crazyflie-firmware platform_defaults_cf21bl.h`. They are not two tunings of
//! one controller — firmware kp 6.0 is deg->deg/s inside a cascade, the legacy kp 1.2 is
//! rad->pwm in a single loop.
//!
//! SI ONLY. This module never sees a degree or an actuator count: the gain conversion
//! happens once, on the Python side, in `_SiGains.from_firmware`, and arrives here as
//! rad / rad-per-second / NEWTONS. Keeping the boundary in exactly one place is
//! deliberate (Luiz, 05/08/2026) — mixed units inside a control loop is how a stray
//! factor hides for months.
//!
//! Full derivation of the counts->newtons->pwm mapping, with the firmware file each line
//! came from, is in docs/disturbance_param_sources.md "THE UNIT MAPPING".

/// Two-pole low-pass, a line-for-line port of the firmware's `filter.c`
/// (`lpf2pSetCutoffFreq` + `lpf2pApply`).
///
/// The firmware ships `ATTITUDE_RATE_LPF_ENABLE false`, and on hardware that is safe:
/// the rate PID differentiates a GYRO the sensor stack has already low-passed. Our sim
/// hands the controller the exact instantaneous body rate, so the same unfiltered
/// derivative goes unstable — measured, not assumed: with rate kd live the loop
/// limit-cycles between the output rails (tail swing 2.20 deg), with kd zeroed it is
/// stable (0.11 deg), and kd is the ONLY term that does it. So we enable the facility the
/// firmware itself provides, at the firmware's own default cutoff (30 Hz).
#[derive(Clone, Copy, Debug)]
///
/// CTRL-173 (ABI 111): the coefficients and the delay line are f32 and `apply` is f32
/// arithmetic, as in the firmware (`filter.c` is `float`) and the Metal twin — the
/// f64 filter this replaced could not be reproduced on the GPU (no f64), so CPU and
/// Metal rollouts of every cascade student drifted from the first rate update. The
/// coefficients are still DESIGNED in f64 (tan/cos) and rounded once.
pub struct Lpf2p
{
	b0: f32,
	b1: f32,
	b2: f32,
	a1: f32,
	a2: f32,
	d1: f32,
	d2: f32,
}

impl Lpf2p
{
	pub fn new(sample_freq: f64, cutoff_freq: f64) -> Self
	{
		let fr = sample_freq / cutoff_freq;
		let ohm = (std::f64::consts::PI / fr).tan();
		let cos45 = (std::f64::consts::PI / 4.0).cos();
		let c = 1.0 + 2.0 * cos45 * ohm + ohm * ohm;
		let b0 = ohm * ohm / c;
		Lpf2p {
			b0: b0 as f32,
			b1: (2.0 * b0) as f32,
			b2: b0 as f32,
			a1: (2.0 * (ohm * ohm - 1.0) / c) as f32,
			a2: ((1.0 - 2.0 * cos45 * ohm + ohm * ohm) / c) as f32,
			d1: 0.0,
			d2: 0.0,
		}
	}

	pub fn reset(&mut self)
	{
		self.d1 = 0.0;
		self.d2 = 0.0;
	}

	/// b0, b1, b2, a1, a2 — so a caller that must hand the SAME filter to another
	/// implementation (the Metal kernel) cannot hardcode a drifting copy.
	pub fn coeffs(&self) -> [f64; 5]
	{
		[self.b0 as f64, self.b1 as f64, self.b2 as f64, self.a1 as f64, self.a2 as f64]
	}

	/// The delay line (d1, d2) — ABI 39: the cascade MPC teacher's shadow of the
	/// rate loop reads it as two of its prediction-model states (ctbr_mpcof.rs).
	pub(crate) fn delay_line(&self) -> [f64; 2]
	{
		[self.d1 as f64, self.d2 as f64]
	}

	/// One sample, f32 (filter.c lpf2pApply).
	pub fn apply(&mut self, sample: f32) -> f32
	{
		let mut d0 = sample - self.d1 * self.a1 - self.d2 * self.a2;
		if !d0.is_finite()
		{
			d0 = sample;
		}
		let out = d0 * self.b0 + self.d1 * self.b1 + self.d2 * self.b2;
		self.d2 = self.d1;
		self.d1 = d0;
		out
	}
}

/// One axis of one loop, already in SI. `i_limit`/`out_limit` of 0.0 mean "no clamp",
/// matching `pid.c`'s `if (pid->iLimit != 0)` / `if (pid->outputLimit != 0)`.
#[derive(Clone, Copy, Debug)]
pub struct SiAxis
{
	pub kp: f64,
	pub ki: f64,
	pub kd: f64,
	pub i_limit: f64,
}

#[derive(Clone, Copy, Debug)]
///
/// CTRL-173 (ABI 111): the state and the arithmetic are f32 (pid.c is `float`; the
/// Metal twin is pidfw_pid). The SI gains stay f64 in `g` (the config contract) and
/// are rounded once, exactly as the GPU is handed them.
struct PidCh
{
	g: SiAxis,
	gf: [f32; 4],
	dt: f32,
	out_limit: f32,
	filt: Option<Lpf2p>,
	integ: f32,
	prev_measured: f32,
	first: bool,
	/// ABI 62 (CTRL-69): setpoint − measured at the last update — the error the P-term
	/// used (pid.c PidObject.error). 0 after reset. Read only by the cascade student's
	/// rate-error input (cascade_obs.rs a4); no PID arithmetic reads it.
	last_err: f32,
}

impl PidCh
{
	fn new(g: SiAxis, dt: f64, out_limit: f64, filt: Option<Lpf2p>) -> Self
	{
		PidCh {
			g,
			gf: [g.kp as f32, g.ki as f32, g.kd as f32, g.i_limit as f32],
			dt: dt as f32,
			out_limit: out_limit as f32,
			filt,
			integ: 0.0,
			prev_measured: 0.0,
			first: true,
			last_err: 0.0,
		}
	}

	fn reset(&mut self)
	{
		self.last_err = 0.0;
		self.integ = 0.0;
		self.prev_measured = 0.0;
		self.first = true;
		if let Some(f) = self.filt.as_mut()
		{
			f.reset();
		}
	}

	/// `pid.c` pidUpdate: integrate, clamp, derive on the MEASUREMENT, clamp output.
	/// `wrap` mirrors pidUpdate's shouldWrap — true for yaw only.
	fn update(&mut self, setpoint: f32, measured: f32, wrap: bool) -> f32
	{
		let [kp, ki, kd, i_limit] = self.gf;
		let mut error = setpoint - measured;
		if wrap
		{
			error = wrap_pi(error);
		}
		self.last_err = error;
		self.integ += error * self.dt;
		if i_limit != 0.0
		{
			self.integ = clamp(self.integ, -i_limit, i_limit);
		}
		let mut deriv = if self.first
		{
			0.0
		}
		else
		{
			-(measured - self.prev_measured) / self.dt
		};
		if let Some(f) = self.filt.as_mut()
		{
			deriv = f.apply(deriv);
		}
		self.prev_measured = measured;
		self.first = false;
		let out = kp * error + ki * self.integ + kd * deriv;
		if self.out_limit != 0.0
		{
			clamp(out, -self.out_limit, self.out_limit)
		}
		else
		{
			out
		}
	}
}

/// The ATTITUDE stage of the firmware cascade (attitude_pid_controller.c's angle
/// loop): Euler angle error -> body-rate setpoint (rad/s), per axis, at attitude_hz.
///
/// ABI 38 (CTRL-27): split out of `AttitudePidFirmwareRs` so the cascade controller
/// can put the WNN where this stage was (the student emits the rate setpoint) and
/// keep the RATE stage below it verbatim. It is also the C2 rival's outer loop and
/// the PID teacher's CTBR label (`Teacher::ctbr_label`).
#[derive(Clone, Copy, Debug)]
pub struct AttStageFw
{
	att: [PidCh; 3],
}

impl AttStageFw
{
	fn new(att: [SiAxis; 3], dt: f64) -> Self
	{
		// attFiltEnable is false in firmware and the attitude D-term is stable
		// unfiltered (roll/pitch kd = 0 anyway), so the attitude loop is unfiltered.
		AttStageFw {
			att: [
				PidCh::new(att[0], dt, 0.0, None),
				PidCh::new(att[1], dt, 0.0, None),
				PidCh::new(att[2], dt, 0.0, None),
			],
		}
	}

	pub fn reset(&mut self)
	{
		for c in self.att.iter_mut()
		{
			c.reset();
		}
	}

	/// One attitude-loop update: the rate setpoint per axis. attitude_pid_controller.c
	/// hands the attitude PID the ACTUAL angle as its measurement, so its D-term
	/// differentiates the angle — matters for yaw alone (kd 0.35). Only yaw wraps.
	pub fn update(&mut self, q: [f64; 4], target_rpy: [f64; 3]) -> [f64; 3]
	{
		let rpy = quat_to_euler(q);
		let mut sp = [0.0f64; 3];
		for i in 0..3
		{
			sp[i] = self.att[i].update(target_rpy[i] as f32, rpy[i], i == 2) as f64;
		}
		sp
	}

	fn integrals_f32(&self) -> [f32; 3]
	{
		[self.att[0].integ, self.att[1].integ, self.att[2].integ]
	}

	fn i_clamps_f32(&self) -> [f32; 3]
	{
		let one = |v: f64| if v == 0.0 { 1.0f32 } else { v as f32 };
		[one(self.att[0].g.i_limit), one(self.att[1].g.i_limit), one(self.att[2].g.i_limit)]
	}
}

/// ABI 39 (CTRL-33): a snapshot of one rate-loop axis (RateStageFw::axis_state).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RateAxisState
{
	pub integ: f64,
	/// The rate-D lpf2p delay line (d1, d2); zeros when the filter is off.
	pub lpf: [f64; 2],
	pub prev_measured: f64,
	/// No update has run since reset (the D term is 0 on the first one).
	pub first: bool,
	/// The axis force (N) held since the last update.
	pub held: f64,
	/// ABI 62 (CTRL-69): setpoint − measured at the last update (PidCh::last_err).
	pub err: f64,
}

/// The RATE stage of the firmware cascade: body-rate setpoint (rad/s) -> per-axis
/// force offset (N) -> '+' mixer -> 4 pwm, updated every `decimation` sim ticks and
/// HELD in between (stabilizer_types.h RATE_DO_EXECUTE).
///
/// ABI 38 (CTRL-27): the cascade controller's INNER LOOP — the shipped firmware rate
/// PID with the sourced cf21bl gains (never re-derived), reading the same measured
/// gyro the student does. `step` takes the collective as a pwm DEVIATION from this
/// stage's own hover and adds it uniformly after the mixer, exactly as
/// `Teacher::step_with_collective` composes the PID teacher — so a setpoint stream
/// equal to the PID teacher's labels reproduces the PID teacher bit for bit (the
/// label-replay identity, abi38_tests).
#[derive(Clone, Copy, Debug)]
pub struct RateStageFw
{
	rate: [PidCh; 3],
	hover_thrust_n: f64,
	k_thrust: f64,
	decimation: u32,
	tick: u32,
	/// The per-axis force (N) held between updates — f32, the Metal st[18..21] twin.
	held: [f32; 3],
}

impl RateStageFw
{
	fn new(rate: [SiAxis; 3], dt: f64, out_limit_n: f64, filt: Option<Lpf2p>, hover_thrust_n: f64, k_thrust: f64, decimation: u32) -> Self
	{
		RateStageFw {
			rate: [
				PidCh::new(rate[0], dt, out_limit_n, filt),
				PidCh::new(rate[1], dt, out_limit_n, filt),
				PidCh::new(rate[2], dt, out_limit_n, filt),
			],
			hover_thrust_n,
			k_thrust,
			decimation,
			tick: 0,
			held: [0.0; 3],
		}
	}

	/// Build the rate stage alone from the flat SI arrays the packed config carries
	/// ([roll, pitch, yaw] x [kp, ki, kd, i_limit]). None when `attitude_hz <= 0`
	/// (no cascade gains supplied) — the same contract as
	/// `AttitudePidFirmwareRs::from_si_arrays`, of which this is the rate half.
	#[allow(clippy::too_many_arguments)]
	pub fn from_si_arrays(
		rate: [f64; 12],
		out_limit_n: f64,
		hover_n: f64,
		k_thrust: f64,
		main_loop_hz: u32,
		attitude_hz: f64,
		lpf_hz: f64,
	) -> Option<Self>
	{
		AttitudePidFirmwareRs::from_si_arrays([0.0; 12], rate, out_limit_n, hover_n, k_thrust, main_loop_hz, attitude_hz, lpf_hz)
			.map(|p| p.rate)
	}

	pub fn reset(&mut self)
	{
		for c in self.rate.iter_mut()
		{
			c.reset();
		}
		self.tick = 0;
		self.held = [0.0; 3];
	}

	/// ABI 39 (CTRL-33): one axis's internal state, for the cascade MPC teacher's
	/// prediction model (ctbr_axis_mpc.rs): it plans setpoints for THIS loop, so it
	/// starts every plan from the loop's actual integrator, D-filter, last measured
	/// rate and held output.
	pub(crate) fn axis_state(&self, i: usize) -> RateAxisState
	{
		let c = &self.rate[i];
		RateAxisState {
			integ: c.integ as f64,
			lpf: c.filt.map_or([0.0; 2], |f| f.delay_line()),
			prev_measured: c.prev_measured as f64,
			first: c.first,
			held: self.held[i] as f64,
			err: c.last_err as f64,
		}
	}

	/// ABI 39: axis `i`'s SI gains (kp, ki, kd, i_limit).
	pub(crate) fn axis_gains(&self, i: usize) -> SiAxis
	{
		self.rate[i].g
	}

	/// ABI 39: the rate loop's own sample period (1 / attitude_hz), s.
	pub(crate) fn dt_rate(&self) -> f64
	{
		self.rate[0].dt as f64
	}

	/// ABI 39: ticks since the last rate update, in [0, decimation) — 0 ⇔ this
	/// tick runs the rate loop.
	pub(crate) fn phase(&self) -> u32
	{
		self.tick % self.decimation
	}

	/// Whether THIS tick runs the rate loop (otherwise the held force is re-mixed).
	#[inline]
	fn update_tick(&self) -> bool
	{
		self.tick % self.decimation == 0
	}

	#[inline]
	fn update(&mut self, rate_sp: [f64; 3], gyro: [f64; 3])
	{
		for i in 0..3
		{
			self.held[i] = self.rate[i].update(rate_sp[i] as f32, gyro[i] as f32, false);
		}
	}

	/// CTRL-92 (ABI 72): the per-axis force (N) a rate update on `rate_sp` / `gyro` would
	/// hold, computed on a COPY — this loop does not move. The privileged teacher's
	/// prediction of what its setpoint makes the inner loop command (privileged.rs).
	pub(crate) fn predict_update(&self, rate_sp: [f64; 3], gyro: [f64; 3]) -> [f64; 3]
	{
		let mut c = *self;
		c.update(rate_sp, gyro);
		c.held.map(|h| h as f64)
	}

	/// One 1 kHz sim tick: run the rate loop on the update ticks (`rate_sp` is
	/// read only then), hold its per-axis force otherwise, and mix. `coll_dev` is
	/// the collective as a pwm deviation from `hover_pwm()`, added uniformly to
	/// every motor after the mixer and clamped to [0, 1] — the PID teacher's
	/// step_with_collective composition. 0.0 ⇒ the bare cascade output.
	pub fn step(&mut self, rate_sp: [f64; 3], gyro: [f64; 3], coll_dev: f64) -> [f64; 4]
	{
		if self.update_tick()
		{
			self.update(rate_sp, gyro);
		}
		self.tick = self.tick.wrapping_add(1);
		let base = self.mix(self.held);
		let off = coll_dev as f32;
		if off == 0.0
		{
			return base.map(|b| b as f64);
		}
		base.map(|b| (b + off).clamp(0.0, 1.0) as f64)
	}

	/// The pwm every motor sits on at level and at rest — the stage's own hover,
	/// computed through the SAME clamp-and-sqrt the mixer applies so it is
	/// bit-identical to `mix([0,0,0])` (pinned by level_at_rest_is_hover_on_all_motors).
	pub fn hover_pwm(&self) -> f64
	{
		let (h, kt) = (self.hover_thrust_n as f32, self.k_thrust as f32);
		(clamp(h, 0.0, kt) / kt).sqrt() as f64
	}

	/// The rate loop's filter coefficients, or None when filtering is off. Lets the GPU
	/// be handed exactly the filter the CPU runs.
	pub fn lpf_coeffs(&self) -> Option<[f64; 5]>
	{
		self.rate[0].filt.map(|f| f.coeffs())
	}

	/// Sim ticks per rate-loop update (main_loop_hz / attitude_hz). Same reason as
	/// lpf_coeffs: the GPU must be handed the CPU's own value, not recompute it.
	pub fn decimation(&self) -> u32
	{
		self.decimation
	}

	/// [roll, pitch, yaw] x [kp, ki, kd, i_limit] — the GPU's copy of the gains.
	pub fn gains_flat(&self) -> [f64; 12]
	{
		let mut out = [0.0f64; 12];
		for i in 0..3
		{
			let g = self.rate[i].g;
			out[i * 4..i * 4 + 4].copy_from_slice(&[g.kp, g.ki, g.kd, g.i_limit]);
		}
		out
	}

	/// The int16 output saturation in newtons.
	pub fn out_limit_n(&self) -> f64
	{
		self.rate[0].out_limit as f64
	}

	pub fn hover_thrust_n(&self) -> f64
	{
		self.hover_thrust_n
	}

	pub fn k_thrust(&self) -> f64
	{
		self.k_thrust
	}

	/// Per-axis force offset (N) -> per-motor thrust (N) -> PWM, '+' motor order.
	///
	/// Sim convention (`AttitudeSim::body_torque`): M0 front(+x), M1 right(-y),
	/// M2 rear(-x), M3 left(+y); roll = L*(-t1+t3), pitch = L*(-t0+t2),
	/// yaw = k*(t0-t1+t2-t3). Firmware halves roll/pitch and does NOT halve yaw
	/// (power_distribution_quadrotor.c). thrust = k_thrust*pwm^2, so pwm = sqrt(t/kt).
	fn mix(&self, axis_n: [f32; 3]) -> [f32; 4]
	{
		let (r, p, y) = (axis_n[0] * 0.5, axis_n[1] * 0.5, axis_n[2]);
		let (h, kt) = (self.hover_thrust_n as f32, self.k_thrust as f32);
		// +roll raises the LEFT motor (M3) and drops the RIGHT (M1); +pitch raises the
		// REAR (M2) and drops the FRONT (M0) — matching body_torque's signs.
		let t = [h - p + y, h - r - y, h + p + y, h + r - y];
		let mut pwm = [0.0f32; 4];
		for i in 0..4
		{
			pwm[i] = (clamp(t[i], 0.0, kt) / kt).sqrt();
		}
		pwm
	}
}

/// The cascade = `AttStageFw` composed onto `RateStageFw`. Construct with SI gains;
/// `step_rs` takes the sim's state and returns the 4 PWMs `AttitudeSim` expects, in
/// its '+' motor order. ABI 38: the composition is bit-identical to the pre-split
/// cascade (abi38_pins::ABI37_PIDFW, captured on the ABI-37 build).
#[derive(Clone, Copy, Debug)]
pub struct AttitudePidFirmwareRs
{
	att: AttStageFw,
	rate: RateStageFw,
	/// ABI 38: the attitude stage's last output, held between its updates
	/// (att_stage_step — the CTBR label). Never read by step_rs.
	att_held: [f64; 3],
}

impl AttitudePidFirmwareRs
{
	/// `att`/`rate` are per-axis (roll, pitch, yaw) SI gains; `rate_out_limit_n` is the
	/// firmware's int16 saturation expressed in newtons; `hover_thrust_n` is m*g/4;
	/// `rate_lpf_cutoff_hz` of 0.0 disables the rate-D filter (firmware's own default).
	#[allow(clippy::too_many_arguments)]
	pub fn new_si(
		att: [SiAxis; 3],
		rate: [SiAxis; 3],
		rate_out_limit_n: f64,
		hover_thrust_n: f64,
		k_thrust: f64,
		main_loop_hz: u32,
		attitude_hz: u32,
		rate_lpf_cutoff_hz: f64,
	) -> Self
	{
		let dt = 1.0 / attitude_hz as f64;
		let filt = if rate_lpf_cutoff_hz > 0.0 { Some(Lpf2p::new(attitude_hz as f64, rate_lpf_cutoff_hz)) } else { None };
		AttitudePidFirmwareRs {
			att: AttStageFw::new(att, dt),
			rate: RateStageFw::new(
				rate,
				dt,
				rate_out_limit_n,
				filt,
				hover_thrust_n,
				k_thrust,
				(main_loop_hz / attitude_hz).max(1),
			),
			att_held: [0.0; 3],
		}
	}

	/// Build from the flat SI arrays the packed config carries, laid out as
	/// [roll, pitch, yaw] x [kp, ki, kd, i_limit]. Returns None when no cascade gains
	/// were supplied (`attitude_hz <= 0`), which is the signal to keep the legacy PID.
	#[allow(clippy::too_many_arguments)]
	pub fn from_si_arrays(
		att: [f64; 12],
		rate: [f64; 12],
		out_limit_n: f64,
		hover_n: f64,
		k_thrust: f64,
		main_loop_hz: u32,
		attitude_hz: f64,
		lpf_hz: f64,
	) -> Option<Self>
	{
		if attitude_hz <= 0.0
		{
			return None;
		}
		let axes = |a: [f64; 12]| {
			let mut out = [SiAxis {
				kp: 0.0,
				ki: 0.0,
				kd: 0.0,
				i_limit: 0.0,
			}; 3];
			for i in 0..3
			{
				out[i] = SiAxis {
					kp: a[i * 4],
					ki: a[i * 4 + 1],
					kd: a[i * 4 + 2],
					i_limit: a[i * 4 + 3],
				};
			}
			out
		};
		Some(Self::new_si(
			axes(att),
			axes(rate),
			out_limit_n,
			hover_n,
			k_thrust,
			main_loop_hz,
			attitude_hz as u32,
			lpf_hz,
		))
	}

	/// The ATTITUDE loop's integral accumulators, for the Option-A integral state target.
	/// The attitude integral is the cascade's analogue of the single-loop PID's I-term
	/// (both accumulate ANGLE error); the rate loop's integral accumulates a rate error
	/// and is not the same quantity, so it is deliberately not exposed here.
	pub fn integrals_f32(&self) -> [f32; 3]
	{
		self.att.integrals_f32()
	}

	/// Matching clamp magnitudes for normalizing those integrals. A zero i_limit means
	/// "unclamped" in pid.c, so report 1.0 rather than 0.0 and avoid a divide-by-zero.
	pub fn i_clamps_f32(&self) -> [f32; 3]
	{
		self.att.i_clamps_f32()
	}

	/// The rate loop's filter coefficients, or None when filtering is off. Lets the GPU
	/// be handed exactly the filter the CPU runs.
	pub fn rate_lpf_coeffs(&self) -> Option<[f64; 5]>
	{
		self.rate.lpf_coeffs()
	}

	/// Sim ticks per cascade update (main_loop_hz / attitude_hz). Same reason as
	/// rate_lpf_coeffs: the GPU must be handed the CPU's own value, not recompute it.
	pub fn decimation(&self) -> u32
	{
		self.rate.decimation()
	}

	/// The cascade's inner (rate) stage, unstepped — the cascade controller's inner
	/// loop and the CTBR rivals' (ABI 38) are built from the SAME gains through this.
	pub fn rate_stage(&self) -> RateStageFw
	{
		let mut r = self.rate;
		r.reset();
		r
	}

	pub fn reset(&mut self)
	{
		self.att.reset();
		self.rate.reset();
		self.att_held = [0.0; 3];
	}

	/// One 1 kHz sim tick. The cascade updates every `decimation` ticks and its output
	/// is HELD in between (stabilizer_types.h RATE_DO_EXECUTE).
	pub fn step_rs(&mut self, q: [f64; 4], gyro: [f64; 3], target_rpy: [f64; 3]) -> [f64; 4]
	{
		// The attitude stage runs only on the rate stage's update ticks; on the others
		// the rate stage ignores its setpoint and re-mixes the held force.
		let sp = if self.rate.update_tick() { self.att.update(q, target_rpy) } else { [0.0; 3] };
		self.rate.step(sp, gyro, 0.0)
	}

	/// ABI 38: the attitude stage alone, on the cascade's own schedule — the rate
	/// setpoint the cascade WOULD hand its rate stage this tick, HELD between updates
	/// exactly like the force the rate stage holds. Advances the same tick counter
	/// `step_rs` does, so a teacher driven through this instead of `step_rs` keeps the
	/// cascade's timing. The PID teacher's CTBR label (Teacher::ctbr_label).
	pub fn att_stage_step(&mut self, q: [f64; 4], target_rpy: [f64; 3]) -> [f64; 3]
	{
		if self.rate.update_tick()
		{
			self.att_held = self.att.update(q, target_rpy);
		}
		self.rate.tick = self.rate.tick.wrapping_add(1);
		self.att_held
	}

	/// f32 entry point for the sim's hot path, mirroring `AttitudePidRs::step_pub`.
	// Kept: the f32 API twin of step_rs. The firmware PID is currently driven through
	// the f64 path; this is the entry point a sim hot-path caller uses, not dead weight.
	#[allow(dead_code)]
	pub fn step_f32(&mut self, q: [f32; 4], gyro: [f32; 3], t: [f32; 3]) -> [f32; 4]
	{
		let p = self.step_rs(
			[q[0] as f64, q[1] as f64, q[2] as f64, q[3] as f64],
			[gyro[0] as f64, gyro[1] as f64, gyro[2] as f64],
			[t[0] as f64, t[1] as f64, t[2] as f64],
		);
		[p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32]
	}

	/// The pwm every motor sits on at level and at rest — the cascade's own
	/// hover, computed through the SAME clamp-and-sqrt the mixer applies so it is
	/// bit-identical to `mix([0,0,0])` (pinned by level_at_rest_is_hover_on_all_motors).
	pub fn hover_pwm(&self) -> f64
	{
		self.rate.hover_pwm()
	}
}

#[inline]
fn clamp(v: f32, lo: f32, hi: f32) -> f32
{
	if v < lo
	{
		lo
	}
	else if v > hi
	{
		hi
	}
	else
	{
		v
	}
}

#[inline]
pub(crate) fn wrap_pi(mut a: f32) -> f32
{
	use ram_core::det_math::PI_F;
	while a > PI_F
	{
		a -= 2.0 * PI_F;
	}
	while a <= -PI_F
	{
		a += 2.0 * PI_F;
	}
	a
}

/// Body-to-world unit quaternion -> (roll, pitch, yaw) rad. Same form as the Python
/// twin's and `AttitudePidRs`', so the controllers cannot disagree about what attitude
/// they were handed.
///
/// CTRL-173 (ABI 111): f32 through the deterministic basic-op atan2/asin
/// (ram_core::det_math), bit-identical to the Metal pidfw_att_half / pidfw_step —
/// libm is not correctly rounded, so neither side may call it. The sim's quaternion
/// is f32, so narrowing `q` is lossless.
fn quat_to_euler(q: [f64; 4]) -> [f32; 3]
{
	quat_to_euler_f32([q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32])
}

/// CTRL-173: THE f32 det xyz Tait-Bryan euler (roll, pitch, yaw) of a (w, x, y, z) quaternion — the
/// kernel's `det_euler` twin, shared by the firmware cascade, the legacy PID and the hold wobble.
pub(crate) fn quat_to_euler_f32(q: [f32; 4]) -> [f32; 3]
{
	use ram_core::det_math::{asin_det, atan2_det, PI_2_F};
	let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
	let roll = atan2_det(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y));
	let sinp = 2.0 * (w * y - z * x);
	let pitch = if sinp >= 1.0
	{
		PI_2_F
	}
	else if sinp <= -1.0
	{
		-PI_2_F
	}
	else
	{
		asin_det(sinp)
	};
	let yaw = atan2_det(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
	[roll, pitch, yaw]
}

#[cfg(test)]
mod tests
{
	use super::*;

	/// SI gains for cf21_brushless, generated by wnn.control.pid_firmware
	/// (`_SiGains.from_firmware`) — the Python side owns the unit conversion.
	fn cf21bl() -> AttitudePidFirmwareRs
	{
		let att = [
			SiAxis {
				kp: 6.0,
				ki: 3.0,
				kd: 0.0,
				i_limit: 0.3490658503988659,
			},
			SiAxis {
				kp: 6.0,
				ki: 3.0,
				kd: 0.0,
				i_limit: 0.3490658503988659,
			},
			SiAxis {
				kp: 6.0,
				ki: 1.0,
				kd: 0.35,
				i_limit: 6.283185307179586,
			},
		];
		let rate = [
			SiAxis {
				kp: 0.03497110216713654,
				ki: 0.06994220433427308,
				kd: 0.00043713877708920673,
				i_limit: 0.5811946409141117,
			},
			SiAxis {
				kp: 0.03497110216713654,
				ki: 0.06994220433427308,
				kd: 0.00043713877708920673,
				i_limit: 0.5811946409141117,
			},
			SiAxis {
				kp: 0.02098266130028192,
				ki: 0.002920087030955901,
				kd: 0.0,
				i_limit: 2.909463863074547,
			},
		];
		AttitudePidFirmwareRs::new_si(
			att,
			rate,
			0.09999847409781033,
			0.09638325,
			0.2,
			1000,
			500,
			30.0,
		)
	}

	/// CTRL-173 (ABI 111): the coefficients are f32 — the f64 design value rounded once,
	/// so each sits within half an f32 ulp of the firmware/Python full-precision value.
	fn near_f32(got: f32, want: f64) -> bool
	{
		(got as f64 - want).abs() <= want.abs() * (f32::EPSILON as f64) * 0.5
	}

	#[test]
	fn lpf2p_matches_firmware_coefficients()
	{
		let f = Lpf2p::new(500.0, 30.0);
		// DC gain sum(b) / (1 + sum(a)) is 1 up to the f32 rounding of five coefficients.
		let dc = (f.b0 + f.b1 + f.b2) / (1.0 + f.a1 + f.a2);
		assert!((dc - 1.0).abs() < 1e-6, "DC gain {} != 1", dc);
		// Coefficients as computed by filter.c's lpf2pSetCutoffFreq, cross-checked
		// against the Python twin at full precision.
		assert!(near_f32(f.b0, 0.027859766117136024), "b0 {:.17}", f.b0);
		assert!(near_f32(f.b1, 0.05571953223427205), "b1 {:.17}", f.b1);
		assert!(near_f32(f.b2, 0.027859766117136024), "b2 {:.17}", f.b2);
		assert!(near_f32(f.a1, -1.475480443592646), "a1 {:.17}", f.a1);
		assert!(near_f32(f.a2, 0.5869195080611903), "a2 {:.17}", f.a2);
	}

	#[test]
	fn lpf2p_unit_step_settles_to_one()
	{
		let mut f = Lpf2p::new(500.0, 30.0);
		let mut last = 0.0;
		for _ in 0..400
		{
			last = f.apply(1.0);
		}
		// f32 filter: settles to its own (f32) DC gain, 1 within a few ulp.
		assert!((last - 1.0).abs() < 1e-6, "step settled to {}", last);
	}

	/// Golden trajectory from the validated Python reference. Any drift here means the
	/// two implementations have diverged — the whole point of keeping this test.
	/// CTRL-173 (ABI 111): the Rust cascade is f32 (the firmware's precision, and the only
	/// one Metal can reproduce) and the Python reference f64, so they agree to f32 rounding
	/// accumulated over the cascade (measured 3.3e-8), not 1e-12.
	#[test]
	fn matches_python_reference_golden_trajectory()
	{
		let mut pid = cf21bl();
		let q = [
			0.9985736925158005,
			0.04314138300279472,
			0.026909052982958412,
			0.016288172258609745,
		];
		let gyro = [0.10, -0.05, 0.02];
		let expect: [[f64; 4]; 6] = [
			[
				0.69357463426104093,
				0.74885607070686344,
				0.65925424456891057,
				0.6717273651512311,
			],
			[
				0.69357463426104093,
				0.74885607070686344,
				0.65925424456891057,
				0.6717273651512311,
			],
			[
				0.693651072532246,
				0.74904183162408855,
				0.65915253573442278,
				0.67154110722053029,
			],
			[
				0.693651072532246,
				0.74904183162408855,
				0.65915253573442278,
				0.67154110722053029,
			],
			[
				0.69372758009631286,
				0.74922767004288093,
				0.65905072630606443,
				0.67135466276125522,
			],
			[
				0.69372758009631286,
				0.74922767004288093,
				0.65905072630606443,
				0.67135466276125522,
			],
		];
		for (k, want) in expect.iter().enumerate()
		{
			let got = pid.step_rs(q, gyro, [0.0; 3]);
			for i in 0..4
			{
				assert!(
					(got[i] - want[i]).abs() < 1e-6,
					"step {} motor {}: got {:.17} want {:.17}",
					k,
					i,
					got[i],
					want[i]
				);
			}
		}
	}

	/// The 500 Hz cascade must hold its output across the intervening 1 kHz tick.
	#[test]
	fn output_is_held_across_the_decimated_tick()
	{
		let mut pid = cf21bl();
		let q = [0.99904822, 0.04361939, 0.0, 0.0];
		let a = pid.step_rs(q, [0.0; 3], [0.0; 3]);
		let b = pid.step_rs(q, [0.5, 0.0, 0.0], [0.0; 3]);
		assert_eq!(a, b, "output changed on a held tick");
	}

	/// Level and at rest, every motor must sit exactly at the hover PWM.
	#[test]
	fn level_at_rest_is_hover_on_all_motors()
	{
		let mut pid = cf21bl();
		let out = pid.step_rs([1.0, 0.0, 0.0, 0.0], [0.0; 3], [0.0; 3]);
		// Bit-identical to the stage's own hover (same f32 clamp-and-sqrt as the mixer),
		// and within f32 rounding of the f64 design value.
		assert!(out.iter().all(|v| v.to_bits() == pid.hover_pwm().to_bits()), "{out:?} vs hover {}", pid.hover_pwm());
		let hover = (0.09638325f64 / 0.2).sqrt();
		for (i, v) in out.iter().enumerate()
		{
			assert!(
				(v - hover).abs() < 1e-7,
				"motor {} = {} != hover {}",
				i,
				v,
				hover
			);
		}
	}

	/// A positive error on each axis must produce a CORRECTIVE (negative) torque on that
	/// axis and essentially none on the others — this is what catches a mixer sign flip.
	#[test]
	fn each_axis_produces_corrective_torque_without_cross_coupling()
	{
		let (kt, l, kd) = (0.2f64, 0.07071067811865477f64, 0.00569278844371417f64);
		for axis in 0..3
		{
			let mut pid = cf21bl();
			let half = (5.0f64).to_radians() / 2.0;
			let mut q = [half.cos(), 0.0, 0.0, 0.0];
			q[axis + 1] = half.sin();
			let pwm = pid.step_rs(q, [0.0; 3], [0.0; 3]);
			let t: Vec<f64> = pwm.iter().map(|p| kt * p * p).collect();
			let tau = [
				l * (-t[1] + t[3]),
				l * (-t[0] + t[2]),
				kd * (t[0] - t[1] + t[2] - t[3]),
			];
			assert!(
				tau[axis] < 0.0,
				"axis {} torque {} not corrective",
				axis,
				tau[axis]
			);
			for other in 0..3
			{
				if other != axis
				{
					// f32 mixer: h ± r does not cancel exactly, so the leak is f32 rounding
					// (≈1e-11 N·m measured) — five decades under the corrective torque.
					assert!(
						tau[other].abs() < 1e-9,
						"axis {} leaked {} onto axis {}",
						axis,
						tau[other],
						other
					);
				}
			}
		}
	}
}
