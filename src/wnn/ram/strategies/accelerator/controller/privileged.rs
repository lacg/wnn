//! CTRL-92 (ABI 72, Luiz 28/11/2026): the PRIVILEGED DAgger teacher ("learning by
//! cheating"). The teacher is never deployed, so it may read the episode's TRUE plant;
//! the WNN student stays model-free and is trained, scored and compared exactly as
//! before. OPT-IN (`teacher_privileged` on RewardGatedConfigPacked, `teacher_privileged`
//! on score_classical_baseline); off ⇒ nothing here is ever constructed.
//!
//! WHY (golden-cell audit, logs/controller/ctrl83/audit_2811): in the worst-wear
//! episodes the MPCOF teacher fails 41–72 % of the time and the failure is SATURATION —
//! the weak motor pinned at full pwm. Its offset-free observer already estimates the
//! asymmetry torque (oracle-fed row C ≈ row B), so knowing the trim alone adds little.
//! What it lacks is the per-motor thrust factor and the true mass, and an allocation
//! that, when the motors cannot deliver everything, keeps roll/pitch first, then the
//! collective, and sacrifices yaw last.
//!
//! WHAT THE TEACHER KNOWS (`TruePlant`, read off the sim after the episode's draw):
//! per-motor thrust factor f_i (wear, Disturbance.motor_asym), mass, the actuator
//! (lag up/down, idle floor), inertia (incl. the CTRL-89 scale) and the per-axis
//! torque scale (D7).
//!
//! WHAT IT DOES WITH IT (CtbrMpcOf::arm_privileged + `Governor`):
//!   1. MODEL: the cascade planner's axis plant uses the TRUE torque gain in the inner
//!      loop's commanded-force coordinates, c_a = (arm/I_a or 4·k_drag/I_z)·ts_a·ē_a with
//!      ē = [(f1+f3)/2, (f0+f2)/2, mean f] (thrust_i = f_i·t_cmd_i exactly in thrust
//!      space), and the TRUE lag. The observer runs on the same c and the true actuator,
//!      and starts the episode at the asymmetry offset the true factors imply at hover.
//!   2. HOVER ANCHOR at the true mass AND the true factors: the uniform pwm
//!      p* = √(m·g / (kt·Σf)) is the collective the label rides on.
//!   3. PRIORITY ALLOCATION: on every decision tick the planner's setpoint is pushed
//!      through a copy of the inner loop (RateStageFw::predict_update) and the firmware
//!      mixer. If any motor would leave [pwm_min, 1], the wanted per-motor thrusts are
//!      re-allocated inside each motor's TRUE range [f·kt·pwm_min², f·kt] — roll/pitch
//!      kept, then the collective, then yaw (`priority_allocate`, exact for the '+' quad)
//!      — and mapped back to the label.
//!
//! LABEL SEMANTICS ARE UNCHANGED: the label is the cascade bank vector [collective
//! deviation (pwm), p, q, r (rad/s)] that Teacher::ctbr_label always emitted, decided
//! every n_o ticks and held. Roll/pitch rates are the planner's own. The collective is
//! the caller's altitude-PD deviation + ff + Δc, ff = p* − anchor (the anchor the host's
//! flown stack already rides on: the student's collective anchor under DAgger — its
//! transport — and the inner stage's hover for the rival, which has none), Δc = the
//! allocator's collective shed. The yaw rate is shifted so the inner loop's yaw force
//! moves to the allocated one: Δr = ΔF_y / (kp + ki·dt_rate) (the rate PID's setpoint
//! gain; D acts on the measurement), clamped to the bank range.

use crate::actuator_spec::ActuatorSpec;
use crate::pid_firmware::RateStageFw;

/// The episode's TRUE plant (AttitudeSim::true_plant).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TruePlant
{
	/// Per-motor thrust multiplier ('+' order M0 front, M1 right, M2 rear, M3 left).
	pub factor: [f64; 4],
	pub mass: f64,
	pub actuator: ActuatorSpec,
	pub inertia: [f32; 3],
	/// D7 per-axis torque scale ([1, 1, 1] when off).
	pub torque_scale: [f64; 3],
	pub arm_length: f32,
	pub k_drag: f32,
	pub k_thrust: f64,
	pub gravity: f64,
}

impl TruePlant
{
	pub(crate) fn validate(&self) -> Result<(), String>
	{
		let pos = |v: f64| v.is_finite() && v > 0.0;
		if !self.factor.iter().all(|f| pos(*f))
			|| !pos(self.mass)
			|| !self.inertia.iter().all(|i| pos(*i as f64))
			|| !self.torque_scale.iter().all(|s| pos(*s))
			|| !pos(self.k_thrust)
			|| !pos(self.gravity)
			|| !pos(self.arm_length as f64)
			|| !pos(self.k_drag as f64)
		{
			return Err(format!(
				"privileged teacher: the true plant must be positive and finite (needs translation for the mass): {self:?}"
			));
		}
		Ok(())
	}

	/// Each motor's TRUE maximum thrust f_i·kt (N, pwm = 1).
	pub(crate) fn max_thrust(&self) -> [f64; 4]
	{
		self.factor.map(|f| f * self.k_thrust)
	}

	pub(crate) fn weight(&self) -> f64
	{
		self.mass * self.gravity
	}

	/// Hover thrust-to-weight with every attitude axis held (equal thrusts): 4·min U / W.
	#[cfg_attr(not(test), allow(dead_code))] // the probes / tests read it
	pub(crate) fn equal_thrust_tw(&self) -> f64
	{
		let u = self.max_thrust();
		4.0 * u.iter().cloned().fold(f64::INFINITY, f64::min) / self.weight()
	}

	/// Hover thrust-to-weight with yaw SACRIFICED (roll/pitch held: a0 = a2, a1 = a3):
	/// 2·(min(U0, U2) + min(U1, U3)) / W. Below 1 the episode is physically infeasible
	/// even for a perfect allocator (`--teacher-drop-infeasible`).
	pub(crate) fn yaw_sacrifice_tw(&self) -> f64
	{
		let u = self.max_thrust();
		2.0 * (u[0].min(u[2]) + u[1].min(u[3])) / self.weight()
	}

	/// The uniform pwm that hovers this plant: √(m·g / (kt·Σf)).
	pub(crate) fn hover_pwm(&self) -> f64
	{
		(self.weight() / (self.k_thrust * self.factor.iter().sum::<f64>())).sqrt()
	}

	/// Rotor force → body angular acceleration, geometry × inertia × torque scale only
	/// (cascade_dhat::torque_gains on the true inertia).
	fn geo_gains(&self) -> [f64; 3]
	{
		let c = crate::cascade_dhat::torque_gains(self.arm_length, self.k_drag, self.inertia);
		[c[0] * self.torque_scale[0], c[1] * self.torque_scale[1], c[2] * self.torque_scale[2]]
	}

	/// The planner's / observer's torque gain in the inner loop's COMMANDED axis-force
	/// coordinates: thrust_i = f_i·t_cmd_i, so a differential force F on a pair acts
	/// with the pair's mean factor (roll M1/M3, pitch M0/M2, yaw all four).
	pub(crate) fn planner_gains(&self) -> [f64; 3]
	{
		let f = self.factor;
		let e = [0.5 * (f[1] + f[3]), 0.5 * (f[0] + f[2]), 0.25 * (f[0] + f[1] + f[2] + f[3])];
		let g = self.geo_gains();
		[g[0] * e[0], g[1] * e[1], g[2] * e[2]]
	}

	/// The angular acceleration (rad/s²) the asymmetry alone produces at a uniform pwm
	/// `pwm` on every motor — what the offset-free observer converges to at hover.
	pub(crate) fn asym_accel(&self, pwm: f64) -> [f64; 3]
	{
		let a = self.factor.map(|f| f * self.k_thrust * pwm * pwm);
		let g = self.geo_gains();
		[g[0] * (a[3] - a[1]), g[1] * (a[2] - a[0]), g[2] * 0.25 * (a[0] - a[1] + a[2] - a[3])]
	}
}

/// The outcome of one priority allocation (actual per-motor thrusts, N).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Alloc
{
	pub thrust: [f64; 4],
	/// Roll/pitch could not be met even with collective and yaw given up.
	pub roll_pitch_shed: bool,
	/// Total thrust given up (wanted − allocated, N).
	pub collective_shed: f64,
	/// Yaw drag combination given up: (wanted − allocated) of (a0 + a2) − (a1 + a3), N.
	pub yaw_shed: f64,
}

/// LEXICOGRAPHIC priority allocation for the '+' quad, in actual per-motor thrust:
/// roll (a3 − a1) and pitch (a2 − a0) first, then the total Σa, then yaw
/// (a0 + a2) − (a1 + a3), each the closest feasible value to `want` given the ones
/// before it, within `lo[i] ≤ a_i ≤ hi[i]`. Exact (the problem separates into the
/// pitch pair P ± dp and the roll pair R ± dr: total = 2(P + R), yaw ∝ P − R).
pub(crate) fn priority_allocate(want: [f64; 4], lo: [f64; 4], hi: [f64; 4]) -> Alloc
{
	// Pair (i, j) with a_i = M − d, a_j = M + d: the d that can be met at all, and then
	// the interval M may take.
	let pair = |i: usize, j: usize| {
		let d_want = 0.5 * (want[j] - want[i]);
		let d = d_want.clamp(0.5 * (lo[j] - hi[i]), 0.5 * (hi[j] - lo[i]));
		let m_lo = (lo[i] + d).max(lo[j] - d);
		let m_hi = (hi[i] + d).min(hi[j] - d);
		(d, d != d_want, m_lo, m_hi.max(m_lo))
	};
	let (dp, shed_p, p_lo, p_hi) = pair(0, 2);
	let (dr, shed_r, r_lo, r_hi) = pair(1, 3);
	let p_want = 0.5 * (want[0] + want[2]);
	let r_want = 0.5 * (want[1] + want[3]);
	// Collective: S = P + R as close to the wanted one as the pairs allow.
	let s = (p_want + r_want).clamp(p_lo + r_lo, p_hi + r_hi);
	// Yaw: D = P − R, given S (the interval is non-empty whenever S is feasible).
	let d_lo = (2.0 * p_lo - s).max(s - 2.0 * r_hi);
	let d_hi = (2.0 * p_hi - s).min(s - 2.0 * r_lo);
	let d = (p_want - r_want).clamp(d_lo, d_hi.max(d_lo));
	let (p, r) = (0.5 * (s + d), 0.5 * (s - d));
	let thrust = [p - dp, r - dr, p + dp, r + dr];
	Alloc {
		thrust,
		roll_pitch_shed: shed_p || shed_r,
		collective_shed: 2.0 * (p_want + r_want - s),
		yaw_shed: 2.0 * ((p_want - r_want) - d),
	}
}

/// The firmware '+' mixer's per-motor COMMANDED thrust (N) for axis forces F = [roll,
/// pitch, yaw] around per-motor hover `h`, before its [0, kt] clamp (pid_firmware mix).
pub(crate) fn mixer_thrust(h: f64, f: [f64; 3]) -> [f64; 4]
{
	let (r, p, y) = (f[0] / 2.0, f[1] / 2.0, f[2]);
	[h - p + y, h - r - y, h + p + y, h + r - y]
}

/// Yaw sign per motor in the mixer (+ on M0/M2).
const YAW_SIGN: [f64; 4] = [1.0, -1.0, 1.0, -1.0];

/// The privileged teacher's per-episode knowledge and its saturation governor.
#[derive(Clone, Debug)]
pub(crate) struct Governor
{
	plant: TruePlant,
	/// p* = the true-plant uniform hover pwm.
	p_true: f64,
	/// The inner stage's own hover pwm (its mixer's operating point).
	p_inner: f64,
	/// ff = p* − anchor: added to the altitude PD's deviation in the label.
	ff: f64,
}

impl Governor
{
	/// `anchor_pwm` = the collective the host's flown stack rides on before the label's
	/// deviation: Some(the student's collective anchor) when the STUDENT flies the label
	/// (DAgger — its transport), None ⇒ the inner stage's own hover, for every host where
	/// the TEACHER flies through ExpertPilot / CtbrOverRate (rival, calibration, recorder),
	/// which carry no transport.
	pub(crate) fn new(plant: TruePlant, rate: &RateStageFw, anchor_pwm: Option<f64>) -> Result<Self, String>
	{
		plant.validate()?;
		let p_inner = rate.hover_pwm();
		let anchor = anchor_pwm.unwrap_or(p_inner);
		if !anchor.is_finite()
		{
			return Err(format!("privileged teacher: anchor pwm {anchor} must be finite"));
		}
		let p_true = plant.hover_pwm();
		Ok(Governor { plant, p_true, p_inner, ff: p_true - anchor })
	}

	pub(crate) fn p_true(&self) -> f64
	{
		self.p_true
	}

	/// The collective bank of the label: the PD deviation + ff + the allocator's shed.
	pub(crate) fn label_collective(&self, pd: f64, dc: f64) -> f64
	{
		pd + self.ff + dc
	}

	/// The pwm the inner stage would put on each motor for axis force `f` and post-mixer
	/// collective `c` (pwm over the inner hover), WITHOUT the final [0, 1] clamp and
	/// with the mixer's thrust clamp lifted — the loop's intent.
	fn wanted_pwm(&self, kt: f64, h: f64, f: [f64; 3], c: f64) -> [f64; 4]
	{
		mixer_thrust(h, f).map(|t| (t.max(0.0) / kt).sqrt() + c)
	}

	/// One decision: the planner's setpoint `sp` and the PD deviation `pd` in, the
	/// governed setpoint and the collective shed Δc out (Δc is added to the label's
	/// collective until the next decision). Unsaturated ⇒ (sp, 0) unchanged.
	pub(crate) fn govern(&self, rate: &RateStageFw, sp: [f64; 3], gyro: [f32; 3], pd: f64, r_max: f64) -> ([f64; 3], f64, Option<Alloc>)
	{
		let g = [gyro[0] as f64, gyro[1] as f64, gyro[2] as f64];
		let f = rate.predict_update(sp, g);
		let (kt, h) = (rate.k_thrust(), rate.hover_thrust_n());
		let c = (self.p_true - self.p_inner) + pd;
		let pmin = self.plant.actuator.pwm_min as f64;
		let pw = self.wanted_pwm(kt, h, f, c);
		if pw.iter().all(|p| (pmin..=1.0).contains(p))
		{
			return (sp, 0.0, None);
		}
		let u = self.plant.max_thrust();
		let want: [f64; 4] = std::array::from_fn(|i| u[i] * pw[i].max(0.0).powi(2));
		let lo = u.map(|v| v * pmin * pmin);
		let al = priority_allocate(want, lo, u);
		let target: [f64; 4] = std::array::from_fn(|i| (al.thrust[i] / u[i]).max(0.0).sqrt());
		// A motor the allocation pins at a bound must land there: the fit weighs it heavily.
		let w: [f64; 4] = std::array::from_fn(|i| {
			let pinned = al.thrust[i] >= u[i] * (1.0 - 1e-9) || al.thrust[i] <= lo[i] * (1.0 + 1e-9);
			if pinned { PINNED_WEIGHT } else { 1.0 }
		});
		let (c2, y2) = fit_collective_yaw(kt, h, f, c, target, w);
		let y2 = y2.clamp(-rate.out_limit_n(), rate.out_limit_n());
		let gy = rate.axis_gains(2);
		let gain = gy.kp + gy.ki * rate.dt_rate();
		let r = if gain > 0.0 { (sp[2] + (y2 - f[2]) / gain).clamp(-r_max, r_max) } else { sp[2] };
		([sp[0], sp[1], r], c2 - c, Some(al))
	}
}

/// Weight of a motor the allocation pins at its true bound, in the label fit.
const PINNED_WEIGHT: f64 = 100.0;

/// Weighted least-squares (Gauss–Newton) fit of the two quantities the label can still move —
/// the uniform post-mixer collective c and the yaw axis force y — so the mixer's pwm
/// matches the allocated per-motor pwm `target`; roll/pitch forces stay `f`'s.
fn fit_collective_yaw(kt: f64, h: f64, f: [f64; 3], c0: f64, target: [f64; 4], w: [f64; 4]) -> (f64, f64)
{
	let (mut c, mut y) = (c0, f[2]);
	for _ in 0..6
	{
		let t = mixer_thrust(h, [f[0], f[1], y]);
		let (mut jtj, mut jtr) = ([[0.0f64; 2]; 2], [0.0f64; 2]);
		for i in 0..4
		{
			let ti = t[i].clamp(1e-9 * kt, kt);
			let res = (ti / kt).sqrt() + c - target[i];
			let dy = if t[i] > 0.0 && t[i] < kt { YAW_SIGN[i] / (2.0 * (kt * ti).sqrt()) } else { 0.0 };
			let j = [1.0, dy];
			for a in 0..2
			{
				jtr[a] += w[i] * j[a] * res;
				for b in 0..2
				{
					jtj[a][b] += w[i] * j[a] * j[b];
				}
			}
		}
		// Ridge on y keeps the step bounded when no motor is in its live range.
		jtj[1][1] += 1e-9;
		let det = jtj[0][0] * jtj[1][1] - jtj[0][1] * jtj[1][0];
		if !(det.abs() > 0.0)
		{
			break;
		}
		let dc = -(jtj[1][1] * jtr[0] - jtj[0][1] * jtr[1]) / det;
		let dy = -(jtj[0][0] * jtr[1] - jtj[1][0] * jtr[0]) / det;
		c += dc;
		y += dy;
		if dc.abs() < 1e-12 && dy.abs() < 1e-12
		{
			break;
		}
	}
	(c, y)
}

/// CTRL-92: a TRAINING host's per-episode hook — after the episode's plant draw, the
/// teacher's reset() and the student's collective anchor. Off (`teacher_privileged`
/// false) ⇒ returns false and touches nothing. On ⇒ arms the teacher on
/// `sim.true_plant()` riding `anchor_pwm` (Governor::new), and returns whether the episode is
/// physically infeasible (yaw-sacrificing T/W < 1) under `teacher_drop_infeasible`.
pub(crate) fn arm_training_episode(
	teacher: &mut crate::optimal::Teacher,
	sim: &crate::controller::AttitudeSim,
	cfg: &crate::dagger_train::RewardGatedConfigPacked,
	anchor_pwm: Option<f64>,
) -> bool
{
	if !cfg.teacher_privileged
	{
		return false;
	}
	let plant = sim.true_plant();
	teacher
		.arm_privileged(&plant, anchor_pwm)
		.unwrap_or_else(|e| panic!("teacher_privileged (validated before the first episode): {e}"));
	cfg.teacher_drop_infeasible && plant.yaw_sacrifice_tw() < 1.0
}
