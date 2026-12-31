//! CPU (rayon) batch controller scorer — the CPU twin of score_controllers_metal.
//!
//! Used when WNN_CONTROLLER_GPU_EVAL=0 (the IDS worker owns the GPU: its non-preemptible
//! kernels starve the controller's Metal command buffer for tens of minutes). Rolls out
//! each controller on its OWN thread-local clone (WnnController: Clone, 09/07/2026),
//! rayon-parallel across the population — so the GA scoring uses all allotted cores
//! instead of the old serial Python per-step loop.
//!
//! Returns 12-metric rows to match the GPU scorer's contract. It computes the 5 metrics
//! the GA fitness (ControllerHarmonic: err²+stable+jerk+mono) actually ranks — reward,
//! err_rad, stable, jerk, mono. The 7 transient/display metrics (steady, rise,
//! settle×2, itae, iae, ise) are left 0.0 here; the held-out REPORT (once per stage)
//! still uses the GPU scorer for those.
//!
//! SEMANTICS UNIFIED 12/07/2026 (Luiz order): mono = the LAST decision step's
//! thermometer violations per episode, jerk = per-episode mean of |Δpwm| —
//! both averaged over episodes, exactly the GPU kernel's aggregation (and the
//! old serial Python fallback's "last emitted thermometer" for mono). The
//! original rayon port accidentally accumulated mono per-step / jerk globally;
//! runs searched before this date rank fitness under the old semantics.
//!
//! CTRL-54 (22/11/2026): same metric SEMANTICS as the kernel, NOT bit-identical results.
//! This path runs the f64 Mahony estimator (estimator.rs), libm transcendentals and f64
//! metric sums; the kernel runs f32 / Metal fast-math. Episodes agree to ~1e-6 relative until
//! an ulp lands on a feature threshold and the episode forks (~1e-3); production batches
//! differ by ~1e-3 relative on err/steady/reward — enough to reorder near-tied genomes, so
//! switching scorer device mid-run can fork a GA run. Tolerance pinned in
//! ctrl54_e2e_parity_tests.rs (the older 2e-2 sweeps in metal_controller.rs cannot see it).

use crate::controller::{
	monotonicity_violations_core,
	AttitudeSim, WnnController,
};
use pyo3::prelude::*;
use rayon::prelude::*;

/// Metrics in a scorer row before ABI 51 appended the hold-window column (rows 17,
/// 18). The byte-identity pins captured on earlier ABIs digest exactly this prefix.
#[cfg(test)]
pub(crate) const PRE_ABI51_ROW_METRICS: usize = 17;

/// Metrics in a scorer row (ABI 60: 19 → 20, row 19 = the mid-window mean err).
pub(crate) const ROW_METRICS: usize = 20;

/// ABI 60 (docs/ctrl58_a2_prereg.md, Amendment 19/11): the MID window of the `mid` scorer row
/// is `mid_window_start(steps) <= t < tail_start` — after the plant-bound first 15% of the
/// episode, before the hold window (the last 20%, `steady`). THE one definition in Rust:
/// ceil(0.15·steps) in exact integer arithmetic (the kernel twin is `(3u * P.steps + 19u) /
/// 20u`), so the CPU and the kernel can never disagree on a boundary step.
pub(crate) const MID_START_FRAC: (usize, usize) = (3, 20); // 0.15
pub(crate) fn mid_window_start(steps: usize) -> usize
{
	(MID_START_FRAC.0 * steps + MID_START_FRAC.1 - 1) / MID_START_FRAC.1
}

/// One episode's `mid` value (rad): the mean err over the mid window when the episode
/// reached the hold window (so the mid window is complete); an episode that ended before it
/// contributes its whole-episode mean — the fallback `steady` uses (HoldPolicy::FallbackWhole).
/// CTRL-173 (ABI 114): f32, the kernel's arithmetic (episode_acc.rs EpisodeAcc::finish calls it).
pub(crate) fn mid_episode_mean(mid_sum: f32, mid_cnt: u32, tail_cnt: u32, whole: f32) -> f32
{
	if tail_cnt > 0 && mid_cnt > 0
	{
		mid_sum / mid_cnt as f32
	}
	else
	{
		whole
	}
}

/// The Metal kernel's per-episode hold-window value for an episode that never reached
/// the window (out_effort slots 5-6): −1, impossible for a mean of magnitudes.
pub(crate) const HOLD_NOT_REACHED: f32 = -1.0;

/// The hold-window column's aggregate: the mean over the `reached` episodes (the rival
/// scorers' convention), NaN when no episode reached the window.
pub(crate) fn hold_mean(sum: f64, reached: usize) -> f64
{
	if reached > 0 { sum / reached as f64 } else { f64::NAN }
}

/// The WNN CPU scorer's plant as built for a call (the airframe, the fixed motor lag, the
/// translation config's real-life plant options). CTRL-172: shared with the flight stack, whose
/// shadow and home plant must be this sim.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scorer_sim(dt: f32, arm: f32, k_thrust: f32, k_drag: f32, inertia: [f32; 3], gravity: f32, motor_lag_s: f32, stage1: Option<&crate::stage1::Stage1Cfg>) -> AttitudeSim
{
	let mut sim = AttitudeSim::new(dt, arm, k_thrust, k_drag, inertia, gravity);
	if motor_lag_s > 0.0
	{
		sim.set_motor_lag(motor_lag_s);
	}
	// ABI 32: real-life plant options ride the translation config (OFF calls nothing).
	if let Some(s1) = stage1
	{
		s1.plant.apply(&mut sim);
	}
	sim
}

/// CTRL-172: one controller's flight-stack configuration from a scorer call's parts — the plant
/// rollout_one_sf builds (scorer_sim) and the controller with its observer actuator armed on it, as
/// rollout_one_sf arms it before its episodes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn wnn_stack_parts(
	mut c: WnnController,
	ctrl_index: usize,
	q0: &[f32],
	omega0: &[f32],
	num_eps: usize,
	steps: usize,
	dt: f32,
	arm_kt_kd: [f32; 3],
	inertia: [f32; 3],
	gravity: f32,
	motor_lag_s: f32,
	target: [f32; 3],
	dist: Option<crate::episode_arm::DistSpec>,
	dist_seed: u64,
	stage1: Option<crate::stage1::Stage1Cfg>,
) -> crate::flight_stack_shared::WnnStackParts
{
	let [arm, k_thrust, k_drag] = arm_kt_kd;
	let sim = scorer_sim(dt, arm, k_thrust, k_drag, inertia, gravity, motor_lag_s, stage1.as_ref());
	c.set_observer_actuator_core(stage1.as_ref().map_or(sim.actuator(), |s| s.stress.design.actuator(sim.actuator())));
	crate::flight_stack_shared::WnnStackParts {
		controller: c,
		ctrl_index,
		sim,
		s1: stage1,
		q0: q0[..4 * num_eps].to_vec(),
		omega0: omega0[..3 * num_eps].to_vec(),
		steps,
		dt,
		dist,
		dist_seed,
		target,
		anchor: crate::wnn_pilot::WnnAnchor { gravity, k_thrust },
	}
}

/// Roll out ONE controller over `num_eps` episodes with EXPLICIT initial conditions
/// (q0/omega0, same contract as score_controllers_metal) and return a 12-metric row.
/// Mirrors eval_closed_loop_rs's inner loop; the caller supplies a clone it may mutate.
/// pub(crate): the GPU parity suite (metal_controller.rs tests) scores through THIS
/// to pin CPU-scorer ↔ kernel agreement on all 5 fitness metrics.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rollout_one(
	c: &mut WnnController,
	q0: &[f32],
	omega0: &[f32],
	num_eps: usize,
	steps: usize,
	dt: f32,
	arm: f32,
	k_thrust: f32,
	k_drag: f32,
	inertia: [f32; 3],
	gravity: f32,
	motor_lag_s: f32,
	target: [f32; 3],
	dist_enabled: bool,
	dist_tau_bias: [f32; 3],
	dist_gust_sigma: f32,
	dist_gust_tau_c: f32,
	dist_motor_asym: [f32; 4],
	dist_gyro_sigma: f32,
	dist_gyro_bias_walk: f32,
	dist_accel_sigma: f32,
	dist_seed: u64,
	dist_dropout_prob: f32,
	dist_dropout_len_steps: u32,
	dist_obs_delay_steps: u32,
	dist_torque_scale_jitter: f32,
	levels_per_motor: usize,
	num_motors: usize,
	geometry: Option<&[[f32; 9]]>,
	rotor_asym: Option<&[f32]>,
	alloc: Option<&crate::residual_baseline::ResidualBaseline>,
	residual_scale: f32,
	residual_clamp: f32,
	trace: Option<&mut Vec<Vec<f64>>>,
	stage1: Option<&crate::stage1::Stage1Cfg>,
	axes: Option<&mut crate::axis_split::AxisAcc>,
	ep_errs: Option<&mut crate::episode_tail::EpisodeErrSink>,
) -> [f64; ROW_METRICS]
{
	rollout_one_core(
		c,
		q0,
		omega0,
		num_eps,
		steps,
		dt,
		arm,
		k_thrust,
		k_drag,
		inertia,
		gravity,
		motor_lag_s,
		target,
		dist_enabled,
		dist_tau_bias,
		dist_gust_sigma,
		dist_gust_tau_c,
		dist_motor_asym,
		dist_gyro_sigma,
		dist_gyro_bias_walk,
		dist_accel_sigma,
		dist_seed,
		dist_dropout_prob,
		dist_dropout_len_steps,
		dist_obs_delay_steps,
		dist_torque_scale_jitter,
		levels_per_motor,
		num_motors,
		geometry,
		rotor_asym,
		alloc,
		residual_scale,
		residual_clamp,
		trace,
		stage1,
		axes,
		ep_errs,
		None,
		None,
		None,
	)
}

/// rollout_one with the CTRL-101 per-episode tracking sink: Some(buf) ⇒ push
/// ref_table::TRACK_SINK floats per episode (needs stage1.track). Measurement only.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rollout_one_core(
	c: &mut WnnController,
	q0: &[f32],
	omega0: &[f32],
	num_eps: usize,
	steps: usize,
	dt: f32,
	arm: f32,
	k_thrust: f32,
	k_drag: f32,
	inertia: [f32; 3],
	gravity: f32,
	// AXIS F (19/09/2026): Molchanov eq. (7) motor lag as the 2% SETTLING time
	// T (s), the same quantity score_controllers_metal's motor_lag_s carries.
	// 0.0 = OFF = the anchor plant (set_motor_lag is not even called).
	motor_lag_s: f32,
	target: [f32; 3],
	dist_enabled: bool,
	dist_tau_bias: [f32; 3],
	dist_gust_sigma: f32,
	dist_gust_tau_c: f32,
	dist_motor_asym: [f32; 4],
	dist_gyro_sigma: f32,
	dist_gyro_bias_walk: f32,
	dist_accel_sigma: f32,
	dist_seed: u64,
	// W2.4 D5/D6/D7 — 0-defaults = exactly-off (bit-identical legacy rollout).
	dist_dropout_prob: f32,
	dist_dropout_len_steps: u32,
	dist_obs_delay_steps: u32,
	dist_torque_scale_jitter: f32,
	levels_per_motor: usize,
	num_motors: usize,
	// Overactuated Phase 1: None = the legacy quad sim (bit-identical
	// pre-geometry path via step()). Some(rows) ⇒ step_n on the N-rotor
	// geometry (rows already validated + rotor_asym applied by the caller).
	geometry: Option<&[[f32; 9]]>,
	rotor_asym: Option<&[f32]>,
	// Overactuated Phase 2: allocator-LQR residual baseline (twin of the
	// kernel's alloc_step path). When set, the WNN output is a signed
	// residual: pwm = clamp(base + clamp((wnn−0.5)·scale, ±rclamp), 0..1).
	// Caller guarantees num_rotors == num_motors and action_repeat == 1.
	alloc: Option<&crate::residual_baseline::ResidualBaseline>,
	residual_scale: f32,
	residual_clamp: f32,
	// D1 diagnostic (06/08/2026): per-step attitude-error sink. Some(buf) ⇒ push one
	// Vec<f64> per episode (radians, one entry per executed step — diverged episodes
	// are shorter). None on every scoring path — tracing must never perturb scoring.
	trace: Option<&mut Vec<Vec<f64>>>,
	// SCOPE C STAGE 1 (13/08/2026): the vertical channel, as ONE config object
	// (house rule — this list is already 30+ params). None ⇒ the attitude-only
	// rollout, bit-identical to every pre-13/08 result. Caller has validated it
	// against num_eps before the rayon fan-out.
	stage1: Option<&crate::stage1::Stage1Cfg>,
	// ABI 56: OPT-IN per-axis split of this rollout's err / steady (axis_split.rs,
	// HoldPolicy::FallbackWhole = this scorer's steady accounting). Measurement only —
	// None on every scoring path that did not ask (score_controllers_cpu(axis_out=None)).
	axes: Option<&mut crate::axis_split::AxisAcc>,
	// ABI 59 (CTRL-58): OPT-IN per-episode tail sink — each episode's mean err (deg, diverged
	// → the gate's err limit). Measurement only; None on every call that did not ask.
	ep_errs: Option<&mut crate::episode_tail::EpisodeErrSink>,
	track_sink: Option<&mut Vec<f64>>,
	// CTRL-101 (ABI 79): OPT-IN per-physical-step trace of the selected tracking episodes
	// (track_trace.rs). Measurement only; None on every call that did not ask.
	track_trace: Option<&mut crate::track_trace::TrackTrace>,
	// CTRL-110 (ABI 84): OPT-IN per-episode track-fail verdict (track_fail.rs). Measurement only;
	// None on every call that did not ask.
	track_fail: Option<&mut crate::track_fail::TrackFailAcc>,
) -> [f64; ROW_METRICS]
{
	rollout_one_sf(
		c,
		q0,
		omega0,
		num_eps,
		steps,
		dt,
		arm,
		k_thrust,
		k_drag,
		inertia,
		gravity,
		motor_lag_s,
		target,
		dist_enabled,
		dist_tau_bias,
		dist_gust_sigma,
		dist_gust_tau_c,
		dist_motor_asym,
		dist_gyro_sigma,
		dist_gyro_bias_walk,
		dist_accel_sigma,
		dist_seed,
		dist_dropout_prob,
		dist_dropout_len_steps,
		dist_obs_delay_steps,
		dist_torque_scale_jitter,
		levels_per_motor,
		num_motors,
		geometry,
		rotor_asym,
		alloc,
		residual_scale,
		residual_clamp,
		trace,
		stage1,
		axes,
		ep_errs,
		track_sink,
		track_trace,
		track_fail,
		None,
		None,
		None,
	)
}

/// CTRL-147 (ABI 91): rollout_one_core + the opt-in SimpleFlight return sink (sf_reward.rs SfSum,
/// THE RETURN RULE). Measurement only: None on every call that did not ask; Some never moves a
/// row value, a tracking sink or a trace (pinned: ctrl147_sf_scorer_tests).
#[allow(clippy::too_many_arguments)]
pub(crate) fn rollout_one_sf(
	c: &mut WnnController,
	q0: &[f32],
	omega0: &[f32],
	num_eps: usize,
	steps: usize,
	dt: f32,
	arm: f32,
	k_thrust: f32,
	k_drag: f32,
	inertia: [f32; 3],
	gravity: f32,
	// AXIS F (19/09/2026): Molchanov eq. (7) motor lag as the 2% SETTLING time
	// T (s), the same quantity score_controllers_metal's motor_lag_s carries.
	// 0.0 = OFF = the anchor plant (set_motor_lag is not even called).
	motor_lag_s: f32,
	target: [f32; 3],
	dist_enabled: bool,
	dist_tau_bias: [f32; 3],
	dist_gust_sigma: f32,
	dist_gust_tau_c: f32,
	dist_motor_asym: [f32; 4],
	dist_gyro_sigma: f32,
	dist_gyro_bias_walk: f32,
	dist_accel_sigma: f32,
	dist_seed: u64,
	// W2.4 D5/D6/D7 — 0-defaults = exactly-off (bit-identical legacy rollout).
	dist_dropout_prob: f32,
	dist_dropout_len_steps: u32,
	dist_obs_delay_steps: u32,
	dist_torque_scale_jitter: f32,
	levels_per_motor: usize,
	num_motors: usize,
	// Overactuated Phase 1: None = the legacy quad sim (bit-identical
	// pre-geometry path via step()). Some(rows) ⇒ step_n on the N-rotor
	// geometry (rows already validated + rotor_asym applied by the caller).
	geometry: Option<&[[f32; 9]]>,
	rotor_asym: Option<&[f32]>,
	// Overactuated Phase 2: allocator-LQR residual baseline (twin of the
	// kernel's alloc_step path). When set, the WNN output is a signed
	// residual: pwm = clamp(base + clamp((wnn−0.5)·scale, ±rclamp), 0..1).
	// Caller guarantees num_rotors == num_motors and action_repeat == 1.
	alloc: Option<&crate::residual_baseline::ResidualBaseline>,
	residual_scale: f32,
	residual_clamp: f32,
	// D1 diagnostic (06/08/2026): per-step attitude-error sink. Some(buf) ⇒ push one
	// Vec<f64> per episode (radians, one entry per executed step — diverged episodes
	// are shorter). None on every scoring path — tracing must never perturb scoring.
	mut trace: Option<&mut Vec<Vec<f64>>>,
	// SCOPE C STAGE 1 (13/08/2026): the vertical channel, as ONE config object
	// (house rule — this list is already 30+ params). None ⇒ the attitude-only
	// rollout, bit-identical to every pre-13/08 result. Caller has validated it
	// against num_eps before the rayon fan-out.
	stage1: Option<&crate::stage1::Stage1Cfg>,
	// ABI 56: OPT-IN per-axis split of this rollout's err / steady (axis_split.rs,
	// HoldPolicy::FallbackWhole = this scorer's steady accounting). Measurement only —
	// None on every scoring path that did not ask (score_controllers_cpu(axis_out=None)).
	mut axes: Option<&mut crate::axis_split::AxisAcc>,
	// ABI 59 (CTRL-58): OPT-IN per-episode tail sink — each episode's mean err (deg, diverged
	// → the gate's err limit). Measurement only; None on every call that did not ask.
	mut ep_errs: Option<&mut crate::episode_tail::EpisodeErrSink>,
	mut track_sink: Option<&mut Vec<f64>>,
	// CTRL-101 (ABI 79): OPT-IN per-physical-step trace of the selected tracking episodes
	// (track_trace.rs). Measurement only; None on every call that did not ask.
	mut track_trace: Option<&mut crate::track_trace::TrackTrace>,
	// CTRL-110 (ABI 84): OPT-IN per-episode track-fail verdict (track_fail.rs). Measurement only;
	// None on every call that did not ask.
	mut track_fail: Option<&mut crate::track_fail::TrackFailAcc>,
	// CTRL-147 (ABI 91): OPT-IN SimpleFlight return (sf_reward.rs). Measurement only.
	mut sf: Option<&mut crate::sf_reward::SfSum>,
	// CTRL-151 (ABI 98): OPT-IN hold tilt wobble (tilt_wobble.rs), one value per episode. Measurement
	// only; None on every call that did not ask. The caller has refused a tracking dispatch.
	mut wob: Option<&mut crate::tilt_wobble::WobbleSink>,
	// CTRL-173 (ABI 114): OPT-IN per-step trajectory trace (traj_trace.rs). Measurement only; None on
	// every call that did not ask.
	mut traj: Option<&mut crate::traj_trace::TrajTrace>,
) -> [f64; ROW_METRICS]
{
	let mut sim = scorer_sim(dt, arm, k_thrust, k_drag, inertia, gravity, motor_lag_s, stage1);
	// CTRL-172: the episode arming's disturbance and the student's anchor constants (one object each).
	let dist = dist_enabled.then_some(crate::episode_arm::DistSpec {
		tau_bias: dist_tau_bias,
		gust_sigma: dist_gust_sigma,
		gust_tau_c: dist_gust_tau_c,
		motor_asym: dist_motor_asym,
		gyro_sigma: dist_gyro_sigma,
		gyro_bias_walk: dist_gyro_bias_walk,
		accel_sigma: dist_accel_sigma,
		dropout_prob: dist_dropout_prob,
		dropout_len_steps: dist_dropout_len_steps,
		obs_delay_steps: dist_obs_delay_steps,
		torque_scale_jitter: dist_torque_scale_jitter,
	});
	let anchor = crate::wnn_pilot::WnnAnchor { gravity, k_thrust };
	// ABI 35: the student's d̂ observer subtracts the plant's LAGGED actuator — the
	// plant's own actuator (CTRL-86: up/down lag + idle floor; symmetric ⇒ ABI 64).
	// CTRL-83 D1 (ABI 66): under a design-model override the twin is the DESIGN actuator
	// (the WNN, like every rival, keeps its design-time knowledge); MATCHED ⇒ the plant's.
	c.set_observer_actuator_core(stage1.map_or(sim.actuator(), |s| s.stress.design.actuator(sim.actuator())));
	// G5: what the per-step attitude error is measured against (LEVEL = legacy).
	let att_ref = stage1.map_or(crate::att_err_ref::AttErrRef::LEVEL, |s| s.att_ref);
	if let Some(rows) = geometry
	{
		// Validated in score_controllers_cpu before the rayon fan-out; these
		// cannot fail here (non-empty rows, asym len == N).
		sim
			.set_geometry_core(rows.to_vec())
			.expect("validated geometry");
		sim
			.set_rotor_asym_core(rotor_asym.map(|a| a.to_vec()))
			.expect("validated rotor_asym");
	}
	// Excess-effort precompute (kernel twin): B columns of the TRUE table
	// (per-unit-thrust wrench contributions) + effective k (asym baked), and
	// the nominal pinv rows from the alloc baseline. Only on alloc runs.
	let alloc_ab = alloc.and_then(|r| r.alloc());
	let excess_geo: Option<(Vec<[f32; 6]>, Vec<f32>)> = match (geometry, alloc_ab)
	{
		(Some(rows), Some(_)) =>
		{
			let geo = crate::overactuated::RotorGeometry::from_rows(rows).expect("validated geometry");
			let b = geo.allocation_matrix(); // 6×N, b[row][rotor]
			let n_r = geo.num_rotors();
			let bcols: Vec<[f32; 6]> = (0..n_r)
				.map(|i| [b[0][i], b[1][i], b[2][i], b[3][i], b[4][i], b[5][i]])
				.collect();
			let keff: Vec<f32> = geo
				.rotors
				.iter()
				.enumerate()
				.map(|(i, r)| r.k_thrust * rotor_asym.map_or(1.0, |a| a[i]))
				.collect();
			Some((bcols, keff))
		}
		_ => None,
	};
	// CTRL-173 (ABI 112): the row is row_agg.rs RowAgg over the f32 episode accumulator (episode_acc.rs) —
	// the kernel's per-episode arithmetic and the Metal readback's host aggregation, shared verbatim, so a
	// CPU row is byte-identical to the Metal row of the same (bit-identical) episodes.
	let mut agg = crate::row_agg::RowAgg::default();
	let tail_start = crate::episode_acc::tail_start(steps);
	let dt_f = dt as f64;

	for ep in 0..num_eps
	{
		// 14/07/2026: cooperative SIGTERM cancellation on the SCORE path (the GPU
		// scorer already polls; the CPU scorer did not, so a paused re-eval waited
		// out the whole num_eps×steps batch — ~80s — before the dump could land).
		// Poll per episode: a ~1 ns Relaxed atomic load, negligible vs one 2000-step
		// episode. On cancel, bail with the aggregate over episodes done so far; the
		// caller is unwinding to dump+resume, and resume re-evaluates anyway, so the
		// partial value is discarded (never selected on).
		if ram_core::cancel::check_cancel()
		{
			break;
		}
		if track_trace.as_ref().is_some_and(|tr| tr.skips(ep))
		{
			continue;
		}
		// CTRL-172: the episode start — the controller (wnn_pilot) and the plant (episode_arm),
		// one code path with the flight stack (FlightStackBatch).
		let (q, om) = crate::episode_arm::episode_ic(q0, omega0, ep);
		crate::wnn_pilot::begin_wnn_episode(c, stage1, ep, q, dist_seed, anchor);
		crate::episode_arm::arm_sim_episode(&mut sim, stage1, ep, q, om, dist.as_ref(), dist_seed);

		if let Some(a) = axes.as_deref_mut()
		{
			a.begin_episode();
		}
		if let Some(tr) = traj.as_deref_mut()
		{
			tr.begin_episode();
		}
		let mut acc = crate::episode_acc::EpisodeAcc::new(steps, dt);
		// CTRL-173 (ABI 115): this episode's residual baseline (state reset) and its last composed command.
		let mut res_ep = alloc.map(|r| r.episode());
		let mut last_composed = vec![0.0f32; num_motors];
		// L3: this episode's altitude integrator (a fresh copy of the prototype).
		let mut alt_int = stage1.map_or(crate::altitude_integrator::AltitudeIntegrator::OFF, |s| s.alt_int);
		let mut prev_pwm = vec![0.5f32; num_motors];
		let miss_diag = std::env::var("WNN_CONTROLLER_MISS_DIAG").map(|v| v == "1").unwrap_or(false);
		let mut first_step = true;
		let mut diverged = false;
		let mut ep_trace: Vec<f64> = if trace.is_some()
		{
			Vec::with_capacity(steps)
		}
		else
		{
			Vec::new()
		};
		// CTRL-101: this episode's tracking record (None on the hold task).
		let mut trk = stage1.and_then(|s| s.track.as_ref()).map(|t| (t.record(ep), t.w0, t.crash_m));
		if let Some(f) = track_fail.as_deref_mut()
		{
			f.begin_episode();
		}
		if let Some(s) = sf.as_deref_mut()
		{
			s.begin_episode();
		}
		// CTRL-101 (ABI 79): trace THIS episode? (false whenever no trace was asked for.)
		// ABI 81: tracking OR hold — only the translation plant (stage1) has a position.
		let trace_ep = stage1.is_some() && track_trace.as_ref().is_some_and(|tr| tr.wants(ep));
		// This episode's first trace row (col 36 — and col 34 on HOLD — is backfilled from it at the end).
		let trace_first_row = track_trace.as_ref().map_or(0, |tr| tr.len_rows());
		let mut trace_pre = crate::track_trace::TracePre { alt_err_obs: f32::NAN, z_meas: f32::NAN };
		for _t in 0..steps
		{
			if sim.is_unstable()
			{
				diverged = true;
				if let Some((te, ..)) = trk.as_mut()
				{
					te.crash(_t);
				}
				if let Some(f) = track_fail.as_deref_mut()
				{
					f.diverged();
				}
				if let Some(s) = sf.as_deref_mut()
				{
					s.episode().end_unpaid();
				}
				break;
			}
			// CTRL-83 D3 (ABI 66): the payload step, at the START of its step (kernel twin).
			if let Some(m) = stage1.and_then(|s| s.stress.payload.mass_at(_t, s.mass[ep]))
			{
				sim.set_mass_core(m);
			}
			// ABI 56 (measurement only): the true heading at the IMU sample this step reads.
			// CTRL-173 (ABI 114): f32 det yaw (mahony_f32::yaw_det) — the kernel's fed-yaw sample twin.
			let yaw_true_feed = axes.as_ref().map(|_| crate::mahony_f32::yaw_det(sim.quaternion()));
			// CTRL-172: the decision (wnn_pilot::wnn_decide, the flight stack's) — the IMU, the
			// MEASURED vertical / horizontal observations (L3: alt_err integrator-shaped when on;
			// CTRL-101: the armed reference's row), then the controller step.
			// The step's observed gyro (read_imu is a pure read of the delayed IMU): the allocator baseline's
			// input and the CTRL-173 trajectory trace's IMU columns.
			let (gyro, accel) = if alloc.is_some() || traj.is_some() { sim.read_imu() } else { ([0.0; 3], [0.0; 3]) };
			let (mut pwm, pre) = crate::wnn_pilot::wnn_decide(c, &sim, stage1, ep, &mut alt_int, target, anchor);
			if trace_ep
			{
				trace_pre = pre;
			}
			// CTRL-147: a DECISION registers its normalised setpoint (the smoothness operand).
			if let Some(s) = sf.as_deref_mut()
			{
				if c.diag_last_step_was_decision()
				{
					s.episode().decision(c.ctbr_setpoint_norm().expect("sf_out validated: CTBR controllers"));
				}
			}
			if let (Some(a), Some(yt)) = (axes.as_deref_mut(), yaw_true_feed)
			{
				// The student's anchored heading drift (heading it steered on − truth); NaN
				// without an anchored yaw input (its heading is then not an angle).
				a.set_fed_yaw(if c.yaw_anchored() { crate::pid_firmware::wrap_pi(c.yaw_heading_est() - yt) } else { f32::NAN });
			}
			// DIAGNOSTIC (WNN_CONTROLLER_MISS_DIAG=1, 13/09/2026): per-step address
			// misses of the output layer and the accumulator, printed for the first
			// episode of each controller — the obs_pwm death investigation.
			if miss_diag && ep == 0 && _t < 400 && _t % 20 == 0
			{
				let acc = c.pwm_accumulator_obs();
				eprintln!(
					"[miss-diag] t={_t} empty={}/{} err={:.2}° acc={:.4},{:.4},{:.4},{:.4} pwm={:.3},{:.3},{:.3},{:.3}",
					c.last_output_empty_count(),
					num_motors * levels_per_motor,
					sim.attitude_error(None).to_degrees(),
					acc[0], acc[1], acc[2], acc[3],
					pwm[0], pwm[1], pwm[2], pwm[3]
				);
			}
			if let Some(rb) = res_ep.as_mut()
			{
				// Same q/gyro the kernel's residual baseline sees (true attitude,
				// noisy gyro). mono_last below stays the RAW WNN thermometer
				// (composition never touches output cells) — kernel-identical.
				// CTRL-173 (ABI 115): alloc / E5 PID / E5 firmware (residual_baseline.rs); a DECISION composes
				// and advances the baseline, a HOLD re-emits the last composed command (kernel last_pwm).
				if c.diag_last_step_was_decision()
				{
					let mut base = vec![0.0f32; num_motors];
					rb.base(sim.quaternion(), gyro, target, &mut base);
					// Mode-derived residual anchor (ABI 12; = NEUTRAL_DECODE under QUAD).
					let neutral = c.neutral_f32();
					for m in 0..num_motors
					{
						let r = ((pwm[m] - neutral) * residual_scale).max(-residual_clamp).min(residual_clamp);
						pwm[m] = (base[m] + r).max(0.0).min(1.0);
					}
					last_composed.copy_from_slice(&pwm[..num_motors]);
				}
				else
				{
					pwm[..num_motors].copy_from_slice(&last_composed);
				}
				// What FLIES is the composed command — tell the controller (the d̂
				// observer and, ABI 36, the actuator twin behind the obs_pwm feature
				// read pwm_applied), as the kernel stores the final command.
				c.observe_applied_slice(&pwm);
			}

			// Motor jerk: sqrt(Σ_m (Δpwm_m)²) per step (the L2 norm of the
			// per-step motor-delta vector) — EXACTLY the GPU kernel's formula
			// (controller_rollout.metal: sum_jerk += sqrt(dj); jerk_count++),
			// normalized PER EPISODE like out_jerk. First step has no prev.
			if !first_step
			{
				acc.jerk(&pwm[..num_motors], &prev_pwm);
			}
			prev_pwm.copy_from_slice(&pwm);
			first_step = false;
			// Allocation-effort: EXCESS vs the pinv optimum for the same
			// realized wrench on alloc runs (kernel twin — see the Metal
			// comment for why raw Σu² is gameable); raw Σ pwm² otherwise.
			if let (Some((bcols, keff)), Some(ab)) = (&excess_geo, alloc_ab)
			{
				let mut w6 = [0.0f32; 6];
				let mut sum_t2 = 0.0f32;
				for i in 0..num_motors
				{
					let pcl = pwm[i].clamp(0.0, 1.0);
					let t = keff[i] * pcl * pcl;
					sum_t2 += t * t;
					for j in 0..6
					{
						w6[j] += bcols[i][j] * t;
					}
				}
				let mut sum_topt2 = 0.0f32;
				for i in 0..num_motors
				{
					let row = &ab.rows[i];
					let mut topt = 0.0f32;
					for j in 0..6
					{
						topt += row[j] * w6[j];
					}
					let topt = topt.max(0.0);
					sum_topt2 += topt * topt;
				}
				acc.effort_value((sum_t2 - sum_topt2).max(0.0));
			}
			else
			{
				acc.effort_raw(&pwm[..num_motors]);
			}

			// Mono: keep the LAST decision step's violation count (the GPU's
			// mono_last / the serial fallback's "last emitted thermometer").
			// On action-repeat hold steps get_last_output_cells still holds the
			// decision step's cells, so this stays the decision value.
			if let Ok(mv) = monotonicity_violations_core(
				&c.get_last_output_cells(),
				levels_per_motor,
				num_motors,
				c.memory_mode_u8(),
				c.output_decode_u8(),
			)
			{
				acc.mono(mv as f32);
			}

			if geometry.is_some()
			{
				// Validated N == num_motors == pwm.len() → cannot fail here.
				sim.step_n_core(&pwm).expect("validated step_n");
			}
			else
			{
				// Legacy quad path — the EXACT pre-geometry call (bit-identical).
				sim.step([pwm[0], pwm[1], pwm[2], pwm[3]]);
			}
			if let Some(tr) = traj.as_deref_mut()
			{
				tr.push(&sim, [gyro, accel], &pwm, c.att_est_quat(), c.last_feature_vector_ref());
			}
			let err = att_ref.error(&sim);
			// CTRL-151: the hold tilt wobble's window sample (TRUE minus reference roll/pitch). Measurement only.
			if _t >= tail_start
			{
				if let Some(w) = wob.as_deref_mut()
				{
					// f32 det euler of the attitude minus that of the reference (CTRL-176) — the kernel's sample.
					let [roll, pitch, _] = crate::pid_firmware::quat_to_euler_f32(sim.quaternion());
					let [rr, rp, _] = att_ref.ref_quat(&sim).map_or([0.0; 3], crate::pid_firmware::quat_to_euler_f32);
					w.record((roll - rr) as f64, (pitch - rp) as f64);
				}
			}
			// CTRL-114: the tilt-only error on exactly err's steps (same reference). Measurement only.
			if let Some(f) = track_fail.as_deref_mut()
			{
				f.tilt(att_ref.ref_quat(&sim), sim.quaternion());
			}
			if let Some(a) = axes.as_deref_mut()
			{
				a.record(_t >= tail_start, att_ref.ref_quat(&sim), sim.quaternion());
			}
			// STAGE 1 reward term — lambda_alt == 0 short-circuits to the exact
			// attitude-only expression (compute_reward_stage1 guarantees it).
			// The kernel's reward terms, one by one (episode_acc.rs EpisodeAcc::reward).
			match stage1
			{
				None => acc.reward(err, None, None),
				Some(s1) =>
				{
					let [hx, hy] = sim.horiz_offset();
					acc.reward(err, Some((s1.lambda_alt, s1.target_altitude - sim.altitude_rs())), Some((s1.lambda_pos, hx, hy)));
				}
			}
			// STAGE 1+2 metric: 3D Euclidean position error per step (kernel twin).
			if let Some(s1) = stage1
			{
				let [hx, hy] = sim.horiz_offset();
				let ae = (s1.target_altitude - sim.altitude_rs()) as f64;
				// CTRL-110: the track-fail sample — the SAME d the tracking record / hold trace read.
				if let Some(f) = track_fail.as_deref_mut()
				{
					f.sample([-hx, -hy, s1.target_altitude - sim.altitude_rs()]);
				}
				// CTRL-101: the per-episode tracking record (TRUE position, post-step row).
				if let Some((te, w0, crash_m)) = trk.as_mut()
				{
					let d = [-(hx as f64), -(hy as f64), ae];
					te.sample(_t + 1, d, _t + 1 > *w0, *crash_m);
					if trace_ep
					{
						if let Some(tr) = track_trace.as_deref_mut()
						{
							tr.push(ep, _t + 1, dt, &sim, crate::track_trace::TraceCtrl::of_student(c), s1.target_altitude, d, &pwm, trace_pre, _t + 1 > *w0, te.crashed, err);
						}
					}
				}
				else if trace_ep
				{
					// ABI 81 HOLD: reference = the hold setpoint (origin, target altitude); e = the
					// pos3d operands below; window = the steady / hold window; col 34 is a
					// placeholder here, backfilled with the episode's stable verdict at its end.
					if let Some(tr) = track_trace.as_deref_mut()
					{
						let d = [-(hx as f64), -(hy as f64), ae];
						tr.push(ep, _t + 1, dt, &sim, crate::track_trace::TraceCtrl::of_student(c), s1.target_altitude, d, &pwm, trace_pre, _t >= tail_start, false, err);
					}
				}
				// CTRL-147: the SimpleFlight return's post-step sample (the PPO env's f32 distance).
				if let Some(s) = sf.as_deref_mut()
				{
					let az = s1.target_altitude - sim.altitude_rs();
					let ar = c.action_repeat_n();
					s.episode().post_step(crate::sf_reward::SfSample {
						d: (hx * hx + hy * hy + az * az).sqrt(),
						up_z: crate::sf_reward::up_z(sim.quaternion()),
						yaw_rate: sim.omega_rs()[2],
						heading: 0.0, // the sf_out return is SimpleFlight's: no heading term
						rp_rate: 0.0, // nor the CTRL-185 rate term
						lean: 0.0, // nor the CTRL-227 lean term
						unstable: sim.is_unstable(),
						boundary: ar <= 1 || (_t + 1) % ar == 0 || _t + 1 == steps,
					});
				}
				let pos3d = acc.position(_t, hx, hy, s1.target_altitude - sim.altitude_rs());
				// CTRL-114: pos (succ) reads the SAME per-step value.
				if let Some(f) = track_fail.as_deref_mut()
				{
					f.pos(pos3d);
				}
			}
			if trace.is_some()
			{
				ep_trace.push(err as f64);
			}
			acc.err(_t, err);
		}
		let out = acc.finish(diverged);
		agg.push(&out);
		let mean_err = crate::row_agg::mean_err(&out);
		if let Some(t) = ep_errs.as_deref_mut()
		{
			t.push(mean_err, diverged);
		}
		if let (Some(sink), Some((te, ..))) = (track_sink.as_deref_mut(), trk.as_ref())
		{
			sink.extend_from_slice(&te.flat());
		}
		let ep_stable = crate::row_agg::is_stable(&out);
		// ABI 82: col 36 = this episode's NOT-STABLE verdict on all its rows, on BOTH tasks (a
		// `--track` run's report pool is a tracking call on the zero table); col 34 too on HOLD
		// (ABI 81 — on tracking col 34 is the D7 crash flag).
		if trace_ep
		{
			if let Some(tr) = track_trace.as_deref_mut()
			{
				tr.flag_from(trace_first_row, !ep_stable, trk.is_none());
			}
		}
		if let Some(sink) = trace.as_deref_mut()
		{
			sink.push(std::mem::take(&mut ep_trace));
		}
		if let Some(a) = axes.as_deref_mut()
		{
			a.end_episode(crate::axis_split::HoldPolicy::FallbackWhole);
		}
		if let Some(f) = track_fail.as_deref_mut()
		{
			f.end_episode();
		}
		if let Some(s) = sf.as_deref_mut()
		{
			s.end_episode();
		}
		if let Some(w) = wob.as_deref_mut()
		{
			w.end_episode(diverged, dt_f);
		}
	}

	// Row order = metal_controller.rs (row_agg.rs RowAgg, shared): [reward, err_rad, stable, jerk, mono,
	// steady, rise, settle_abs, settle_rel, itae, iae, ise, effort, pos_err_m, alt_err_m, dx_m, dy_m,
	// hold pos_m, hold dz_m, mid err_rad].
	agg.row()
}

/// PyO3 entry: CPU-score a population (uniform shape) rayon-parallel. Same signature +
/// return contract as score_controllers_metal (per-genome 12-metric rows, input order).
#[pyfunction]
#[pyo3(signature = (
	controllers, q0, omega0, num_episodes, steps,
	dt = 0.001, arm_length = 0.075, k_thrust = 2.4, k_drag = 0.05,
	inertia = [0.0023, 0.0023, 0.0046], gravity = 9.81,
	// AXIS F (19/09/2026): same name, same semantics, same position as
	// score_controllers_metal — the two scorers stay interchangeable.
	motor_lag_s = 0.0,
	target = [0.0, 0.0, 0.0],
	dist_enabled = false,
	dist_tau_bias = [0.0, 0.0, 0.0],
	dist_gust_sigma = 0.0,
	dist_gust_tau_c = 0.1,
	dist_motor_asym = [1.0, 1.0, 1.0, 1.0],
	dist_gyro_sigma = 0.0,
	dist_gyro_bias_walk = 0.0,
	dist_accel_sigma = 0.0,
	dist_seed = 0,
	// W2.4 D5 dropout/freeze + D6 latency + D7 torque-scale jitter —
	// 0-defaults = exactly-off (bit-identical legacy rollout).
	dist_dropout_prob = 0.0,
	dist_dropout_len_steps = 0,
	dist_obs_delay_steps = 0,
	dist_torque_scale_jitter = 0.0,
	// Overactuated Phase 1 — None = legacy quad sim. Same contract as
	// score_controllers_metal: rows [px,py,pz, ax,ay,az, spin, k_thrust,
	// k_drag] (pass the PERTURBED table for tilt/pos error); rotor_asym =
	// per-rotor thrust multipliers (N-rotor D3 twin).
	geometry = None,
	rotor_asym = None,
	// Overactuated Phase 2 — allocator-LQR residual baseline (NOMINAL rows;
	// same contract + params as score_controllers_metal's alloc_* kwargs).
	alloc_rows = None,
	alloc_q_att = 12.0,
	alloc_q_rate = 1.0,
	alloc_r_ctrl = 1.0,
	alloc_tau_max = 0.144,
	alloc_f_hover = None,
	alloc_lambda = 1e-6,
	residual_scale = 1.0,
	residual_clamp = 0.4,
	// CTRL-173 (ABI 115): the E5 quad residual hybrid — score_controllers_metal's kwargs, same names, same
	// defaults, same semantics (residual_baseline.rs): residual_enabled without alloc_rows composes on the
	// single-loop PID (pid_gains) or, when af_pid_attitude_hz > 0, on the firmware cascade.
	residual_enabled = false,
	pid_gains = [1.2, 0.0, 0.30, 0.5, 0.6, 0.0, 0.20, 0.5, 0.5, 0.4],
	af_pid_att = [0.0; 12],
	af_pid_rate = [0.0; 12],
	af_pid_out_limit_n = 0.0,
	af_pid_hover_n = 0.0,
	af_pid_attitude_hz = 0.0,
	af_pid_lpf_hz = 0.0,
	// SCOPE C STAGE 1 (13/08/2026). translation=false ⇒ every existing caller is
	// bit-identical. The per-episode vectors come from
	// training.sample_vertical_ics_flat — the single source of vertical draw
	// order, shared with the GPU scorer.
	translation = false,
	target_altitude = 0.0,
	lambda_alt = 0.0,
	init_z = vec![],
	init_vz = vec![],
	ep_mass = vec![],
	ep_collective_frac = vec![],
	lambda_pos = 0.0,
	init_x = vec![],
	init_y = vec![],
	// ABI 32: real-life plant options + the G5 attitude-error reference (all
	// translation-only; defaults = the ABI ≤ 31 plant and the level reference).
	imu_specific_force = false,
	rotor_drag = 0.0,
	att_err_tilt_ref = false,
	pos_omega = 1.0,
	pos_zeta = 1.0,
	pos_max_tilt_rad = 0.5236,
	// L3 (ABI 51): the altitude integrator that shapes the student's `alt_err`
	// observation (altitude_integrator.rs) — 0 off (bit-identical; the alt_pd_*
	// kwargs are then not read), 1 pi, 2 pole3. Its gains come from the altitude PD
	// the TRAINER's label used: pass the training config's alt_pd_omega / alt_pd_zeta
	// / alt_pd_max_delta and its nominal mass (af_mass) as alt_pd_mass.
	alt_integral = 0,
	alt_pd_omega = 2.0,
	alt_pd_zeta = 1.0,
	alt_pd_max_delta = 0.25,
	alt_pd_mass = 0.0,
	// ABI 56: OPT-IN per-axis split. A Python list ⇒ each controller's rollout also
	// accumulates axis_split::AxisAcc (measurement only — the rows are unchanged, pinned by
	// ctrl56_axis_split_tests) and its 14 AxisSplit::flat values are appended in controller
	// order. None (the default) builds nothing — the shipped call.
	axis_out = None,
	// ABI 59 (CTRL-58): OPT-IN per-episode tail export. True ⇒ each genome's row is followed
	// by [n, e_1 .. e_n] (per-episode mean err, degrees; a diverged episode = tail_diverged_
	// err_deg, the run's --gate-err). False (default) ⇒ rows unchanged.
	episode_errs = false,
	tail_diverged_err_deg = 8.0,
	// CTRL-86 S1/S2 (ABI 65): the plant actuator's spin-down settling time (0 ⇒
	// symmetric) and armed-idle floor (0 ⇒ none). Real-life plant (translation) only.
	motor_lag_down_s = 0.0, pwm_min = 0.0,
	// CTRL-83 (ABI 66), translation-only, all default-inert: model_motor_lag_s = the lag the
	// controller's actuator twin is DESIGNED at (None ⇒ the plant's, D1); payload_step_s /
	// payload_mass_scale = the mid-episode payload step (None ⇒ off, D3); anchor_mass = the
	// mass the collective anchor is computed at (None ⇒ each episode's TRUE mass, D2).
	model_motor_lag_s = None, payload_step_s = None, payload_mass_scale = 1.0, anchor_mass = None,
	// CTRL-87 (ABI 68): the GA SEARCH pool's per-episode plant-lag spread (lo, hi) s — each
	// episode flies T_e drawn from its weather seed (train_lag_range.rs), the twin keeps
	// motor_lag_s. None (default; every TEST / VAL / report call) ⇒ the fixed lag.
	train_motor_lag_range = None,
	// CTRL-89 (ABI 70), translation + weather only, default-inert: inertia_jitter = the
	// per-episode JOINT plant-inertia half-width j (s_e ~ U(1 − j, 1 + j)); control_latency_ms
	// = the per-episode command transport delay range (lo, hi) ms, quantized to dt — both
	// drawn host-side from the episode's weather seed (plant_jitter.rs), identically for the
	// rivals (score_classical_baseline). Every model stays nominal. 0.0 / None ⇒ ABI 68.
	inertia_jitter = 0.0, control_latency_ms = None,
	// CTRL-100 (ABI 75), translation only, default-inert: the POSITION SENSOR every scored
	// controller reads (pos_sensor.rs, layout POS_SENSOR_KW_LEN) — noise / delay / hold /
	// drift / drops on (x, y, z, vx, vy, vz), drawn per episode from disturbance_episode_seed
	// (dist_seed, e), identically for the rivals. None (or all-off) ⇒ the truth, ABI 74.
	pos_sensor = None,
	// CTRL-101 (ABI 78), translation + horizontal only: the REFERENCE the episodes track —
	// (flat f32 table [p, v, a] × rows, lead steps, per_episode, window start w0, crash m)
	// (ref_table.rs; tables from track_reference_table). None ⇒ position hold, ABI 76.
	// track_out (opt-in, needs track): per controller, per episode, the TRACK_SINK-float tracking sink (8 since ABI 94)
	// [Σ‖e‖², Σ‖e_xy‖², Σ‖e_xy‖, max‖e‖, crashed, crash step (−1 none), n_W] appended.
	track = None, track_out = None,
	// CTRL-117 (ABI 85): "led" (default, ABI 84) | "now" — the G5 TRACKING attitude-error reference's
	// feed-forward row a(t + lead) | a(t) (track_att_ref.rs). "now" needs att_err_tilt_ref and track.
	track_att_ref = "led",
	// CTRL-101 (ABI 79), OPT-IN, needs translation: a per-PHYSICAL-step diagnostic trace of the
	// episodes listed in track_trace_eps (1..=32 indices), for EVERY controller in the call —
	// track_trace.rs TRACE_ROW (37 since ABI 82) floats per row, rows appended flat in
	// (controller, episode, step) order; each row carries its controller / episode / step. ABI
	// 81: also on HOLD (track=None) — reference = the hold setpoint, cols 33/34 = steady window /
	// the episode's not-stable verdict (track_trace.rs). ABI 82: col 36 = the not-stable verdict
	// on BOTH tasks. Both None ⇒ nothing built.
	track_trace_out = None, track_trace_eps = None,
	// CTRL-175 (ABI 116): fly ONLY the traced episodes, in parallel, and return no rows: the same trace bytes at a
	// fraction of the cost (a plain traced call flies every episode of the call, one thread per controller).
	track_trace_only = false,
	// CTRL-110 (ABI 84), OPT-IN: a Python list => per controller, [lost, episodes] appended in
	// controller order — lost = sim diverged, or the TRUE 3-D distance from the reference (the
	// track row, or the hold setpoint) non-finite or > fail_m at any step (track_fail.rs; = the D7
	// crash rule). Measurement only. None (default) builds nothing.
	fail_out = None, fail_m = crate::track_fail::TRACK_FAIL_M,
	// CTRL-114 (ABI 84), OPT-IN: a Python list => per controller, LIT_FLOATS values appended in
	// controller order: [n_succ, Σ tilt all (rad), Σ tilt succ (rad), Σ pos succ (m)] — sums of
	// per-episode means; tilt = the roll/pitch-only thrust-axis error on err's steps, succ = the
	// episodes NOT track-failed at fail_m (track_fail.rs). Measurement only.
	lit_out = None,
	// CTRL-147 (ABI 91), OPT-IN: a Python list => per controller, sf_reward::SF_FLOATS values appended in
	// controller order: [Σ episode SimpleFlight return, Σ decisions paid, episodes] — THE RETURN RULE of
	// sf_reward.rs (crash at d > 1 m ends an episode's return). Needs translation + CTBR. Measurement only.
	sf_out = None,
	// CTRL-151 (ABI 98), OPT-IN, HOLD only (track=None): a Python list => per controller, per episode
	// (controller-major, episode order), the 1-10 Hz steady tilt wobble in rad (tilt_wobble.rs; NaN =
	// diverged). Measurement only: the rows are unchanged (ctrl151_wobble_tests). None builds nothing.
	tilt_wobble_out = None,
	// CTRL-172 (ABI 110), translation only: a Python list => nothing is flown; one FlightStackBatch per
	// controller is appended — this call's parsed configuration (plant, episodes, draws, sensors, reference,
	// anchor) for an external simulator to drive (flight_stack_batch.rs). The rows come back empty.
	flight_stack_out = None,
	// CTRL-219 (ordinary_day.rs), translation + weather only: the ordinary day's fields (ordinary_day_fields(), in order). None (default) ⇒ the row bit for bit.
	ordinary_day = None,
	// CTRL-219: tilt_episodes_out: a list => each episode's mean tilt err (degrees, lit_out's own), controllers in order. None (default) builds nothing.
	tilt_episodes_out = None,
))]
#[allow(clippy::too_many_arguments)]
pub fn score_controllers_cpu(
	py: Python<'_>,
	controllers: Vec<PyRef<WnnController>>,
	q0: Vec<f32>,
	omega0: Vec<f32>,
	num_episodes: usize,
	steps: usize,
	dt: f32,
	arm_length: f32,
	k_thrust: f32,
	k_drag: f32,
	inertia: [f32; 3],
	gravity: f32,
	motor_lag_s: f32,
	target: [f32; 3],
	dist_enabled: bool,
	dist_tau_bias: [f32; 3],
	dist_gust_sigma: f32,
	dist_gust_tau_c: f32,
	dist_motor_asym: [f32; 4],
	dist_gyro_sigma: f32,
	dist_gyro_bias_walk: f32,
	dist_accel_sigma: f32,
	dist_seed: u64,
	dist_dropout_prob: f32,
	dist_dropout_len_steps: u32,
	dist_obs_delay_steps: u32,
	dist_torque_scale_jitter: f32,
	geometry: Option<Vec<[f32; 9]>>,
	rotor_asym: Option<Vec<f32>>,
	alloc_rows: Option<Vec<[f32; 9]>>,
	alloc_q_att: f64,
	alloc_q_rate: f64,
	alloc_r_ctrl: f64,
	alloc_tau_max: f64,
	alloc_f_hover: Option<f64>,
	alloc_lambda: f32,
	residual_scale: f32,
	residual_clamp: f32,
	residual_enabled: bool,
	pid_gains: [f32; 10],
	af_pid_att: [f64; 12],
	af_pid_rate: [f64; 12],
	af_pid_out_limit_n: f64,
	af_pid_hover_n: f64,
	af_pid_attitude_hz: f64,
	af_pid_lpf_hz: f64,
	translation: bool,
	target_altitude: f32,
	lambda_alt: f32,
	init_z: Vec<f32>,
	init_vz: Vec<f32>,
	ep_mass: Vec<f32>,
	ep_collective_frac: Vec<f32>,
	lambda_pos: f32,
	init_x: Vec<f32>,
	init_y: Vec<f32>,
	imu_specific_force: bool,
	rotor_drag: f32,
	att_err_tilt_ref: bool,
	pos_omega: f32,
	pos_zeta: f32,
	pos_max_tilt_rad: f32,
	alt_integral: u8,
	alt_pd_omega: f64,
	alt_pd_zeta: f64,
	alt_pd_max_delta: f64,
	alt_pd_mass: f64,
	axis_out: Option<&Bound<'_, pyo3::types::PyList>>,
	episode_errs: bool,
	tail_diverged_err_deg: f64,
	motor_lag_down_s: f32,
	pwm_min: f32,
	model_motor_lag_s: Option<f32>,
	payload_step_s: Option<f32>,
	payload_mass_scale: f32,
	anchor_mass: Option<f32>,
	train_motor_lag_range: Option<(f32, f32)>,
	inertia_jitter: f32,
	control_latency_ms: Option<(f32, f32)>,
	pos_sensor: Option<Vec<f32>>,
	track: crate::stage1::TrackKwarg,
	track_out: Option<&Bound<'_, pyo3::types::PyList>>,
	track_att_ref: &str,
	track_trace_out: Option<&Bound<'_, pyo3::types::PyList>>,
	track_trace_eps: Option<Vec<usize>>,
	track_trace_only: bool,
	fail_out: Option<&Bound<'_, pyo3::types::PyList>>,
	fail_m: f64,
	lit_out: Option<&Bound<'_, pyo3::types::PyList>>,
	sf_out: Option<&Bound<'_, pyo3::types::PyList>>,
	tilt_wobble_out: Option<&Bound<'_, pyo3::types::PyList>>,
	flight_stack_out: Option<&Bound<'_, pyo3::types::PyList>>,
	ordinary_day: Option<Vec<f32>>,
	tilt_episodes_out: Option<&Bound<'_, pyo3::types::PyList>>,
) -> PyResult<Vec<Vec<f64>>>
{
	if controllers.is_empty()
	{
		return Ok(vec![]);
	}
	let verr = pyo3::exceptions::PyValueError::new_err;
	if episode_errs && !(tail_diverged_err_deg.is_finite() && tail_diverged_err_deg > 0.0)
	{
		return Err(verr(format!("score_controllers_cpu: tail_diverged_err_deg must be finite and > 0 (got {tail_diverged_err_deg})")));
	}
	let track_att = crate::stage1::parse_track_att_ref(track_att_ref, "score_controllers_cpu").map_err(verr)?;
	let (plant, att_ref) = crate::stage1::stage1_extras(
		imu_specific_force,
		rotor_drag,
		att_err_tilt_ref,
		gravity,
		pos_omega,
		pos_zeta,
		pos_max_tilt_rad,
		track_att,
	)
	.map_err(verr)?;
	let plant = plant.with_actuator(motor_lag_s, motor_lag_down_s, pwm_min).map_err(verr)?;
	plant.require_translation(translation, "score_controllers_cpu").map_err(verr)?;
	let stress_kw = crate::stress_opts::StressKwargs { model_motor_lag_s, payload_step_s, payload_mass_scale };
	let stress = crate::stress_opts::StressOpts::from_kwargs(stress_kw, plant.actuator(motor_lag_s), dt, steps).map_err(verr)?;
	stress.require_translation(translation, "score_controllers_cpu").map_err(verr)?;
	crate::stage1::require_anchor_translation(anchor_mass, translation, "score_controllers_cpu").map_err(verr)?;
	let ep_motor_lag = crate::train_lag_range::scorer_episode_lags(
		train_motor_lag_range,
		plant.actuator(motor_lag_s),
		translation,
		dist_enabled,
		dist_seed,
		num_episodes,
		"score_controllers_cpu",
	)
	.map_err(verr)?;
	let mut ep_plant = crate::plant_jitter::scorer_episode_plant(
		inertia_jitter,
		control_latency_ms,
		dt,
		translation,
		dist_enabled,
		dist_seed,
		num_episodes,
		"score_controllers_cpu",
	)
	.map_err(verr)?;
	ep_plant.days = crate::ordinary_day::scorer_days(ordinary_day.as_deref(), dt, k_thrust, translation, dist_enabled, dist_seed, num_episodes, "score_controllers_cpu").map_err(verr)?;
	if !ep_plant.days.is_empty() && (geometry.is_some() || flight_stack_out.is_some())
	{
		return Err(verr("score_controllers_cpu: ordinary_day flies this simulator's quad (no N-rotor geometry, no external simulator)".to_string()));
	}
	if att_ref.is_tilt() && !translation
	{
		return Err(verr("score_controllers_cpu: att_err_tilt_ref needs translation=True".to_string()));
	}
	let pos_sensor = crate::pos_sensor::scorer_spec(pos_sensor.as_deref(), dt, translation, dist_enabled, "score_controllers_cpu").map_err(verr)?;
	// L3: the student's altitude integrator (OFF at mode 0, nothing else read).
	if alt_integral != 0 && !translation
	{
		return Err(verr("score_controllers_cpu: alt_integral needs translation=True".to_string()));
	}
	let alt_int = crate::altitude_integrator::AltitudeIntegrator::from_plant(
		alt_integral,
		alt_pd_mass,
		gravity as f64,
		k_thrust as f64,
		alt_pd_omega,
		alt_pd_zeta,
		alt_pd_max_delta,
		dt,
	)
	.map_err(verr)?;
	// STAGE 1: build + validate ONCE, before the rayon fan-out, so the workers
	// can index the per-episode vectors unconditionally (the geometry idiom).
	let stage1_cfg = if translation
	{
		let mut cfg = crate::stage1::Stage1Cfg {
			target_altitude,
			lambda_alt,
			init_z,
			init_vz,
			mass: ep_mass,
			collective_frac: ep_collective_frac,
			lambda_pos,
			init_x,
			init_y,
			plant,
			att_ref,
			alt_int,
			stress,
			ep_motor_lag,
			ep_plant,
			pos_sensor,
			track: crate::stage1::scorer_track(&track, num_episodes, steps, "score_controllers_cpu").map_err(verr)?,
		};
		cfg
			.validate(num_episodes)
			.map_err(pyo3::exceptions::PyValueError::new_err)?;
		if let Some(m) = anchor_mass
		{
			cfg.anchor_at_mass(m).map_err(verr)?;
		}
		Some(cfg)
	}
	else
	{
		None
	};
	let (num_motors, levels, ..) = controllers[0].gpu_dims();
	// Validate the geometry ONCE before the rayon fan-out (mirrors the Metal
	// scorer's guards) so rollout_one can unwrap unconditionally.
	if let Some(rows) = &geometry
	{
		if rows.is_empty() || rows.len() != num_motors
		{
			return Err(pyo3::exceptions::PyValueError::new_err(format!(
				"geometry has {} rotors but controllers emit num_motors={} PWMs — they must match.",
				rows.len(),
				num_motors
			)));
		}
		if let Some(a) = &rotor_asym
		{
			if a.len() != rows.len()
			{
				return Err(pyo3::exceptions::PyValueError::new_err(format!(
					"rotor_asym len {} != num_rotors {}",
					a.len(),
					rows.len()
				)));
			}
		}
	}
	else if rotor_asym.is_some()
	{
		return Err(pyo3::exceptions::PyValueError::new_err(
			"rotor_asym requires geometry (the quad path models motor asymmetry \
			 via dist_motor_asym instead)"
				.to_string(),
		));
	}
	let alloc = match &alloc_rows
	{
		Some(rows) =>
		{
			let ab = crate::optimal::AllocBaseline::build(
				rows,
				inertia,
				alloc_q_att,
				alloc_q_rate,
				alloc_r_ctrl,
				alloc_tau_max,
				alloc_f_hover,
				alloc_lambda,
			)
			.map_err(pyo3::exceptions::PyValueError::new_err)?;
			if ab.num_rotors() != num_motors
			{
				return Err(pyo3::exceptions::PyValueError::new_err(format!(
					"alloc baseline has {} rotors but controllers emit num_motors={} PWMs",
					ab.num_rotors(),
					num_motors
				)));
			}
			// CTRL-173 (ABI 115): action_repeat > 1 is the kernel's compose-then-hold, twinned in the rollout
			// (a hold re-emits the last composed command), so it is no longer refused.
			Some(crate::residual_baseline::ResidualBaseline::Alloc(ab))
		}
		None if residual_enabled =>
		{
			if num_motors != 4 || geometry.is_some()
			{
				return Err(pyo3::exceptions::PyValueError::new_err("score_controllers_cpu: the E5 PID residual is quad-only (num_motors 4, no geometry)".to_string()));
			}
			Some(crate::residual_baseline::ResidualBaseline::e5(pid_gains, dt, k_thrust, af_pid_att, af_pid_rate, af_pid_out_limit_n, af_pid_hover_n, af_pid_attitude_hz, af_pid_lpf_hz))
		}
		None => None,
	};
	if let Some(list) = flight_stack_out
	{
		// CTRL-172: hand the parsed configuration to the flight stack, one per controller.
		if geometry.is_some() || alloc.is_some()
		{
			return Err(verr("score_controllers_cpu: flight_stack_out flies the quad without an allocator baseline (no geometry / alloc_rows)".to_string()));
		}
		for (i, c) in controllers.iter().enumerate()
		{
			let parts = wnn_stack_parts(
				(**c).clone(),
				i,
				&q0,
				&omega0,
				num_episodes,
				steps,
				dt,
				[arm_length, k_thrust, k_drag],
				inertia,
				gravity,
				motor_lag_s,
				target,
				dist_enabled.then_some(crate::episode_arm::DistSpec {
					tau_bias: dist_tau_bias,
					gust_sigma: dist_gust_sigma,
					gust_tau_c: dist_gust_tau_c,
					motor_asym: dist_motor_asym,
					gyro_sigma: dist_gyro_sigma,
					gyro_bias_walk: dist_gyro_bias_walk,
					accel_sigma: dist_accel_sigma,
					dropout_prob: dist_dropout_prob,
					dropout_len_steps: dist_dropout_len_steps,
					obs_delay_steps: dist_obs_delay_steps,
					torque_scale_jitter: dist_torque_scale_jitter,
				}),
				dist_seed,
				stage1_cfg.clone(),
			);
			let shared = crate::flight_stack_shared::StackShared::from_wnn(parts).map_err(verr)?;
			list.append(Py::new(py, crate::flight_stack_batch::FlightStackBatch::from_shared(shared))?)?;
		}
		return Ok(vec![]);
	}
	// Clone out of the (non-Send) PyRefs into owned WnnControllers so rayon can roll
	// them out across threads. WnnController::Clone DEEP-copies cells — and a heavy mode
	// (TERNARY accumulates ~30× QUAD's cells: 17.5M vs 0.5M) cloned across the WHOLE
	// population at once was the 15/07 40GB OOM. But rollout_one is READ-ONLY on cells,
	// so we clone+score in CHUNKS sized to a memory budget: the light modes still take
	// the whole population in one chunk (full parallelism), heavy modes only a few
	// genomes at a time. Bit-identical scores — only the clone lifetime changes.
	let max_cells = controllers
		.iter()
		.map(|c| c.total_cells())
		.max()
		.unwrap_or(0);
	const CLONE_BUDGET_BYTES: usize = 6 * 1024 * 1024 * 1024; // ≤6GB of live clones
																													 // CLONE-ONLY bytes per cell: what one read-only rollout copy of the cells costs
																													 // (DashMap(FxHasher) entry + load-factor overhead). Deliberately NOT the same
																													 // quantity as evaluator.py's bytes_per_cell (1300), which is the train+score
																													 // PEAK per cell and therefore also carries the training working set. Keep the
																													 // distinction explicit — the two were silently 4x apart before it was labelled.
	const BYTES_PER_CELL: usize = 160;
	let per_genome = max_cells.saturating_mul(BYTES_PER_CELL).max(1);
	let n_ctrl = controllers.len();
	let chunk = (CLONE_BUDGET_BYTES / per_genome).clamp(1, n_ctrl.max(1));
	let mut rows: Vec<Vec<f64>> = Vec::with_capacity(n_ctrl);
	let want_axes = axis_out.is_some();
	let mut splits: Vec<[f64; 14]> = Vec::new();
	crate::stage1::require_track_for_out(track.is_some() && translation, track_out.is_some(), "score_controllers_cpu").map_err(verr)?;
	let want_track = track_out.is_some();
	let mut track_rows: Vec<f64> = Vec::new();
	crate::track_fail::TrackFailAcc::check_m(fail_m, "score_controllers_cpu").map_err(verr)?;
	let want_fail = fail_out.is_some();
	let want_lit = lit_out.is_some();
	let want_tilts = tilt_episodes_out.is_some();
	let mut tilt_rows: Vec<f64> = Vec::new();
	let mut fail_rows: Vec<f64> = Vec::new();
	let mut lit_rows: Vec<f64> = Vec::new();
	// CTRL-173 (ABI 115): the residual baseline's refusals, score_controllers_metal's own — the two scorers refuse
	// the same combinations, so neither flies a call the other cannot (a CTBR controller's inner stage is the
	// quad firmware rate loop; the residual baselines fly the origin target, not a tracking reference; the
	// SimpleFlight return rides the plain quad pipeline).
	if alloc.is_some() && controllers.iter().any(|c| c.ctbr_ref().is_some())
	{
		return Err(verr("score_controllers_cpu: a CTBR (cascade) controller cannot be composed with the residual baseline or the allocator".to_string()));
	}
	if alloc.is_some() && stage1_cfg.as_ref().is_some_and(|s| s.track.is_some())
	{
		return Err(verr("score_controllers_cpu: track refuses the residual baselines (they fly the origin target; CTRL-101 §4)".to_string()));
	}
	if alloc.is_some() && sf_out.is_some()
	{
		return Err(verr("score_controllers_cpu: sf_out refuses the residual / allocator pipelines".to_string()));
	}
	let want_sf = sf_out.is_some();
	if want_sf
	{
		crate::sf_reward::require_sf(translation, controllers.iter().all(|c| c.ctbr_ref().is_some()), "score_controllers_cpu").map_err(verr)?;
	}
	let mut sf_rows: Vec<f64> = Vec::new();
	let want_wob = tilt_wobble_out.is_some();
	let mut wob_rows: Vec<f64> = Vec::new();
	crate::track_trace::TrackTrace::require_pair(translation, track_trace_out.is_some(), track_trace_eps.is_some(), "score_controllers_cpu").map_err(verr)?;
	if let Some(eps) = track_trace_eps.as_deref()
	{
		crate::track_trace::TrackTrace::validate_eps(eps, num_episodes, "score_controllers_cpu").map_err(verr)?;
	}
	if track_trace_only
	{
		let (Some(list), Some(eps)) = (track_trace_out, track_trace_eps.as_deref())
		else
		{
			return Err(verr("score_controllers_cpu: track_trace_only needs track_trace_out and track_trace_eps".to_string()));
		};
		let owned: Vec<WnnController> = controllers.iter().map(|c| (**c).clone()).collect();
		let rows = py
			.allow_threads(|| {
				let one = |(i, c): (usize, &WnnController)| {
					crate::track_trace::TrackTrace::fly_only(i, eps, |tr| {
						rollout_one_sf(
							&mut c.clone(), &q0, &omega0, num_episodes, steps, dt, arm_length, k_thrust, k_drag, inertia, gravity, motor_lag_s, target,
							dist_enabled, dist_tau_bias, dist_gust_sigma, dist_gust_tau_c, dist_motor_asym, dist_gyro_sigma, dist_gyro_bias_walk, dist_accel_sigma, dist_seed,
							dist_dropout_prob, dist_dropout_len_steps, dist_obs_delay_steps, dist_torque_scale_jitter, levels, num_motors, geometry.as_deref(), rotor_asym.as_deref(),
							alloc.as_ref(), residual_scale, residual_clamp, None, stage1_cfg.as_ref(), None, None, None, Some(tr), None, None, None, None,
						);
						Ok(())
					})
				};
				owned.iter().enumerate().map(one).collect::<Result<Vec<_>, String>>()
			})
			.map_err(verr)?;
		list.call_method1("extend", (numpy::PyArray1::from_vec(py, rows.concat()).call_method0("tolist")?,))?;
		return Ok(vec![]);
	}
	let mut trace_rows: Vec<f64> = Vec::new();
	if want_wob
	{
		// CTRL-151: the HOLD wobble — no reference or the zero (hold) table, never a figure.
		crate::tilt_wobble::require_hold(stage1_cfg.as_ref().and_then(|s| s.track.as_ref()), "score_controllers_cpu").map_err(verr)?;
	}
	for (chunk_idx, chunk_ctrls) in controllers.chunks(chunk).enumerate()
	{
		// Clone THIS chunk under the GIL, roll it out GIL-free, drop the clones before
		// the next chunk → peak clone memory = chunk × per-genome, not N × per-genome.
		let mut owned: Vec<WnnController> = chunk_ctrls.iter().map(|c| (**c).clone()).collect();
		type ChunkRow = (Vec<f64>, [f64; 14], Vec<f64>, Vec<f64>, [f64; 2], [f64; crate::track_fail::LIT_FLOATS], [f64; crate::sf_reward::SF_FLOATS], Vec<f64>, Vec<f64>);
		let chunk_rows: Vec<ChunkRow> = py.allow_threads(|| {
			owned
				.par_iter_mut()
				.enumerate()
				.map(|(i, c)| {
					// Cooperative cancel: a genome rayon starts AFTER a SIGTERM skips its
					// whole rollout (13-wide zero row, discarded on the unwinding resume).
					if ram_core::cancel::check_cancel()
					{
						return (vec![0.0f64; 14], [f64::NAN; 14], Vec::new(), Vec::new(), [f64::NAN; 2], [f64::NAN; crate::track_fail::LIT_FLOATS], [f64::NAN; crate::sf_reward::SF_FLOATS], Vec::new(), Vec::new());
					}

					let mut acc = want_axes.then(crate::axis_split::AxisAcc::default);
					let mut tail = episode_errs.then(|| crate::episode_tail::EpisodeErrSink::new(tail_diverged_err_deg));
					let mut tsink = want_track.then(Vec::new);
					let mut ttrace = track_trace_eps.as_deref().map(|eps| crate::track_trace::TrackTrace::new(chunk_idx * chunk + i, eps));
					let mut tfail = (want_fail || want_lit || want_tilts).then(|| crate::track_fail::TrackFailAcc::new(fail_m));
					let mut sfs = want_sf.then(|| crate::sf_reward::SfSum::new(crate::sf_reward::SF_RESET_THRES_M));
					let mut wobs = want_wob.then(crate::tilt_wobble::WobbleSink::default);
					let row = rollout_one_sf(
						c,
						&q0,
						&omega0,
						num_episodes,
						steps,
						dt,
						arm_length,
						k_thrust,
						k_drag,
						inertia,
						gravity,
						motor_lag_s,
						target,
						dist_enabled,
						dist_tau_bias,
						dist_gust_sigma,
						dist_gust_tau_c,
						dist_motor_asym,
						dist_gyro_sigma,
						dist_gyro_bias_walk,
						dist_accel_sigma,
						dist_seed,
						dist_dropout_prob,
						dist_dropout_len_steps,
						dist_obs_delay_steps,
						dist_torque_scale_jitter,
						levels,
						num_motors,
						geometry.as_deref(),
						rotor_asym.as_deref(),
						alloc.as_ref(),
						residual_scale,
						residual_clamp,
						None,
						stage1_cfg.as_ref(),
						acc.as_mut(),
						tail.as_mut(),
						tsink.as_mut(),
						ttrace.as_mut(),
						tfail.as_mut(),
						sfs.as_mut(),
						wobs.as_mut(),
						None,
					)
					.to_vec();
					let row = match tail
					{
						Some(t) => row.into_iter().chain(t.row_tail()).collect(),
						None => row,
					};
					let flat = acc.map_or([f64::NAN; 14], |a| a.split(crate::axis_split::HoldPolicy::FallbackWhole).flat());
					let tilts = tfail.as_ref().map(|f| f.tilts_deg().to_vec()).unwrap_or_default();
					let fl = tfail.as_ref().map_or([f64::NAN; 2], |f| f.flat());
					let lit = tfail.map_or([f64::NAN; crate::track_fail::LIT_FLOATS], |f| f.lit_flat());
					let sfl = sfs.map_or([f64::NAN; crate::sf_reward::SF_FLOATS], |s| s.flat());
					let wv = wobs.map(|w| w.into_values()).unwrap_or_default();
					(row, flat, tsink.unwrap_or_default(), ttrace.map(|t| t.into_rows()).unwrap_or_default(), fl, lit, sfl, wv, tilts)
				})
				.collect()
		});
		for (row, flat, trk, trc, fl, lit, sfl, wv, tilts) in chunk_rows
		{
			if want_tilts
			{
				tilt_rows.extend(tilts);
			}
			wob_rows.extend(wv);
			if want_sf
			{
				sf_rows.extend(sfl);
			}
			trace_rows.extend(trc);
			if want_fail
			{
				fail_rows.extend(fl);
			}
			if want_lit
			{
				lit_rows.extend(lit);
			}
			rows.push(row);
			if want_axes
			{
				splits.push(flat);
			}
			track_rows.extend(trk);
		}
	}
	if let Some(list) = track_out
	{
		for v in &track_rows
		{
			list.append(*v)?;
		}
	}
	if let Some(list) = track_trace_out
	{
		for v in &trace_rows
		{
			list.append(*v)?;
		}
	}
	if let Some(list) = fail_out
	{
		for v in &fail_rows
		{
			list.append(*v)?;
		}
	}
	if let Some(list) = tilt_episodes_out
	{
		list.call_method1("extend", (tilt_rows,))?;
	}
	if let Some(list) = lit_out
	{
		for v in &lit_rows
		{
			list.append(*v)?;
		}
	}
	if let Some(list) = sf_out
	{
		for v in &sf_rows
		{
			list.append(*v)?;
		}
	}
	if let Some(list) = tilt_wobble_out
	{
		for v in &wob_rows
		{
			list.append(*v)?;
		}
	}
	drop(controllers); // release the Python borrows
	if let Some(list) = axis_out
	{
		for v in splits.iter().flatten()
		{
			list.append(*v)?;
		}
	}
	Ok(rows)
}

/// D1 diagnostic (06/08/2026): per-step attitude-error trace for ONE controller over
/// the SAME pooled episodes the held-out scorer uses (identical q0/omega0 contract,
/// identical per-episode disturbance seeding via disturbance_episode_seed). Returns
/// one Vec<f64> of radians per episode, one entry per executed step — diverged
/// episodes come back shorter. Quad path only (no geometry/alloc): the L4 screen and
/// levels-ablation winners this diagnoses are all quad runs. Additive-only export —
/// no scoring path is touched, so no ABI bump.
#[pyfunction]
#[pyo3(signature = (
	controller, q0, omega0, num_episodes, steps,
	dt = 0.001, arm_length = 0.075, k_thrust = 2.4, k_drag = 0.05,
	inertia = [0.0023, 0.0023, 0.0046], gravity = 9.81,
	target = [0.0, 0.0, 0.0],
	dist_enabled = false,
	dist_tau_bias = [0.0, 0.0, 0.0],
	dist_gust_sigma = 0.0,
	dist_gust_tau_c = 0.1,
	dist_motor_asym = [1.0, 1.0, 1.0, 1.0],
	dist_gyro_sigma = 0.0,
	dist_gyro_bias_walk = 0.0,
	dist_accel_sigma = 0.0,
	dist_seed = 0,
	dist_dropout_prob = 0.0,
	dist_dropout_len_steps = 0,
	dist_obs_delay_steps = 0,
	dist_torque_scale_jitter = 0.0,
	motor_lag_s = 0.0,
))]
#[allow(clippy::too_many_arguments)]
pub fn trace_controller_cpu(
	py: Python<'_>,
	controller: PyRef<WnnController>,
	q0: Vec<f32>,
	omega0: Vec<f32>,
	num_episodes: usize,
	steps: usize,
	dt: f32,
	arm_length: f32,
	k_thrust: f32,
	k_drag: f32,
	inertia: [f32; 3],
	gravity: f32,
	target: [f32; 3],
	dist_enabled: bool,
	dist_tau_bias: [f32; 3],
	dist_gust_sigma: f32,
	dist_gust_tau_c: f32,
	dist_motor_asym: [f32; 4],
	dist_gyro_sigma: f32,
	dist_gyro_bias_walk: f32,
	dist_accel_sigma: f32,
	dist_seed: u64,
	dist_dropout_prob: f32,
	dist_dropout_len_steps: u32,
	dist_obs_delay_steps: u32,
	dist_torque_scale_jitter: f32,
	motor_lag_s: f32,
) -> PyResult<Vec<Vec<f64>>>
{
	if q0.len() != num_episodes * 4 || omega0.len() != num_episodes * 3
	{
		return Err(pyo3::exceptions::PyValueError::new_err(
			"trace_controller_cpu: q0 must be 4/ep and omega0 3/ep",
		));
	}
	let (num_motors, levels, ..) = controller.gpu_dims();
	let mut c = (*controller).clone();
	drop(controller);
	let mut buf: Vec<Vec<f64>> = Vec::with_capacity(num_episodes);
	py.allow_threads(|| {
		rollout_one(
			&mut c,
			&q0,
			&omega0,
			num_episodes,
			steps,
			dt,
			arm_length,
			k_thrust,
			k_drag,
			inertia,
			gravity,
			motor_lag_s,
			target,
			dist_enabled,
			dist_tau_bias,
			dist_gust_sigma,
			dist_gust_tau_c,
			dist_motor_asym,
			dist_gyro_sigma,
			dist_gyro_bias_walk,
			dist_accel_sigma,
			dist_seed,
			dist_dropout_prob,
			dist_dropout_len_steps,
			dist_obs_delay_steps,
			dist_torque_scale_jitter,
			levels,
			num_motors,
			None,
			None,
			None,
			1.0,
			0.4,
			Some(&mut buf),
			None, // tracing stays attitude-only (diagnostic path)
			None, // ABI 56 axis split: off
			None, // ABI 59 episode tail: off
		);
	});
	Ok(buf)
}
