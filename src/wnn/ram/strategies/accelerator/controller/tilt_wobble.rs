//! CTRL-151 (ABI 98): the HOLD 1-10 Hz steady TILT WOBBLE of one episode — the stage-select hold
//! term (docs/ctrl151_hold_select_prereg.md). Measurement only: nothing is fed back to the rollout.
//!
//! DEFINITION (the "mid" term of docs/ctrl_hold_attitude_gap_twtm.md §1, /tmp/ctrl_gap_hold/decomp.py
//! `dtilt_mid_win`, re-implemented here once so both scorers share it):
//!   * window   = the scorer's steady / hold window, steps t >= tail_start = ceil(0.8·steps) (the rows
//!                behind `steady`);
//!   * d(t)     = (roll, pitch)_TRUE − (roll, pitch)_REF at the post-step state: TRUE = the xyz
//!                Tait-Bryan angles of the TRUE quaternion (controller::quat_to_euler_f64), REF = the
//!                G5 hold reference on the TRUE position and velocity, by the exact map since CTRL-176
//!                (track_g5.rs hold_g5_quat; att_err_ref.rs; level (0, 0) when the run scores against LEVEL);
//!   * band     = MA_n01(d) − MA_n1(d), MA_n = the CENTRED boxcar of n samples with edge padding
//!                (numpy: convolve(pad(x, (n//2, n−1−n//2), 'edge'), ones(n)/n, 'valid')),
//!                n1 = round(1.0 s / dt), n01 = round(0.1 s / dt) (dt = the PHYSICAL step);
//!   * wobble   = sqrt(mean over window steps of |band|²) (rad; both axes summed under the root).
//! decomp.py subtracts the window mean before filtering; an edge-padded boxcar maps a constant to
//! itself, so the difference of two of them cancels it exactly and it is not subtracted here.
//!
//! HOLD only: no reference, or the ZERO reference table a tracking-trained run's hold read flies
//! (require_hold) — the hold law above is then exactly the reference the episode holds to.
//!
//! A DIVERGED episode has no wobble (NaN): it is a failure the stable rate already counts, and the
//! stage-select hold term ranks the crash count before the wobble (wnn/control/hold_select.py).
//!
//! The CPU scorer records d in f64 (WobbleSink); the Metal kernel writes d in f32 into its
//! per-episode region (FC_TILT_WOBBLE) and the host replays it through `band_rms` — ONE
//! implementation of the band on both scorers.

use pyo3::prelude::*;

/// Floats per window step in the kernel's trace: [roll − roll_ref, pitch − pitch_ref].
pub(crate) const WOB_FLOATS: usize = 2;

/// The kernel's tail_start (controller_rollout.metal: ceil((float)steps · 0.80f)), so the host sizes
/// the region the kernel writes; the CPU scorer uses its own f64 tail_start (equal on every step count
/// flown: 5000, 2000, 600).
pub(crate) fn kernel_window_len(steps: usize) -> usize
{
	let start = ((steps as f32) * 0.80f32).ceil() as usize;
	steps.saturating_sub(start)
}

/// Boxcar width in samples for a window of `secs` at step `dt` (≥ 1).
fn width(secs: f64, dt: f64) -> usize
{
	((secs / dt).round() as usize).max(1)
}

/// The centred, edge-padded moving average of `x` over `n` samples (numpy convolve 'valid' on the
/// 'edge'-padded signal; length = x.len()). Prefix sums; the pad contributes copies of x[0] / x[L−1].
fn moving_avg_edge(x: &[f64], n: usize) -> Vec<f64>
{
	let l = x.len();
	let mut pre = vec![0.0f64; l + 1];
	for (i, v) in x.iter().enumerate()
	{
		pre[i + 1] = pre[i] + v;
	}
	let h = (n / 2) as isize;
	let last = l as isize - 1;
	(0..l as isize)
		.map(|i| {
			let lo = i - h;
			let hi = i + n as isize - 1 - h;
			let left = (-lo).max(0).min(n as isize) as f64;
			let right = (hi - last).max(0).min(n as isize) as f64;
			let (a, b) = (lo.max(0), hi.min(last));
			let inner = if a <= b { pre[b as usize + 1] - pre[a as usize] } else { 0.0 };
			(inner + left * x[0] + right * x[l - 1]) / n as f64
		})
		.collect()
}

/// The wobble (rad) of one episode's window deviations; NaN on an empty window.
pub(crate) fn band_rms(dr: &[f64], dp: &[f64], dt: f64) -> f64
{
	assert_eq!(dr.len(), dp.len(), "tilt wobble: roll / pitch windows differ in length");
	if dr.is_empty()
	{
		return f64::NAN;
	}
	let (n1, n01) = (width(1.0, dt), width(0.1, dt));
	let band = |x: &[f64]| -> Vec<f64> {
		let (a, b) = (moving_avg_edge(x, n01), moving_avg_edge(x, n1));
		a.iter().zip(&b).map(|(u, v)| u - v).collect()
	};
	let (br, bp) = (band(dr), band(dp));
	let ss: f64 = br.iter().zip(&bp).map(|(r, p)| r * r + p * p).sum();
	(ss / dr.len() as f64).sqrt()
}

/// The kernel region of one episode ([d_roll, d_pitch] × window steps, f32) → its wobble (rad).
pub(crate) fn replay(trace: &[f32], diverged: bool, dt: f64) -> f64
{
	if diverged
	{
		return f64::NAN;
	}
	let dr: Vec<f64> = trace.iter().step_by(WOB_FLOATS).map(|v| *v as f64).collect();
	let dp: Vec<f64> = trace.iter().skip(1).step_by(WOB_FLOATS).map(|v| *v as f64).collect();
	band_rms(&dr, &dp, dt)
}

/// The CPU scorer's per-controller sink: the current episode's window deviations, then one wobble
/// per episode (rad; NaN = diverged), in episode order.
#[derive(Default)]
pub(crate) struct WobbleSink
{
	dr: Vec<f64>,
	dp: Vec<f64>,
	per_episode: Vec<f64>,
}

impl WobbleSink
{
	/// One window step: the TRUE minus the reference (roll, pitch), rad.
	#[inline]
	pub(crate) fn record(&mut self, d_roll: f64, d_pitch: f64)
	{
		self.dr.push(d_roll);
		self.dp.push(d_pitch);
	}

	/// Close the episode (clears the window for the next one).
	pub(crate) fn end_episode(&mut self, diverged: bool, dt: f64)
	{
		let w = if diverged { f64::NAN } else { band_rms(&self.dr, &self.dp, dt) };
		self.per_episode.push(w);
		self.dr.clear();
		self.dp.clear();
	}

	pub(crate) fn into_values(self) -> Vec<f64>
	{
		self.per_episode
	}
}

/// The wobble is the HOLD metric: refuse a dispatch flying a real reference (figure, shape, mission).
/// A ZERO reference table is the hold read of a tracking-trained run (TrackConfig.report with no eval
/// figure: e = −p, ev = −v, ar = 0) and is accepted — its reference is the hold law on the TRUE state,
/// which is what both scorers record. A tracking variant would need its own definition (raised in the
/// prereg, not needed by CTRL-151).
pub(crate) fn require_hold(track: Option<&crate::ref_table::ScorerRef>, site: &str) -> Result<(), String>
{
	let hold = track.is_none_or(|t| !t.has_mission() && t.flat().iter().all(|v| *v == 0.0));
	if !hold
	{
		return Err(format!(
			"{site}: tilt_wobble_out is the HOLD wobble (CTRL-151) — it needs track=None or the zero (hold) \
			 reference table, not a figure / shape / mission"
		));
	}
	Ok(())
}

/// Validation export: the wobble (rad) of one window of deviations — lets the Python side check the
/// Rust band against the diagnosis' numpy decomposition on a recorded trace (tests/ctrl151).
#[pyfunction]
pub fn tilt_wobble_band_rms(d_roll: Vec<f64>, d_pitch: Vec<f64>, dt: f64) -> PyResult<f64>
{
	if d_roll.len() != d_pitch.len()
	{
		return Err(pyo3::exceptions::PyValueError::new_err("tilt_wobble_band_rms: roll / pitch lengths differ"));
	}
	if !(dt.is_finite() && dt > 0.0)
	{
		return Err(pyo3::exceptions::PyValueError::new_err("tilt_wobble_band_rms: dt must be finite and > 0"));
	}
	Ok(band_rms(&d_roll, &d_pitch, dt))
}

#[cfg(test)]
mod tests
{
	use super::*;

	/// Direct (non-prefix) evaluation of the numpy recipe, for the moving average itself.
	fn numpy_ma(x: &[f64], n: usize) -> Vec<f64>
	{
		let (l, h) = (x.len() as isize, (n / 2) as isize);
		(0..l)
			.map(|i| (0..n as isize).map(|j| x[(i - h + j).clamp(0, l - 1) as usize]).sum::<f64>() / n as f64)
			.collect()
	}

	#[test]
	fn moving_average_matches_the_numpy_recipe()
	{
		let x: Vec<f64> = (0..257).map(|i| ((i * 37 % 101) as f64 - 50.0) * 0.01 + (i as f64 * 0.07).sin()).collect();
		for n in [1usize, 2, 5, 50, 256, 257, 400]
		{
			let (a, b) = (moving_avg_edge(&x, n), numpy_ma(&x, n));
			for (u, v) in a.iter().zip(&b)
			{
				assert!((u - v).abs() <= 1e-12, "n={n}: {u} vs {v}");
			}
		}
	}

	/// A constant (the standing offset) has no wobble; a 2 Hz sine is attenuated by the 0.1 s boxcar
	/// (sinc(0.2π) = 0.9355) and removed by the 1 s one (its period divides 1 s): rms ≈ 0.9355·A/√2.
	#[test]
	fn band_rejects_bias_and_passes_2hz()
	{
		let dt = 0.002;
		let n = 1000usize;
		let bias = vec![0.01f64; n];
		assert!(band_rms(&bias, &bias, dt).abs() < 1e-15);
		let a = 0.02;
		let s: Vec<f64> = (0..n).map(|i| a * (2.0 * std::f64::consts::PI * 2.0 * i as f64 * dt).sin() + 0.005).collect();
		let zero = vec![0.0f64; n];
		let got = band_rms(&s, &zero, dt);
		let want = a * (0.2 * std::f64::consts::PI).sin() / (0.2 * std::f64::consts::PI) / 2f64.sqrt();
		// Edge padding distorts the first / last 0.5 s of a 2 s window: a few % here.
		assert!((got - want).abs() < 0.06 * want, "{got} vs {want}");
		// A 0.2 Hz drift is (mostly) below the band; a 40 Hz jitter is above it.
		let slow: Vec<f64> = (0..n).map(|i| a * (2.0 * std::f64::consts::PI * 0.2 * i as f64 * dt).sin()).collect();
		let fast: Vec<f64> = (0..n).map(|i| a * (2.0 * std::f64::consts::PI * 40.0 * i as f64 * dt).sin()).collect();
		assert!(band_rms(&slow, &zero, dt) < 0.25 * got && band_rms(&fast, &zero, dt) < 0.1 * got);
	}

	#[test]
	fn replay_and_sink_agree_and_divergence_is_nan()
	{
		let dt = 0.002;
		let mut sink = WobbleSink::default();
		let mut tr = Vec::new();
		for i in 0..600
		{
			let (r, p) = ((i as f64 * 0.03).sin() * 0.01, (i as f64 * 0.011).cos() * 0.004);
			sink.record(r, p);
			tr.push(r as f32);
			tr.push(p as f32);
		}
		sink.end_episode(false, dt);
		sink.record(1.0, 1.0);
		sink.end_episode(true, dt);
		let v = sink.into_values();
		assert!((v[0] - replay(&tr, false, dt)).abs() < 1e-7 * v[0].max(1e-9));
		assert!(v[1].is_nan() && replay(&tr, true, dt).is_nan());
		assert!(band_rms(&[], &[], dt).is_nan());
	}

	#[test]
	fn kernel_window_is_the_last_fifth()
	{
		assert_eq!(kernel_window_len(5000), 1000);
		assert_eq!(kernel_window_len(600), 120);
		assert_eq!(kernel_window_len(2000), 400);
	}
}
