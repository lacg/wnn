//! Per-axis split of a scorer's attitude error (ABI 53 rival scorer; ABI 56 WNN scorer).
//!
//! v = Log(q_ref⁻¹ ⊗ q_true): the rotation vector of the true attitude relative to the
//! scorer's own reference (G5 tilt reference, yaw 0; identity under LEVEL), components in
//! the BODY frame (x roll, y pitch, z yaw). |v| is the scorer's geodesic angle
//! (`angle_rel`) up to f32-vs-f64 rounding, so the per-axis means DECOMPOSE the printed
//! err / steady — they are not a different metric.
//!
//! MEASUREMENT ONLY: reads the sim after it stepped; never feeds back. The two scorers
//! account the hold window differently and `HoldPolicy` mirrors each exactly:
//!   * ReachedOnly (score_classical_baseline): steady averages the episodes that reached
//!     t >= 0.8·steps;
//!   * FallbackWhole (score_controllers_cpu / rollout_one): an episode that never reached
//!     the window contributes its whole-episode mean (the kernel's else-branch), averaged
//!     over every episode.
//! err is the whole-episode mean averaged over every episode (a 0-step episode adds 0) in
//! both. `fed_yaw` is the heading drift of whatever the controller steers on: the rival's
//! fed quaternion (0 oracle-fed) or the student's anchored heading (NaN when it has none).

/// The split, radians (flat order = `AxisSplit::flat`, Python classical_baseline.AXIS_FIELDS).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct AxisSplit
{
	/// Whole-episode mean |v_x|, |v_y|, |v_z| (roll, pitch, yaw) — the decomposition of err.
	pub(crate) err_abs: [f64; 3],
	/// Whole-episode mean |v| (≈ the scorer's err).
	pub(crate) err_norm: f64,
	/// Hold-window mean |v_x|, |v_y|, |v_z| — the decomposition of steady.
	pub(crate) hold_abs: [f64; 3],
	/// Hold-window mean |v| (≈ the scorer's steady).
	pub(crate) hold_norm: f64,
	/// Hold-window mean SIGNED v_x, v_y, v_z (a constant offset survives; noise cancels).
	pub(crate) hold_signed: [f64; 3],
	/// Hold-window mean |yaw(steered-on) − yaw(true)| (see the module doc).
	pub(crate) hold_fed_yaw_abs: f64,
	/// Episodes in the whole-episode mean / episodes that reached the hold window.
	pub(crate) episodes_all: usize,
	pub(crate) episodes_hold: usize,
}

impl AxisSplit
{
	/// The 14 values `axis_out=` appends, in AXIS_FIELDS order (keep the two in step).
	pub(crate) fn flat(&self) -> [f64; 14]
	{
		[
			self.err_abs[0], self.err_abs[1], self.err_abs[2], self.err_norm,
			self.hold_abs[0], self.hold_abs[1], self.hold_abs[2], self.hold_norm,
			self.hold_signed[0], self.hold_signed[1], self.hold_signed[2],
			self.hold_fed_yaw_abs, self.episodes_all as f64, self.episodes_hold as f64,
		]
	}
}

/// Which hold-window accounting the owning scorer uses (module doc).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum HoldPolicy
{
	ReachedOnly,
	FallbackWhole,
}

/// q_ref⁻¹ ⊗ q as (w, x, y, z), the shortest rotation (w ≥ 0). Twin: the kernel's `ain_rel_quat`.
fn rel_quat(q_ref: [f32; 4], q: [f32; 4]) -> [f32; 4]
{
	let (w1, x1, y1, z1) = (q_ref[0], -q_ref[1], -q_ref[2], -q_ref[3]);
	let (w2, x2, y2, z2) = (q[0], q[1], q[2], q[3]);
	let d = [
		w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
		w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
		w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
		w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
	];
	if d[0] < 0.0 { d.map(|v| -v) } else { d }
}

/// Length of a relative quaternion's vector part = sin(angle / 2).
fn vec_len(d: [f32; 4]) -> f32
{
	(d[1] * d[1] + d[2] * d[2] + d[3] * d[3]).sqrt()
}

/// Geodesic angle (rad, 0..=π) of q relative to q_ref: 2·atan2(|vec|, w).
///
/// CTRL-176 (ABI 117): 2·acos(dot) read low near zero. cos is flat there, so the f32 dot could not
/// express an angle below 0.0396° and rounded small ones down; sin(angle / 2) keeps its precision.
/// A non-finite attitude (the step that ends a diverged episode) reads 0, as it did under acos(min(dot, 1)): one NaN
/// step would void the episode's mean. Twin: the kernel's `ain_angle`.
pub(crate) fn angle_rel(q_ref: [f32; 4], q: [f32; 4]) -> f32
{
	let d = rel_quat(q_ref, q);
	let n = vec_len(d);
	if !(n + d[0]).is_finite()
	{
		return 0.0;
	}
	2.0 * ram_core::det_math::atan2_det(n, d[0])
}

/// Rotation vector (rad, body frame) of q relative to q_ref: Log(q_ref⁻¹ ⊗ q), shortest
/// rotation (w ≥ 0). Measurement only.
///
/// CTRL-173 (ABI 114): STRICT f32 through atan2_det — the kernel's `ain_rotvec` twin, op for op
/// (it was f64 + libm atan2 on the CPU only, so the Metal scorer could not produce axis_out).
pub(crate) fn rotvec_rel(q_ref: [f32; 4], q: [f32; 4]) -> [f32; 3]
{
	let d = rel_quat(q_ref, q);
	let n = vec_len(d);
	if n < 1e-12
	{
		return [0.0; 3];
	}
	let a = 2.0 * ram_core::det_math::atan2_det(n, d[0]) / n;
	[a * d[1], a * d[2], a * d[3]]
}

const ID: [f32; 4] = [1.0, 0.0, 0.0, 0.0];

/// Floats per (genome, episode) of the kernel's axis record (`AxisEp::from_kernel`).
pub(crate) const AXIS_EP_FLOATS: usize = 18;

/// ONE episode's axis sums, f32 in the kernel's order: [|v| x3, |v|, signed x3, |fed yaw|] over the
/// whole episode (0..8) and the hold window (8..16), and the two step counts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct AxisEp
{
	pub(crate) sums: [f32; 16],
	pub(crate) cnt: [u32; 2],
}

impl AxisEp
{
	/// One step's sample (the kernel's per-step block).
	pub(crate) fn record(&mut self, in_hold: bool, q_ref: Option<[f32; 4]>, q: [f32; 4], fed_yaw: f32)
	{
		let v = rotvec_rel(q_ref.unwrap_or(ID), q);
		let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
		let vals = [v[0].abs(), v[1].abs(), v[2].abs(), norm, v[0], v[1], v[2], fed_yaw.abs()];
		for (i, x) in vals.iter().enumerate()
		{
			self.sums[i] += x;
		}
		self.cnt[0] += 1;
		if in_hold
		{
			for (i, x) in vals.iter().enumerate()
			{
				self.sums[8 + i] += x;
			}
			self.cnt[1] += 1;
		}
	}

	/// The kernel's per-episode record: the 16 sums then the 2 counts (exact in f32: steps < 2^24).
	pub(crate) fn from_kernel(v: &[f32]) -> Self
	{
		let mut sums = [0.0f32; 16];
		sums.copy_from_slice(&v[..16]);
		AxisEp { sums, cnt: [v[16] as u32, v[17] as u32] }
	}
}

/// The run accumulator: the episodes' AxisEp folded in f64 (the ONE host aggregation both scorers use).
#[derive(Clone, Debug, Default)]
pub(crate) struct AxisAcc
{
	fed_yaw: f32,
	ep: AxisEp,
	sum_all: [f64; 4],
	sum_hold: [f64; 8],
	eps_hold: usize,
	begun: usize,
}

impl AxisAcc
{
	pub(crate) fn begin_episode(&mut self)
	{
		self.fed_yaw = 0.0;
		self.ep = AxisEp::default();
	}

	/// The student's anchored heading drift this step (NaN without an anchored yaw input).
	pub(crate) fn set_fed_yaw(&mut self, drift: f32)
	{
		self.fed_yaw = drift;
	}

	pub(crate) fn record(&mut self, in_hold: bool, q_ref: Option<[f32; 4]>, q: [f32; 4])
	{
		let fy = self.fed_yaw;
		self.ep.record(in_hold, q_ref, q, fy);
	}

	pub(crate) fn end_episode(&mut self, policy: HoldPolicy)
	{
		let ep = self.ep;
		self.push_episode(&ep, policy);
	}

	/// Fold one episode (CPU: its own AxisEp; Metal: the kernel's record).
	pub(crate) fn push_episode(&mut self, ep: &AxisEp, policy: HoldPolicy)
	{
		self.begun += 1;
		let c0 = ep.cnt[0].max(1) as f64;
		for i in 0..4
		{
			self.sum_all[i] += ep.sums[i] as f64 / c0;
		}
		if ep.cnt[1] > 0
		{
			let c1 = ep.cnt[1] as f64;
			for i in 0..8
			{
				self.sum_hold[i] += ep.sums[8 + i] as f64 / c1;
			}
			self.eps_hold += 1;
		}
		else if policy == HoldPolicy::FallbackWhole && ep.cnt[0] > 0
		{
			for i in 0..8
			{
				self.sum_hold[i] += ep.sums[i] as f64 / c0;
			}
		}
	}

	pub(crate) fn split(&self, policy: HoldPolicy) -> AxisSplit
	{
		let na = self.begun.max(1) as f64;
		let nh = match policy
		{
			HoldPolicy::ReachedOnly => self.eps_hold.max(1) as f64,
			HoldPolicy::FallbackWhole => self.begun.max(1) as f64,
		};
		let a = self.sum_all.map(|v| v / na);
		let h = self.sum_hold.map(|v| v / nh);
		AxisSplit {
			err_abs: [a[0], a[1], a[2]],
			err_norm: a[3],
			hold_abs: [h[0], h[1], h[2]],
			hold_norm: h[3],
			hold_signed: [h[4], h[5], h[6]],
			hold_fed_yaw_abs: h[7],
			episodes_all: self.begun,
			episodes_hold: self.eps_hold,
		}
	}
}

