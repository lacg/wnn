//! CTRL-131 / CTRL-132 (ABI 86): the student's EXTRA tail rows, appended after the tracking
//! rows (the layout's VERY tail), so every pre-existing layout is byte-identical when off.
//!
//!   `--obs-pos-err-xy-i LEAK` (CTRL-131) e_x_i, e_y_i: a LEAKY, NORMALISED integral of the
//!       student's own horizontal position error, one tick per physical step:
//!           I ← leak·I + (1 − leak)·e          (an exponential moving average of e, in metres)
//!       It is the model-free input a PI law reads (the student's own measured error, filtered):
//!       no plant model, no observer, no MPCOF part. Bounded by max|e|, so no wind-up.
//!       WHY (CTRL-127 diagnosis, 06/12/2026): at T = 3.5 s the surviving episodes' y offset
//!       GROWS lap over lap (0.18 → 0.35 m, TRPL2H5O s1) — a persistent error the proportional
//!       e_y row alone cannot accumulate.
//!   `--obs-outer-twins SPEC` (CTRL-132) <row>_o: a TWIN of an existing attitude-loop row (the
//!       same raw value) whose own ladder covers only the row's OUTER range. The source row keeps
//!       every one of its cuts (hover resolution unchanged); the twin adds the cuts past them.
//!       WHY: at T = 3.5 s gyro_x / roll_err / roll_i / acc_xy sit past their outer cut on
//!       50–73 % of steps (satobs TRPL2H5O s1–s3), so their thermometer reads sign + big.
//!
//!   `--obs-thrust-err` (CTRL-144 arm B, ABI 88) fz_err: the measured BODY-z specific force minus
//!       the specific thrust the tracking law commands,
//!           fz_err = acc_z − √(a_cmd,x² + a_cmd,y² + g²),   a_cmd = (ar + ωn²·e) + 2ζωn·ev
//!       (m/s², a frame-invariant scalar). a_cmd is EXACTLY the command the student's tilt law
//!       maps (TiltRefErr::tilt_ref_track, the same ωn / ζ / g): no mass, no thrust coefficient,
//!       no estimator state, no MPCOF part — every operand is a row the student already reads.
//!       WHY (docs/ctrl144_tbank_ranges_spec.md §1c): on the figure-8 lobe the right thrust is
//!       f_ref/m, up to 11.7 m/s² at T = 3.5 s; the lobe sinks are deficits against f_ref that
//!       acc_z − g cannot show.
//!
//! Order within the block: [e_x_i, e_y_i] (when on), then the twins in the given order, then
//! fz_err (when on). The Metal twin is `xt_apply` in controller_rollout.metal (FC_XTAIL(13)): same
//! expressions, same order, strict FP. The tail counts into the kernels' `trk_n` (the rows after the bias block),
//! so the block REQUIRES the tracking rows (FC_TRACK) — see `WnnController::enable_tail_extra`.

use crate::tilt_ref_err::TiltRefErr;

/// The most twins one controller may carry (the Metal parameter array's length).
pub(crate) const MAX_TWINS: usize = 16; // ABI 101 (CTRL-157): 12 -> 16, the Metal xt_src[16] arrays move in lockstep

/// The base-block slot of acc_z (the IMU's BODY-z specific force): [gyro ×3, accel ×3, target ×3].
pub(crate) const ACC_Z: usize = 5;

/// Which extra rows a controller reads, plus the pos-integral's per-episode state.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct TailExtra
{
	/// (leak, gain = 1 − leak) of the position-error integral; None ⇒ off.
	posi: Option<(f32, f32)>,
	/// Source feature index of every twin, in emit order.
	twins: Vec<u32>,
	/// CTRL-144 B: the tracking law fz_err is measured against (the student's own tilt law); None ⇒ off.
	fz: Option<TiltRefErr>,
	/// [I_x, I_y], reset per episode.
	state: [f32; 2],
}

impl TailExtra
{
	/// Validated block. `core` = the feature count BEFORE the block (every twin source is < core).
	pub(crate) fn new(posi_leak: Option<f32>, twins: Vec<u32>, core: usize) -> Result<TailExtra, String>
	{
		let posi = match posi_leak
		{
			Some(l) if l.is_finite() && l > 0.0 && l < 1.0 => Some((l, 1.0f32 - l)),
			Some(l) => return Err(format!("obs_pos_err_xy_i: the leak must be in (0, 1) (got {l})")),
			None => None,
		};
		Self::check_twins(&twins, core)?;
		Ok(TailExtra { posi, twins, fz: None, state: [0.0; 2] })
	}

	/// CTRL-144 B: add the fz_err row, measured against `law` (the student's tilt law).
	pub(crate) fn with_thrust_err(self, law: TiltRefErr) -> TailExtra
	{
		TailExtra { fz: Some(law), ..self }
	}

	fn check_twins(twins: &[u32], core: usize) -> Result<(), String>
	{
		if twins.len() > MAX_TWINS
		{
			return Err(format!("obs_outer_twins: at most {MAX_TWINS} twins (got {})", twins.len()));
		}
		match twins.iter().find(|&&s| s as usize >= core)
		{
			Some(s) => Err(format!("obs_outer_twins: source row {s} is not a row of the {core}-feature layout")),
			None => Ok(()),
		}
	}

	pub(crate) fn any(&self) -> bool
	{
		self.posi.is_some() || !self.twins.is_empty() || self.fz.is_some()
	}

	/// Rows appended (2 per pos-integral pair + 1 per twin + 1 for fz_err).
	pub(crate) fn count(&self) -> usize
	{
		2 * self.posi.is_some() as usize + self.twins.len() + self.fz.is_some() as usize
	}

	/// CTRL-144 B: the fz_err row is on.
	pub(crate) fn thrust_err(&self) -> bool
	{
		self.fz.is_some()
	}

	pub(crate) fn posi(&self) -> Option<(f32, f32)>
	{
		self.posi
	}

	pub(crate) fn twins(&self) -> &[u32]
	{
		&self.twins
	}

	pub(crate) fn reset(&mut self)
	{
		self.state = [0.0; 2];
	}

	/// One physical step: advance the integral on this step's error e = [e_x, e_y], then push
	/// the block. `feats` already holds every row before the block (the twins' sources, acc_z).
	/// `horiz` = [e_x, e_y, v_x, v_y] and `law_ref` = the tracking rows the tilt law reads
	/// (TrackObs::law_ref) feed fz_err; the enable refuses fz_err without the ev row.
	#[inline]
	pub(crate) fn append(&mut self, feats: &mut Vec<f32>, horiz: [f32; 4], law_ref: Option<([f32; 2], Option<[f32; 2]>)>)
	{
		let e = [horiz[0], horiz[1]];
		if let Some((leak, gain)) = self.posi
		{
			for a in 0..2
			{
				self.state[a] = leak_step(leak, gain, self.state[a], e[a]);
			}
			feats.extend_from_slice(&self.state);
		}
		for &s in &self.twins
		{
			let v = feats[s as usize];
			feats.push(v);
		}
		if let (Some(law), Some((ev, ar))) = (self.fz, law_ref)
		{
			let v = feats[ACC_Z] - law.thrust_ref_track(horiz, ev, ar);
			feats.push(v);
		}
	}
}

/// The block as the Metal kernels read it (RolloutParams / TrainParams `xt_*`, FC_XTAIL(13)).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct XtGpu
{
	pub(crate) n: u32,
	pub(crate) posi: u32,
	pub(crate) leak: f32,
	pub(crate) gain: f32,
	pub(crate) twin_n: u32,
	pub(crate) src: [u32; MAX_TWINS],
	/// CTRL-144 B: 1 ⇒ the fz_err row (the kernels read the law's shape from tre_*).
	pub(crate) fz: u32,
}

impl TailExtra
{
	/// The kernels' parameters (all zero when off).
	pub(crate) fn gpu(&self) -> XtGpu
	{
		let mut src = [0u32; MAX_TWINS];
		src[..self.twins.len()].copy_from_slice(&self.twins);
		let (leak, gain) = self.posi.unwrap_or((0.0, 0.0));
		XtGpu {
			n: self.count() as u32,
			posi: self.posi.is_some() as u32,
			leak,
			gain,
			twin_n: self.twins.len() as u32,
			src,
			fz: self.fz.is_some() as u32,
		}
	}

	/// Same rows (a population dispatch must be uniform; the state is per-episode, not config).
	pub(crate) fn same_rows(&self, o: &TailExtra) -> bool
	{
		self.posi == o.posi && self.twins == o.twins && self.fz == o.fz
	}
}

/// leak·I + gain·e, two products then one sum (no fused multiply-add: the Metal twin is
/// compiled under `fp contract(off)`).
#[inline]
fn leak_step(leak: f32, gain: f32, i: f32, e: f32) -> f32
{
	let a = leak * i;
	let b = gain * e;
	a + b
}

#[cfg(test)]
mod tests
{
	use super::*;

	const HORIZ: [f32; 4] = [2.0, 2.0, 0.0, 0.0];

	#[test]
	fn off_appends_nothing()
	{
		let mut t = TailExtra::new(None, vec![], 10).unwrap();
		let mut f = vec![1.0, 2.0];
		t.append(&mut f, [3.0, 4.0, 0.0, 0.0], None);
		assert_eq!(f, [1.0, 2.0]);
		assert!(!t.any());
		assert_eq!(t.count(), 0);
	}

	#[test]
	fn integral_is_a_leaky_average_and_resets()
	{
		let mut t = TailExtra::new(Some(0.75), vec![], 3).unwrap();
		let mut f = vec![0.0];
		t.append(&mut f, [4.0, -8.0, 0.0, 0.0], None);
		assert_eq!(f, [0.0, 1.0, -2.0]);
		let mut g = vec![0.0];
		t.append(&mut g, [4.0, -8.0, 0.0, 0.0], None);
		assert_eq!(g, [0.0, 1.75, -3.5]);
		t.reset();
		let mut h = vec![0.0];
		t.append(&mut h, [4.0, 0.0, 0.0, 0.0], None);
		assert_eq!(h, [0.0, 1.0, 0.0]);
	}

	#[test]
	fn twins_copy_their_sources_after_the_integral()
	{
		let mut t = TailExtra::new(Some(0.5), vec![2, 0], 3).unwrap();
		let mut f = vec![7.0, 8.0, 9.0];
		t.append(&mut f, HORIZ, None);
		assert_eq!(f, [7.0, 8.0, 9.0, 1.0, 1.0, 9.0, 7.0]);
		assert_eq!(t.count(), 4);
	}

	/// fz_err is the LAST row: acc_z (slot 5) minus the law's thrust reference on this step's rows.
	#[test]
	fn thrust_err_follows_the_twins()
	{
		let law = TiltRefErr::new(9.81, 1.0, 1.0, 0.5236).unwrap();
		let mut t = TailExtra::new(None, vec![0], 6).unwrap().with_thrust_err(law);
		assert_eq!((t.count(), t.gpu().fz, t.gpu().n), (2, 1, 2));
		let horiz = [0.3f32, -0.2, 0.1, 0.4];
		let lr = Some(([0.2f32, -0.1], Some([1.5f32, -0.5])));
		let mut f = vec![1.0, 2.0, 3.0, 4.0, 5.0, 11.5];
		t.append(&mut f, horiz, lr);
		let want = 11.5f32 - law.thrust_ref_track(horiz, [0.2, -0.1], Some([1.5, -0.5]));
		assert_eq!(&f[6..], &[1.0, want]);
		assert!(want > 0.0 && want < 11.5 - 9.81, "the lobe demand exceeds g: {want}");
		assert!(!t.same_rows(&TailExtra::new(None, vec![0], 6).unwrap()), "fz_err is part of the rows");
	}

	#[test]
	fn refusals()
	{
		assert!(TailExtra::new(Some(1.0), vec![], 3).is_err());
		assert!(TailExtra::new(Some(0.0), vec![], 3).is_err());
		assert!(TailExtra::new(Some(f32::NAN), vec![], 3).is_err());
		assert!(TailExtra::new(None, vec![3], 3).is_err());
		assert!(TailExtra::new(None, vec![0; MAX_TWINS + 1], 3).is_err());
	}
}
