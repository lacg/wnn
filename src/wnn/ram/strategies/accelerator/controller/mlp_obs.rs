//! CTRL-110 (ABI 84): WHAT the MLP head reads — an ordered list of observation blocks.
//!
//! Until ABI 83 the head read exactly the WNN's pre-thermometer feature vector
//! (`compute_features`). The SimpleFlight rival (Chen et al. 2025, §IV-B) reads a different
//! observation: the reference preview, the linear velocity and the rotation matrix. This spec
//! names the blocks and their order; the controller assembles the head input from them at every
//! physical step (WnnController::mlp_obs_extras_into) and the DAgger recorder stores exactly
//! that vector, so train and deploy read the same numbers.
//!
//! Blocks (spelling in the spec string, comma-separated, in head-input order):
//!   feat                    the WNN feature vector (num_features floats) — the ABI-83 head
//!   preview[:N:STRIDE:FRAME] Δp_j = p_ref(t + j·STRIDE) − p_meas, j = 1..N (ref_preview.rs; 3N)
//!   vel                     the MEASURED world velocity [vx, vy, vz] the student reads (3)
//!   rot                     R (row-major, body→world) of the student's SENSED attitude, its
//!                           Mahony estimate (9) — SimpleFlight Factor 1 (R, not q)
//!   uprev                   the previous decision's per-bank setpoint deviation, pwm − anchor
//!                           (num_motors) — the delta law's hidden state
//!   anchor                  the episode's commanded collective (1) — the CTBR collective
//!                           bank's operating point
//! Aliases: `sf` = preview,vel,rot,uprev,anchor (SimpleFlight + what OUR CTBR interface needs,
//! see below); `sfpure` = preview,vel,rot (the paper's actor input verbatim); `sf28` =
//! feat,preview (our features + the same preview: the R1-sf28 arm of the CTRL-108 plan §3.2).
//!
//! WHY `uprev` AND `anchor` IN `sf` (our interface, not the paper's). SimpleFlight's action is an
//! ABSOLUTE CTBR command, and its ablation found u_{t−1} "a slight performance drop" (§V-B.1).
//! Our paired output is the TR spec's CTBR DELTA law: the setpoint is leak·sp_{t−1} + δ_t, so the
//! label the head must emit (the δ) is a function of sp_{t−1}; without it the regression target
//! is aliased. The collective bank is a DEVIATION around the episode's commanded collective, so
//! the absolute thrust also needs the anchor. Both are interface state, not task information;
//! `sfpure` drops them for the ablation.

use crate::ref_preview::RefPreview;

/// One block of the head input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ObsBlock
{
	Feat,
	Preview(RefPreview),
	Vel,
	Rot,
	UPrev,
	Anchor,
}

impl ObsBlock
{
	fn spelling(&self) -> String
	{
		match self
		{
			Self::Feat => "feat".into(),
			Self::Preview(p) => p.spelling(),
			Self::Vel => "vel".into(),
			Self::Rot => "rot".into(),
			Self::UPrev => "uprev".into(),
			Self::Anchor => "anchor".into(),
		}
	}

	/// Floats this block contributes.
	fn dim(&self, num_features: usize, num_motors: usize) -> usize
	{
		match self
		{
			Self::Feat => num_features,
			Self::Preview(p) => p.dim(),
			Self::Vel => 3,
			Self::Rot => 9,
			Self::UPrev => num_motors,
			Self::Anchor => 1,
		}
	}
}

/// The per-step values the non-feature blocks are cut from (filled by the controller).
pub(crate) struct ObsCtx<'a>
{
	pub(crate) preview: &'a [f32],
	pub(crate) vel: [f32; 3],
	pub(crate) rot: Option<[f32; 9]>,
	pub(crate) uprev: &'a [f32],
	pub(crate) anchor: f32,
}

/// The head's observation: blocks in input order.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MlpObsSpec
{
	blocks: Vec<ObsBlock>,
}

impl Default for MlpObsSpec
{
	/// The ABI-83 head: the feature vector only.
	fn default() -> Self
	{
		Self { blocks: vec![ObsBlock::Feat] }
	}
}

impl MlpObsSpec
{
	/// Parse a spec string (see the module doc). Refuses an empty spec, an unknown block and
	/// a repeated block (a repeated block is always a typo: it adds no information).
	pub(crate) fn parse(s: &str) -> Result<Self, String>
	{
		let expanded = match s.trim()
		{
			"sf" => "preview,vel,rot,uprev,anchor",
			"sfpure" => "preview,vel,rot",
			"sf28" => "feat,preview",
			other => other,
		};
		let mut blocks = Vec::new();
		for tok in expanded.split(',').map(str::trim)
		{
			let mut parts = tok.split(':');
			let head = parts.next().unwrap_or("");
			let b = match head
			{
				"feat" => ObsBlock::Feat,
				"preview" => ObsBlock::Preview(RefPreview::parse_args(&parts.by_ref().collect::<Vec<_>>())?),
				"vel" => ObsBlock::Vel,
				"rot" => ObsBlock::Rot,
				"uprev" => ObsBlock::UPrev,
				"anchor" => ObsBlock::Anchor,
				_ => return Err(format!("mlp obs block {tok:?}: need feat | preview[:N:STRIDE_S:FRAME] | vel | rot | uprev | anchor (or sf | sfpure | sf28)")),
			};
			if parts.next().is_some()
			{
				return Err(format!("mlp obs block {tok:?}: only preview takes arguments"));
			}
			if blocks.iter().any(|x: &ObsBlock| std::mem::discriminant(x) == std::mem::discriminant(&b))
			{
				return Err(format!("mlp obs spec {s:?}: block {head:?} repeated"));
			}
			blocks.push(b);
		}
		if blocks.is_empty()
		{
			return Err("mlp obs spec: empty".into());
		}
		Ok(Self { blocks })
	}

	/// The blocks in head-input order (the kernel's description, mlp_gpu_spec.rs).
	pub(crate) fn blocks(&self) -> &[ObsBlock]
	{
		&self.blocks
	}

	/// Canonical spelling (round-trips through `parse`).
	pub(crate) fn spelling(&self) -> String
	{
		self.blocks.iter().map(ObsBlock::spelling).collect::<Vec<_>>().join(",")
	}

	/// The ABI-83 head (features only)?
	pub(crate) fn is_features_only(&self) -> bool
	{
		self.blocks == [ObsBlock::Feat]
	}

	/// The preview block, if any.
	pub(crate) fn preview(&self) -> Option<RefPreview>
	{
		self.blocks.iter().find_map(|b| if let ObsBlock::Preview(p) = b { Some(*p) } else { None })
	}

	pub(crate) fn needs_rot(&self) -> bool
	{
		self.blocks.contains(&ObsBlock::Rot)
			|| self.preview().is_some_and(|p| p.frame() == crate::ref_preview::PreviewFrame::Body)
	}

	/// Head input width.
	pub(crate) fn dim(&self, num_features: usize, num_motors: usize) -> usize
	{
		self.blocks.iter().map(|b| b.dim(num_features, num_motors)).sum()
	}

	/// Width of the EXTRAS (every block but `feat`) — what a rollout records per step.
	pub(crate) fn extra_dim(&self, num_motors: usize) -> usize
	{
		self.blocks.iter().filter(|b| **b != ObsBlock::Feat).map(|b| b.dim(0, num_motors)).sum()
	}

	/// The extras of one step, in block order (`out` cleared). Rot without an estimate is an
	/// error: the controller refuses such a spec at install time, so this only fires on a step
	/// whose estimator has not produced a quaternion yet (never in a rollout: the estimator is
	/// stepped by compute_features before the extras are cut).
	pub(crate) fn extras_into(&self, ctx: &ObsCtx<'_>, out: &mut Vec<f32>) -> Result<(), String>
	{
		out.clear();
		for b in &self.blocks
		{
			match b
			{
				ObsBlock::Feat => {}
				ObsBlock::Preview(p) =>
				{
					if ctx.preview.len() != p.dim()
					{
						return Err(format!("mlp obs: preview block has {} floats, the spec needs {}", ctx.preview.len(), p.dim()));
					}
					out.extend_from_slice(ctx.preview);
				}
				ObsBlock::Vel => out.extend_from_slice(&ctx.vel),
				ObsBlock::Rot => out.extend_from_slice(&ctx.rot.ok_or("mlp obs: rot needs the student's attitude estimate this step")?),
				ObsBlock::UPrev => out.extend_from_slice(ctx.uprev),
				ObsBlock::Anchor => out.push(ctx.anchor),
			}
		}
		Ok(())
	}

	/// The head input from this step's feature vector and extras (`out` cleared). `extras` is
	/// what `extras_into` produced for the same `num_motors`.
	pub(crate) fn assemble_into(&self, feats: &[f32], extras: &[f32], num_motors: usize, out: &mut Vec<f32>)
	{
		out.clear();
		let mut e = 0usize;
		for b in &self.blocks
		{
			if *b == ObsBlock::Feat
			{
				out.extend_from_slice(feats);
			}
			else
			{
				let n = b.dim(0, num_motors);
				out.extend_from_slice(&extras[e..e + n]);
				e += n;
			}
		}
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	#[test]
	fn aliases_dims_and_round_trip()
	{
		let sf = MlpObsSpec::parse("sf").unwrap();
		assert_eq!(sf.spelling(), "preview:10:0.05:world,vel,rot,uprev,anchor");
		assert_eq!(MlpObsSpec::parse(&sf.spelling()).unwrap(), sf);
		assert_eq!((sf.dim(28, 4), sf.extra_dim(4)), (30 + 3 + 9 + 4 + 1, 47));
		let pure = MlpObsSpec::parse("sfpure").unwrap();
		assert_eq!(pure.dim(28, 4), 42, "the paper's actor input: 30 + 3 + 9");
		let s28 = MlpObsSpec::parse("sf28").unwrap();
		assert_eq!((s28.dim(28, 4), s28.extra_dim(4)), (58, 30));
		assert!(MlpObsSpec::default().is_features_only() && !sf.is_features_only());
		assert_eq!(MlpObsSpec::parse("feat").unwrap(), MlpObsSpec::default());
		assert!(sf.needs_rot() && !s28.needs_rot());
		assert!(MlpObsSpec::parse("preview:3:0.1:body").unwrap().needs_rot());
	}

	#[test]
	fn refusals()
	{
		for bad in ["", "feat,feat", "preview,preview:3", "vel:2", "wind", "preview:0", "sf,vel"]
		{
			assert!(MlpObsSpec::parse(bad).is_err(), "{bad:?} must be refused");
		}
	}

	/// Extras follow block order; assemble splices the features at the `feat` position.
	#[test]
	fn extras_and_assembly_follow_block_order()
	{
		let s = MlpObsSpec::parse("vel,feat,preview:2:0.05:world,uprev,anchor,rot").unwrap();
		let prev = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
		let rot = [10.0f32, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0];
		let ctx = ObsCtx { preview: &prev, vel: [-1.0, -2.0, -3.0], rot: Some(rot), uprev: &[0.1, 0.2, 0.3, 0.4], anchor: 0.55 };
		let mut ex = Vec::new();
		s.extras_into(&ctx, &mut ex).unwrap();
		assert_eq!(ex.len(), s.extra_dim(4));
		let mut x = Vec::new();
		s.assemble_into(&[7.0, 8.0], &ex, 4, &mut x);
		let want: Vec<f32> = [-1.0, -2.0, -3.0, 7.0, 8.0].iter().chain(&prev).chain(&[0.1, 0.2, 0.3, 0.4, 0.55]).chain(&rot).copied().collect();
		assert_eq!(x, want);
		assert_eq!(x.len(), s.dim(2, 4));
		let no_rot = ObsCtx { rot: None, ..ctx };
		assert!(s.extras_into(&no_rot, &mut ex).is_err());
		let bad_prev = ObsCtx { preview: &prev[..3], ..no_rot };
		assert!(s.extras_into(&bad_prev, &mut ex).is_err());
	}
}
