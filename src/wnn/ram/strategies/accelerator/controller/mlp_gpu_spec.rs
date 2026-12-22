//! CTRL-175 (ABI 116): what the Metal kernel must know about a CTRL-110 head beyond the ABI-83 one (ELU, LayerNorm,
//! up to four hidden layers, an observation spec): 16 words of RolloutParams (`mlpx`, read only under
//! FC_MLPX(21); shaders/mlp_head_ext.metal). A plain ReLU head on the feature vector has none and keeps its own pipeline.

use crate::mlp_head::MlpHead;
use crate::mlp_obs::ObsBlock;
use crate::ref_preview::PreviewFrame;

pub(crate) const WORDS: usize = 16;
/// The kernel's observation buffer (mlp_head_ext.metal MLPX_MAX_IN).
pub(crate) const MAX_OBS_IN: usize = 256;

/// The kernel's block codes (mlp_head_ext.metal mlpx_input).
fn code(b: &ObsBlock) -> u32
{
	match b
	{
		ObsBlock::Feat => 0,
		ObsBlock::Preview(_) => 1,
		ObsBlock::Vel => 2,
		ObsBlock::Rot => 3,
		ObsBlock::UPrev => 4,
		ObsBlock::Anchor => 5,
	}
}

/// [n_hidden, h0..h3, act, ln, n_blocks, blocks as 4-bit codes, preview points, stride steps, body frame?, 0..].
pub(crate) fn words(h: &MlpHead, dt: f32) -> Result<[u32; WORDS], String>
{
	let mut w = [0u32; WORDS];
	w[0] = h.hidden().len() as u32;
	for (slot, &n) in w[1..5].iter_mut().zip(h.hidden())
	{
		*slot = n as u32;
	}
	w[5] = h.act().code();
	w[6] = h.ln() as u32;
	let blocks = h.obs().blocks();
	w[7] = blocks.len() as u32;
	w[8] = blocks.iter().enumerate().fold(0, |acc, (i, b)| acc | (code(b) << (4 * i)));
	if let Some(p) = h.obs().preview()
	{
		w[9] = p.points() as u32;
		w[10] = p.stride_steps(dt as f64)? as u32;
		w[11] = (p.frame() == PreviewFrame::Body) as u32;
	}
	Ok(w)
}
