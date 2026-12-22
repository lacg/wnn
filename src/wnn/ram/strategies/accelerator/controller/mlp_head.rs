//! CTRL-84 (ABI 71): the MLP baseline's policy head — a dense network in place of the WNN's
//! output-layer lookup, everything else of the controller unchanged.
//!
//! WHERE IT SITS. `WnnController::step` builds the feature vector (`compute_features`, the ONE
//! source of truth for the observation), then the WNN thresholds it, addresses the output
//! neurons and decodes each bank's cells to a raw decode in [0, 1] (`raw_bank_decode`). With a
//! head set, that raw decode is the head's output instead: the downstream decode (CTBR bank
//! alphabet, delta law, leak, clamp, the inner firmware rate loop), the plant, the scorers and
//! the DAgger trainer are the SAME code. So the MLP and the WNN differ ONLY in the function
//! features -> per-bank raw decode.
//!
//! INPUT: the pre-thermometer feature vector (`last_feature_vector`), standardised
//! `z_i = (x_i - shift_i) * scale_i` (shift/scale fitted on the training records; a constant
//! feature gets scale 0, i.e. no input). OUTPUT: `num_motors` raw decodes, the linear output
//! clamped to [0, 1] — exactly the range the WNN's decode spans.
//!
//! ARITHMETIC (the CPU/GPU parity contract): f32 throughout; each neuron is
//! `acc = b; for i in 0..n_in { acc = fma(w[i], z[i], acc) }` in ascending `i`, then the
//! activation. `f32::mul_add` and Metal's `fma` are both the correctly rounded fused op, so
//! with ReLU the CPU and the kernel (controller_rollout.metal `mlp_forward`) agree BIT FOR BIT
//! on the same input. ReLU is the only activation: it is the prereg's choice, and a tanh would go
//! through each side's own libm/Metal tanh (not bit-identical) — and its libm import alone tipped
//! the cdylib onto an ld-27106 bug (odd indirect-symbol count ⇒ mis-aligned LINKEDIT string pool,
//! dyld refuses the wheel), so it was dropped rather than worked around.
//!
//! PARAMETER LAYOUT (`params`, flat f32): per layer l (inputs n_l -> outputs n_{l+1}) the
//! row-major weights W_l[o][i] (o outer) then the biases b_l[o]; layers in order
//! input -> hidden_0 -> ... -> output. The GPU blob is `[shift | scale | params]`.
//!
//! CTRL-110 (ABI 84), the SimpleFlight head (Chen et al. 2025 §IV-B: "three-layer MLPs, with an
//! ELU activation function and a LayerNorm layer"), CPU ONLY:
//!   * `elu` — x > 0 ? x : expm1(x), with expm1 written in f32 fused multiply-adds only
//!     (`expm1_neg`: Cody–Waite reduction + a degree-9 Taylor polynomial + an exponent-bit
//!     scale), NO libm call: a libm import is what tipped the cdylib onto the ld-27106 bug (the
//!     tanh note above), and an fma-only expm1 is reproducible bit for bit by a Metal twin.
//!   * `+ln` — a LayerNorm after each hidden activation (Linear → act → LayerNorm, the
//!     OmniDrones `make_mlp` order SimpleFlight builds on), affine γ/β per unit, eps 1e-5
//!     (torch's default). Layout: a LayerNorm hidden layer stores W, b, then γ[o], β[o].
//!     Arithmetic: mean = (Σ x_i ascending, plain adds) / n; var = (Σ fma(d_i, d_i, ·)) / n;
//!     y_i = fma(d_i · (1 / sqrt(var + eps)), γ_i, β_i) — sqrt is the IEEE (hardware) op.
//!   * up to MLP_MAX_HIDDEN_LAYERS_CPU hidden layers (SimpleFlight: three).
//!   * an observation spec (mlp_obs.rs): what the input vector is (the WNN features, or the
//!     SimpleFlight blocks). The input standardisation applies to it unchanged.
//! CTRL-175 (ABI 116): the Metal twin of all of these is shaders/mlp_head_ext.metal. (Until ABI 115: refused, score with
//! WNN_CONTROLLER_GPU_EVAL=0, the CTRL-108 campaign's CPU scorer). The GPU twin is raised as an
//! open item on CTRL-110 (Rule 6b), not silently approximated.

/// The hidden-layer activation (the output layer is linear, then clamped to [0, 1]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MlpAct
{
	Relu,
	/// CTRL-110: ELU (α = 1), CPU only (see the module doc).
	Elu,
}

/// The LayerNorm epsilon (torch.nn.LayerNorm's default).
pub(crate) const LN_EPS: f32 = 1e-5;

impl MlpAct
{
	/// The activation alone ("relu" | "elu"). A head's full kind string (activation plus the
	/// optional "+ln") goes through `parse_kind`.
	pub(crate) fn parse(s: &str) -> Result<Self, String>
	{
		match s
		{
			"relu" => Ok(Self::Relu),
			"elu" => Ok(Self::Elu),
			_ => Err(format!("mlp activation {s:?}: \"relu\" (the CPU/GPU bit-parity activation) or \"elu\" (CTRL-110, CPU only)")),
		}
	}

	pub(crate) fn name(self) -> &'static str
	{
		match self
		{
			Self::Relu => "relu",
			Self::Elu => "elu",
		}
	}

	/// The kernel's activation code (P.mlp_act; ELU flies through mlp_head_ext.metal).
	pub(crate) fn code(self) -> u32
	{
		match self
		{
			Self::Relu => 0,
			Self::Elu => 1,
		}
	}

	#[inline]
	fn apply(self, v: f32) -> f32
	{
		match self
		{
			Self::Relu => v.max(0.0),
			Self::Elu =>
			{
				if v > 0.0
				{
					v
				}
				else
				{
					expm1_neg(v)
				}
			}
		}
	}
}

/// A head's kind string: "relu" | "elu" with an optional "+ln" suffix (LayerNorm after every
/// hidden activation) — the form the fit callback and the Python payload carry.
pub(crate) fn parse_kind(s: &str) -> Result<(MlpAct, bool), String>
{
	match s.strip_suffix("+ln")
	{
		Some(a) => Ok((MlpAct::parse(a)?, true)),
		None => Ok((MlpAct::parse(s)?, false)),
	}
}

pub(crate) fn kind_name(act: MlpAct, ln: bool) -> String
{
	if ln
	{
		format!("{}+ln", act.name())
	}
	else
	{
		act.name().to_string()
	}
}

/// e^x − 1 for x ≤ 0 (the ELU's negative branch) in f32 fused multiply-adds only — no libm.
/// x < −18 returns −1 (e^x < 2^−25 is below half an ulp of 1); NaN propagates.
/// Cody–Waite: x = n·ln2 + r, |r| ≤ ln2/2, n ∈ [−26, 0]; expm1(r) by the degree-9 Taylor
/// polynomial (Horner, fma; truncation < 1e−9 relative on |r| ≤ 0.347); then
/// expm1(x) = 2^n·expm1(r) + (2^n − 1), 2^n built from its exponent bits.
#[inline]
pub(crate) fn expm1_neg(x: f32) -> f32
{
	if x.is_nan()
	{
		return x;
	}
	if x < -18.0
	{
		return -1.0;
	}
	const LN2_HI: f32 = 0.693_145_75;
	const LN2_LO: f32 = 1.428_606_8e-6;
	const C: [f32; 9] = [
		1.0,
		0.5,
		1.0 / 6.0,
		1.0 / 24.0,
		1.0 / 120.0,
		1.0 / 720.0,
		1.0 / 5040.0,
		1.0 / 40320.0,
		1.0 / 362_880.0,
	];
	let n = (x * std::f32::consts::LOG2_E).round();
	let r = (-n).mul_add(LN2_LO, (-n).mul_add(LN2_HI, x));
	let mut p = C[8];
	for &c in C[..8].iter().rev()
	{
		p = p.mul_add(r, c);
	}
	let p = p * r;
	let ni = n as i32;
	if ni == 0
	{
		return p;
	}
	let two_n = f32::from_bits(((ni + 127) as u32) << 23);
	two_n.mul_add(p, two_n - 1.0)
}

/// In-place LayerNorm with affine γ/β (the module doc's arithmetic).
#[inline]
fn layer_norm(v: &mut [f32], gamma: &[f32], beta: &[f32])
{
	let n = v.len() as f32;
	let mut sum = 0.0f32;
	for &x in v.iter()
	{
		sum += x;
	}
	let mean = sum / n;
	let mut sq = 0.0f32;
	for &x in v.iter()
	{
		let d = x - mean;
		sq = d.mul_add(d, sq);
	}
	let inv = 1.0 / (sq / n + LN_EPS).sqrt();
	for (i, x) in v.iter_mut().enumerate()
	{
		*x = ((*x - mean) * inv).mul_add(gamma[i], beta[i]);
	}
}

/// The widest layer (input or hidden) the CPU head accepts. ABI 74 (29/11/2026, Luiz,
/// CTRL-97 Amendment 1): raised 1024 -> 4096 so the activation-capped (b) head (each hidden
/// layer doubled by the exact cap construction: 2x574 -> 2x1148) scores. The CPU forward has
/// no fixed-size buffer, so this is a sanity bound, not a layout one.
pub(crate) const MLP_MAX_WIDTH: usize = 4096;
/// The widest layer the Metal kernel holds: its thread-private `bufa`/`bufb`/`x` arrays are
/// 1024 floats (`#define MLP_MAX_WIDTH 1024` in controller_rollout.metal) and are NOT raised
/// (4096 would be 48 KB of private stack per rollout thread). A head wider than this is
/// REFUSED by both GPU paths (`MlpHead::gpu_fits`), never truncated.
pub(crate) const MLP_GPU_MAX_WIDTH: usize = 1024;
/// Hidden layers the kernel unrolls (1 or 2). The CPU path takes the same LAYER bound; WIDTHS
/// differ (CPU up to 4096, GPU 1024), so a CPU-scorable head can still be GPU-refused: see
/// `MlpHead::gpu_fits`.
pub(crate) const MLP_MAX_HIDDEN_LAYERS: usize = 2;
/// CTRL-110: hidden layers the CPU forward accepts (SimpleFlight's head has three). A head
/// deeper than MLP_MAX_HIDDEN_LAYERS is GPU-refused (gpu_fits).
pub(crate) const MLP_MAX_HIDDEN_LAYERS_CPU: usize = 4;

#[derive(Clone, Debug)]
pub(crate) struct MlpHead
{
	in_dim: usize,
	hidden: Vec<usize>,
	out_dim: usize,
	act: MlpAct,
	/// CTRL-110: a LayerNorm after every hidden activation (CPU only).
	ln: bool,
	/// CTRL-110: what the input vector is (default: the WNN feature vector, the ABI-83 head).
	obs: crate::mlp_obs::MlpObsSpec,
	shift: Vec<f32>,
	scale: Vec<f32>,
	params: Vec<f32>,
	/// CTRL-175: each dense layer's weights in the CPU forward's block layout (mlp_dense.rs), layer order.
	dense: Vec<crate::mlp_dense::DenseBlocks>,
	/// CTRL-168 (ABI 108): Some = the head's network is a Differentiable Weightless Controller
	/// (dwc_head.rs) instead of the dense net; the dense fields are then empty (hidden [], params
	/// []). None for every MLP head = the pre-ABI-108 struct, forward and checks unchanged.
	dwc: Option<crate::dwc_head::DwcHead>,
}

/// Number of f32 parameters (weights + biases) of a dense net with these widths.
#[cfg(test)]
pub(crate) fn param_count(in_dim: usize, hidden: &[usize], out_dim: usize) -> usize
{
	param_count_ln(in_dim, hidden, out_dim, false)
}

/// CTRL-110: param_count plus 2·width per hidden layer (γ, β) when the head has LayerNorm.
pub(crate) fn param_count_ln(in_dim: usize, hidden: &[usize], out_dim: usize, ln: bool) -> usize
{
	let dense: usize = layer_dims(in_dim, hidden, out_dim).iter().map(|&(i, o)| i * o + o).sum();
	dense + if ln { 2 * hidden.iter().sum::<usize>() } else { 0 }
}

fn layer_dims(in_dim: usize, hidden: &[usize], out_dim: usize) -> Vec<(usize, usize)>
{
	let mut widths = Vec::with_capacity(hidden.len() + 2);
	widths.push(in_dim);
	widths.extend_from_slice(hidden);
	widths.push(out_dim);
	widths.windows(2).map(|w| (w[0], w[1])).collect()
}

impl MlpHead
{
	/// The ABI-83 head: features in, no LayerNorm, at most MLP_MAX_HIDDEN_LAYERS hidden layers.
	pub(crate) fn new(
		in_dim: usize,
		hidden: Vec<usize>,
		out_dim: usize,
		act: MlpAct,
		shift: Vec<f32>,
		scale: Vec<f32>,
		params: Vec<f32>,
	) -> Result<Self, String>
	{
		if hidden.len() > MLP_MAX_HIDDEN_LAYERS
		{
			return Err(format!(
				"mlp head: {} hidden layers — 1..={MLP_MAX_HIDDEN_LAYERS} supported (the Metal kernel unrolls two)",
				hidden.len()
			));
		}
		Self::new_full(in_dim, hidden, out_dim, act, false, crate::mlp_obs::MlpObsSpec::default(), shift, scale, params)
	}

	/// CTRL-110: any head the CPU forward flies — LayerNorm, up to MLP_MAX_HIDDEN_LAYERS_CPU
	/// hidden layers, an observation spec. `in_dim` is the spec's width (the controller checks
	/// it against its own feature / motor counts at install time).
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn new_full(
		in_dim: usize,
		hidden: Vec<usize>,
		out_dim: usize,
		act: MlpAct,
		ln: bool,
		obs: crate::mlp_obs::MlpObsSpec,
		shift: Vec<f32>,
		scale: Vec<f32>,
		params: Vec<f32>,
	) -> Result<Self, String>
	{
		if in_dim == 0 || out_dim == 0
		{
			return Err(format!("mlp head: in_dim {in_dim} / out_dim {out_dim} must be > 0"));
		}
		if hidden.is_empty() || hidden.len() > MLP_MAX_HIDDEN_LAYERS_CPU
		{
			return Err(format!("mlp head: {} hidden layers — 1..={MLP_MAX_HIDDEN_LAYERS_CPU} supported", hidden.len()));
		}
		if let Some(&w) = hidden.iter().find(|&&w| w == 0 || w > MLP_MAX_WIDTH)
		{
			return Err(format!("mlp head: hidden width {w} outside 1..={MLP_MAX_WIDTH}"));
		}
		if in_dim > MLP_MAX_WIDTH
		{
			return Err(format!("mlp head: in_dim {in_dim} > {MLP_MAX_WIDTH}"));
		}
		if shift.len() != in_dim || scale.len() != in_dim
		{
			return Err(format!(
				"mlp head: shift/scale lengths {}/{} != in_dim {in_dim}",
				shift.len(),
				scale.len()
			));
		}
		let need = param_count_ln(in_dim, &hidden, out_dim, ln);
		if params.len() != need
		{
			return Err(format!("mlp head: {} params, the widths need {need}", params.len()));
		}
		if !(shift.iter().chain(&scale).chain(&params).all(|v| v.is_finite()))
		{
			return Err("mlp head: non-finite shift/scale/params".into());
		}
		let mut base = 0usize;
		let mut dense = Vec::new();
		for (l, (n_in, n_out)) in layer_dims(in_dim, &hidden, out_dim).into_iter().enumerate()
		{
			dense.push(crate::mlp_dense::DenseBlocks::new(&params[base..base + n_in * n_out + n_out], n_in, n_out));
			base += n_in * n_out + n_out + if ln && l < hidden.len() { 2 * n_out } else { 0 };
		}
		Ok(Self { in_dim, hidden, out_dim, act, ln, obs, shift, scale, params, dense, dwc: None })
	}

	/// CTRL-168 (ABI 108): a head whose network is the DWC `net` (dwc_head.rs), reading observation
	/// `obs` (its width must be net.in_dim(); set_mlp_head_core checks it against the controller).
	pub(crate) fn new_dwc(obs: crate::mlp_obs::MlpObsSpec, net: crate::dwc_head::DwcHead) -> Self
	{
		Self {
			in_dim: net.in_dim(),
			hidden: Vec::new(),
			out_dim: net.out_dim(),
			act: MlpAct::Relu,
			ln: false,
			obs,
			shift: Vec::new(),
			scale: Vec::new(),
			params: Vec::new(),
			dense: Vec::new(),
			dwc: Some(net),
		}
	}

	/// CTRL-168: the DWC network (None for a dense MLP head).
	pub(crate) fn dwc(&self) -> Option<&crate::dwc_head::DwcHead>
	{
		self.dwc.as_ref()
	}

	pub(crate) fn obs(&self) -> &crate::mlp_obs::MlpObsSpec
	{
		&self.obs
	}

	/// "relu" | "elu" (+ "+ln") — parse_kind's inverse.
	pub(crate) fn kind(&self) -> String
	{
		if self.dwc.is_some()
		{
			return "dwc".to_string();
		}
		kind_name(self.act, self.ln)
	}

	pub(crate) fn in_dim(&self) -> usize
	{
		self.in_dim
	}
	pub(crate) fn out_dim(&self) -> usize
	{
		self.out_dim
	}
	pub(crate) fn hidden(&self) -> &[usize]
	{
		&self.hidden
	}
	pub(crate) fn act(&self) -> MlpAct
	{
		self.act
	}
	pub(crate) fn params(&self) -> &[f32]
	{
		&self.params
	}
	pub(crate) fn shift(&self) -> &[f32]
	{
		&self.shift
	}
	pub(crate) fn scale(&self) -> &[f32]
	{
		&self.scale
	}

	/// The forward pass: `out[o]` = clamp(linear output o, 0, 1). `x.len() == in_dim`,
	/// `out.len() == out_dim` (caller-checked by WnnController::set_mlp_head_core).
	pub(crate) fn forward(&self, x: &[f32], out: &mut [f32])
	{
		if let Some(d) = self.dwc.as_ref()
		{
			return d.forward(x, out);
		}
		let mut cur: Vec<f32> = (0..self.in_dim).map(|i| (x[i] - self.shift[i]) * self.scale[i]).collect();
		let dims = layer_dims(self.in_dim, &self.hidden, self.out_dim);
		let last = dims.len() - 1;
		let mut base = 0usize;
		for (l, &(n_in, n_out)) in dims.iter().enumerate()
		{
			// Each neuron's own fma chain (module doc), 32 neurons side by side (mlp_dense.rs).
			let mut next = vec![0.0f32; n_out];
			self.dense[l].forward(&cur, &mut next);
			for slot in next.iter_mut()
			{
				*slot = if l == last { slot.clamp(0.0, 1.0) } else { self.act.apply(*slot) };
			}
			base += n_in * n_out + n_out;
			// CTRL-110: the hidden layer's LayerNorm (γ, β stored right after its biases).
			if self.ln && l != last
			{
				let (g, bt) = (&self.params[base..base + n_out], &self.params[base + n_out..base + 2 * n_out]);
				layer_norm(&mut next, g, bt);
				base += 2 * n_out;
			}
			cur = next;
		}
		out[..self.out_dim].copy_from_slice(&cur);
	}

	/// The kernel blob: `[shift | scale | per layer: DenseBlocks, (LayerNorm: γ, β)]` (CTRL-168: a DWC head's is DwcHead::gpu_blob).
	pub(crate) fn gpu_blob(&self) -> Vec<f32>
	{
		if let Some(d) = self.dwc.as_ref()
		{
			return d.gpu_blob();
		}
		let mut v = self.shift.clone();
		v.extend_from_slice(&self.scale);
		let mut base = 0usize;
		for (l, (n_in, n_out)) in layer_dims(self.in_dim, &self.hidden, self.out_dim).into_iter().enumerate()
		{
			v.extend_from_slice(self.dense[l].blocks());
			base += n_in * n_out + n_out;
			if self.ln && l < self.hidden.len()
			{
				v.extend_from_slice(&self.params[base..base + 2 * n_out]);
				base += 2 * n_out;
			}
		}
		v
	}

	/// Ok when the Metal kernel's fixed buffers hold every layer of this head (input and hidden;
	/// the output is MAX_ROTORS-bounded by set_mlp_head_core). The GPU paths call this BEFORE any
	/// dispatch, so a head wider than the kernel fails loudly instead of overrunning `bufa`.
	pub(crate) fn gpu_fits(&self) -> Result<(), String>
	{
		// CTRL-175 (ABI 116): the CTRL-110 heads (ELU, LayerNorm, up to 4 hidden layers, any observation spec) fly in
		// the kernel too (mlp_head_ext.metal), so only a buffer width can refuse one.
		if let Some(d) = self.dwc.as_ref()
		{
			return self.dwc_gpu_fits(d);
		}
		if !self.obs.is_features_only() && self.in_dim > crate::mlp_gpu_spec::MAX_OBS_IN
		{
			return Err(format!(
				"mlp head: observation {:?} is {} floats > the Metal kernel's {} (mlp_head_ext.metal MLPX_MAX_IN); score this head on the CPU (WNN_CONTROLLER_GPU_EVAL=0)",
				self.obs.spelling(),
				self.in_dim,
				crate::mlp_gpu_spec::MAX_OBS_IN
			));
		}
		let widest = self.hidden.iter().copied().chain(std::iter::once(self.in_dim)).max().unwrap_or(0);
		if widest > MLP_GPU_MAX_WIDTH
		{
			return Err(format!(
				"mlp head: layer width {widest} > the Metal kernel's {MLP_GPU_MAX_WIDTH} \
				 (controller_rollout.metal MLP_MAX_WIDTH); score this head on the CPU (WNN_CONTROLLER_GPU_EVAL=0)"
			));
		}
		Ok(())
	}

	/// The head the kernel's mlp_forward flies (ReLU, <= 2 hidden layers, no LayerNorm, the feature vector), or a DWC;
	/// any other goes through mlp_head_ext.metal.
	pub(crate) fn is_abi83(&self) -> bool
	{
		self.dwc.is_some() || (self.act == MlpAct::Relu && !self.ln && self.hidden.len() <= MLP_MAX_HIDDEN_LAYERS && self.obs.is_features_only())
	}

	pub(crate) fn ln(&self) -> bool
	{
		self.ln
	}

	/// CTRL-168 (ABI 109): the DWC twin (controller_rollout.metal dwc_forward) reads the feature vector.
	fn dwc_gpu_fits(&self, d: &crate::dwc_head::DwcHead) -> Result<(), String>
	{
		if !self.obs.is_features_only()
		{
			return Err(format!(
				"mlp head: a DWC head on obs {:?} has no Metal twin (the kernel reads the feature vector); \
				 score this head on the CPU (WNN_CONTROLLER_GPU_EVAL=0)",
				self.obs.spelling()
			));
		}
		d.gpu_fits().map_err(|e| format!("mlp head: {e}; score this head on the CPU (WNN_CONTROLLER_GPU_EVAL=0)"))
	}

	/// CTRL-168: both heads are DWCs of one circuit shape on one observation (one GPU specialization).
	pub(crate) fn same_dwc_shape(&self, o: &MlpHead) -> bool
	{
		match (self.dwc.as_ref(), o.dwc.as_ref())
		{
			(Some(a), Some(b)) => self.obs == o.obs && a.same_shape(b),
			_ => false,
		}
	}

	/// Same widths/activation (the GPU population must be uniform in shape).
	pub(crate) fn same_shape(&self, o: &MlpHead) -> bool
	{
		self.in_dim == o.in_dim
			&& self.hidden == o.hidden
			&& self.out_dim == o.out_dim
			&& self.act == o.act
			&& self.ln == o.ln
			&& self.obs == o.obs
			&& self.dwc.is_none()
			&& o.dwc.is_none()
	}

	/// Per-decision arithmetic: (multiply-accumulates, activations, f32 parameters read).
	pub(crate) fn cost(&self) -> (usize, usize, usize)
	{
		if self.dwc.is_some()
		{
			return (0, 0, 0); // no multiply-accumulates: DwcHead::cost counts compares / LUT reads / popcounts
		}
		let dims = layer_dims(self.in_dim, &self.hidden, self.out_dim);
		let macs = dims.iter().map(|&(i, o)| i * o).sum::<usize>() + self.in_dim; // + the standardisation multiply
		let acts = self.hidden.iter().sum::<usize>();
		// LayerNorm: ~3 multiply-adds per unit (the centred square, the scale and the affine).
		let macs = macs + if self.ln { 3 * acts } else { 0 };
		(macs, acts, self.params.len() + 2 * self.in_dim)
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	fn head(act: MlpAct, seed: u64) -> MlpHead
	{
		let (i, h, o) = (5usize, vec![7usize, 3], 4usize);
		let n = param_count(i, &h, o);
		let mut s = seed;
		let mut r = || {
			s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
			((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
		};
		let params: Vec<f32> = (0..n).map(|_| r()).collect();
		let shift: Vec<f32> = (0..i).map(|_| r()).collect();
		let scale: Vec<f32> = (0..i).map(|_| 1.0 + r()).collect();
		MlpHead::new(i, h, o, act, shift, scale, params).expect("head")
	}

	/// The forward equals a plain f64 evaluation of the same layout (catches a layout or
	/// index slip; f32 vs f64 rounding only).
	#[test]
	fn mlp_forward_matches_reference_layout()
	{
		for act in [MlpAct::Relu]
		{
			let h = head(act, 7);
			let x = [0.3f32, -1.2, 0.0, 2.5, -0.4];
			let mut out = [0.0f32; 4];
			h.forward(&x, &mut out);
			let mut cur: Vec<f64> = (0..5).map(|i| ((x[i] - h.shift[i]) * h.scale[i]) as f64).collect();
			let dims = layer_dims(5, &[7, 3], 4);
			let mut base = 0;
			for (l, &(ni, no)) in dims.iter().enumerate()
			{
				let mut nx = vec![0.0f64; no];
				for o in 0..no
				{
					let mut a = h.params[base + ni * no + o] as f64;
					for i in 0..ni
					{
						a += h.params[base + o * ni + i] as f64 * cur[i];
					}
					nx[o] = if l == 2 { a.clamp(0.0, 1.0) } else { a.max(0.0) };
				}
				base += ni * no + no;
				cur = nx;
			}
			for o in 0..4
			{
				assert!((out[o] as f64 - cur[o]).abs() < 1e-5, "{act:?} out {o}: {} vs {}", out[o], cur[o]);
			}
		}
	}

	#[test]
	fn mlp_forward_is_deterministic_and_clamped()
	{
		let h = head(MlpAct::Relu, 11);
		let x = [10.0f32, -10.0, 4.0, -3.0, 9.0];
		let (mut a, mut b) = ([0.0f32; 4], [0.0f32; 4]);
		h.forward(&x, &mut a);
		h.clone().forward(&x, &mut b);
		assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
		assert!(a.iter().all(|v| (0.0..=1.0).contains(v)));
	}

	#[test]
	fn mlp_refusals_and_cost()
	{
		assert!(MlpHead::new(3, vec![], 4, MlpAct::Relu, vec![0.0; 3], vec![1.0; 3], vec![]).is_err());
		assert!(MlpHead::new(3, vec![2, 2, 2], 4, MlpAct::Relu, vec![0.0; 3], vec![1.0; 3], vec![0.0; 100]).is_err());
		assert!(MlpHead::new(3, vec![2], 4, MlpAct::Relu, vec![0.0; 3], vec![1.0; 3], vec![0.0; 5]).is_err());
		let n = param_count(24, &[64, 64], 4);
		assert_eq!(n, 24 * 64 + 64 + 64 * 64 + 64 + 64 * 4 + 4);
		let h = MlpHead::new(24, vec![64, 64], 4, MlpAct::Relu, vec![0.0; 24], vec![1.0; 24], vec![0.0; n]).unwrap();
		assert_eq!(h.cost(), (24 * 64 + 64 * 64 + 64 * 4 + 24, 128, n + 48));
		assert!(MlpAct::parse("gelu").is_err() && MlpAct::parse("tanh").is_err());
	}

	/// CTRL-110: the fma-only expm1 against f64's exp_m1 over the whole negative range, and the
	/// ELU's continuity at 0. Bound: 2 ulp of the result (or 2e-38 absolute near 0).
	#[test]
	fn expm1_neg_is_accurate_and_libm_free()
	{
		let mut worst = 0.0f64;
		let mut x = -20.0f32;
		while x <= 0.0
		{
			let got = expm1_neg(x) as f64;
			let want = (x as f64).exp_m1();
			let ulp = (want.abs() as f32).max(f32::MIN_POSITIVE);
			let ulp = (f32::from_bits(ulp.to_bits() + 1) - ulp) as f64;
			let err = (got - want).abs() / ulp;
			worst = worst.max(err);
			assert!(err <= 2.0, "expm1_neg({x}) = {got}, want {want} ({err:.2} ulp)");
			x += 0.000_731;
		}
		for &t in &[-1e-30f32, -1e-7, -0.346, -0.347, -0.35, -0.6931472, -17.99, -18.0, -18.01, -1e30]
		{
			let (g, w) = (expm1_neg(t) as f64, (t as f64).exp_m1());
			assert!((g - w).abs() <= 2.0 * f32::EPSILON as f64 * w.abs().max(1e-30) + 1e-38, "{t}: {g} vs {w}");
		}
		assert_eq!(expm1_neg(0.0), 0.0);
		assert!(expm1_neg(f32::NAN).is_nan());
		assert_eq!(MlpAct::Elu.apply(0.5), 0.5);
		assert!((MlpAct::Elu.apply(-1e-6) + 1e-6).abs() < 1e-12, "continuous at 0");
		eprintln!("expm1_neg worst error over [-20, 0]: {worst:.3} ulp");
	}

	fn rnd(seed: u64, n: usize) -> Vec<f32>
	{
		let mut s = seed;
		(0..n)
			.map(|_| {
				s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
				((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
			})
			.collect()
	}

	/// CTRL-110: a 3-hidden-layer ELU + LayerNorm head against an f64 evaluation of the
	/// documented layout (Linear → ELU → LayerNorm per hidden layer, linear output, clamp).
	#[test]
	fn elu_layernorm_three_layer_matches_reference_layout()
	{
		let (i, h, o) = (7usize, vec![9usize, 6, 5], 4usize);
		let n = param_count_ln(i, &h, o, true);
		assert_eq!(n, param_count(i, &h, o) + 2 * (9 + 6 + 5));
		let mut params = rnd(3, n);
		for v in params.iter_mut()
		{
			*v *= 2.0;
		}
		let shift = rnd(5, i);
		let scale: Vec<f32> = rnd(6, i).iter().map(|v| 1.0 + v).collect();
		let obs = crate::mlp_obs::MlpObsSpec::default();
		let head = MlpHead::new_full(i, h.clone(), o, MlpAct::Elu, true, obs, shift.clone(), scale.clone(), params.clone()).unwrap();
		assert_eq!(head.kind(), "elu+ln");
		let x = [0.3f32, -1.2, 0.0, 2.5, -0.4, 0.9, -2.2];
		let mut out = [0.0f32; 4];
		head.forward(&x, &mut out);
		let mut cur: Vec<f64> = (0..i).map(|k| ((x[k] - shift[k]) * scale[k]) as f64).collect();
		let dims = layer_dims(i, &h, o);
		let mut base = 0;
		for (l, &(ni, no)) in dims.iter().enumerate()
		{
			let mut nx = vec![0.0f64; no];
			for oo in 0..no
			{
				let mut a = params[base + ni * no + oo] as f64;
				for k in 0..ni
				{
					a += params[base + oo * ni + k] as f64 * cur[k];
				}
				nx[oo] = if l == dims.len() - 1 { a.clamp(0.0, 1.0) } else if a > 0.0 { a } else { a.exp_m1() };
			}
			base += ni * no + no;
			if l != dims.len() - 1
			{
				let mean = nx.iter().sum::<f64>() / no as f64;
				let var = nx.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / no as f64;
				let inv = 1.0 / (var + LN_EPS as f64).sqrt();
				for (k, v) in nx.iter_mut().enumerate()
				{
					*v = (*v - mean) * inv * params[base + k] as f64 + params[base + no + k] as f64;
				}
				base += 2 * no;
			}
			cur = nx;
		}
		assert_eq!(base, n, "every parameter consumed");
		for k in 0..o
		{
			assert!((out[k] as f64 - cur[k]).abs() < 2e-5, "out {k}: {} vs {}", out[k], cur[k]);
		}
		let mut again = [0.0f32; 4];
		head.clone().forward(&x, &mut again);
		assert_eq!(out.map(f32::to_bits), again.map(f32::to_bits), "deterministic");
	}

	/// CTRL-110: the kinds parse / print; the GPU refuses every CPU-only head; the ABI-83
	/// constructor keeps its 2-layer bound.
	#[test]
	fn ctrl110_kinds_and_gpu_fit()
	{
		assert_eq!(parse_kind("elu+ln").unwrap(), (MlpAct::Elu, true));
		assert_eq!(parse_kind("relu").unwrap(), (MlpAct::Relu, false));
		assert!(parse_kind("elu+bn").is_err() && parse_kind("+ln").is_err());
		assert_eq!(kind_name(MlpAct::Relu, true), "relu+ln");
		let obs = crate::mlp_obs::MlpObsSpec::default();
		let mk = |act, ln, hidden: Vec<usize>, obs: crate::mlp_obs::MlpObsSpec| {
			let n = param_count_ln(5, &hidden, 4, ln);
			MlpHead::new_full(5, hidden, 4, act, ln, obs, vec![0.0; 5], vec![1.0; 5], vec![0.0; n]).unwrap()
		};
		assert!(mk(MlpAct::Relu, false, vec![8, 8], obs.clone()).gpu_fits().is_ok(), "the ABI-83 head still fits");
		assert!(mk(MlpAct::Elu, false, vec![8], obs.clone()).gpu_fits().is_ok());
		assert!(mk(MlpAct::Relu, true, vec![8], obs.clone()).gpu_fits().is_ok());
		assert!(mk(MlpAct::Relu, false, vec![8, 8, 8], obs.clone()).gpu_fits().is_ok());
		let sf = crate::mlp_obs::MlpObsSpec::parse("vel,rot").unwrap();
		assert!(mk(MlpAct::Relu, false, vec![8], sf.clone()).gpu_fits().is_ok());
		assert!(!mk(MlpAct::Relu, false, vec![8], sf).same_shape(&mk(MlpAct::Relu, false, vec![8], obs.clone())));
		assert!(MlpHead::new(5, vec![8, 8, 8], 4, MlpAct::Relu, vec![0.0; 5], vec![1.0; 5], vec![0.0; param_count(5, &[8, 8, 8], 4)]).is_err());
		let n5 = param_count_ln(5, &[2; 5], 4, false);
		assert!(MlpHead::new_full(5, vec![2; 5], 4, MlpAct::Elu, false, obs, vec![0.0; 5], vec![1.0; 5], vec![0.0; n5]).is_err(), "> 4 hidden");
	}
}
