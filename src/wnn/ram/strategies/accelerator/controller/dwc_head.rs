//! CTRL-168 (ABI 108): the Differentiable Weightless Controller's DEPLOYED circuit (Kresse & Lampert,
//! ICML 2026) as a policy head beside the MLP — the network an `MlpHead` carries when the rival is a
//! DWC (mlp_head.rs `MlpHead::new_dwc`), so the observation, the action override, the DAgger loop,
//! the scorers and the PPO env are the SAME code the MLP rivals fly.
//!
//! FORWARD (pure lookup after the thresholds; the Python reference is
//! wnn/control_bench/rivals/dwc/dwc_lookup.py `lookup_forward`, matched bit for bit):
//!   z_d = clamp((x_d - mean_d) / sqrt(var_d + 1e-8), -clip, clip)            f32, IEEE div / sqrt
//!   bit(d * B + b) = z_d > t_b                                               B thermometer bits
//!   per layer, LUT j: addr = sum_l bit(wiring[j * n + l]) << l;  out_j = (table_j >> addr) & 1
//!   per output a: pop_a = popcount of LUTs [a * g, (a + 1) * g) of the last layer
//!   action_a = action_table[a * (g + 1) + pop_a]                             (in [0, 1])
//! The head's affine and squash (clamp01 for DAgger / tanh01 for SAC) are TABULATED per popcount at
//! export (by the trainer, on the CPU): no libm call, no float arithmetic after the thresholds.
//! METAL TWIN (CTRL-168, ABI 109): controller_rollout.metal `dwc_forward` under FC_DWC(17). The
//! standard deviation sqrt(var + eps) is computed HERE (`sd`, one source for the CPU forward and the
//! blob), so the kernel's only float ops are a subtract, a correctly rounded divide (strict-FP
//! scope), the clamp and the compares: bit-identical by construction, pinned by
//! ctrl168_dwc_metal_tests.rs.

/// The thermometer's variance epsilon (DWC sac.py ObsNorm.norm: `sqrt(var + 1e-8)`).
pub(crate) const DWC_VAR_EPS: f32 = 1e-8;
/// LUT fan-in bound: a truth table is one u64 (2^6 addresses).
pub(crate) const DWC_MAX_N: usize = 6;
/// Thermometer bits per input bound (the paper's ablation tops at 255).
pub(crate) const DWC_MAX_BITS: usize = 255;
/// LUTs per layer bound (the paper's widest model is 16,384).
pub(crate) const DWC_MAX_LUTS: usize = 16_384;
/// LUTs per layer the Metal kernel holds (controller_rollout.metal DWC_GPU_MAX_WORDS x 32).
pub(crate) const DWC_GPU_MAX_LUTS: usize = 4096;
/// Thermometer bits (in_dim x bits) the Metal kernel holds (DWC_GPU_MAX_IN_WORDS x 32): every legal
/// DWC_GPU_MAX_IN x DWC_MAX_BITS thermometer (12,240 bits) fits.
pub(crate) const DWC_GPU_MAX_IN_BITS: usize = 384 * 32;
/// Inputs the Metal kernel normalises (controller_rollout.metal MAX_FEATURES).
pub(crate) const DWC_GPU_MAX_IN: usize = 48;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DwcHead
{
	in_dim: usize,
	out_dim: usize,
	bits: usize,
	n: usize,
	sizes: Vec<usize>,
	mean: Vec<f32>,
	var: Vec<f32>,
	clip: f32,
	thresholds: Vec<f32>,
	wiring: Vec<Vec<u32>>,
	tables: Vec<Vec<u64>>,
	action_table: Vec<f32>,
}

/// The arrays of one DWC, as the trainer exports them (DwcPayload.rust_tuple).
pub(crate) struct DwcParts
{
	pub(crate) bits: usize,
	pub(crate) n: usize,
	pub(crate) sizes: Vec<usize>,
	pub(crate) mean: Vec<f32>,
	pub(crate) var: Vec<f32>,
	pub(crate) clip: f32,
	pub(crate) thresholds: Vec<f32>,
	pub(crate) wiring: Vec<Vec<u32>>,
	pub(crate) tables: Vec<Vec<u64>>,
	pub(crate) action_table: Vec<f32>,
}

impl DwcHead
{
	pub(crate) fn new(in_dim: usize, out_dim: usize, p: DwcParts) -> Result<Self, String>
	{
		check_shape(in_dim, out_dim, &p)?;
		check_values(in_dim, &p)?;
		Ok(Self {
			in_dim,
			out_dim,
			bits: p.bits,
			n: p.n,
			sizes: p.sizes,
			mean: p.mean,
			var: p.var,
			clip: p.clip,
			thresholds: p.thresholds,
			wiring: p.wiring,
			tables: p.tables,
			action_table: p.action_table,
		})
	}

	pub(crate) fn in_dim(&self) -> usize
	{
		self.in_dim
	}

	pub(crate) fn out_dim(&self) -> usize
	{
		self.out_dim
	}

	/// The parts back (WnnController.dwc_head_export: the trainer's kept-head check).
	pub(crate) fn parts(&self) -> DwcParts
	{
		DwcParts {
			bits: self.bits,
			n: self.n,
			sizes: self.sizes.clone(),
			mean: self.mean.clone(),
			var: self.var.clone(),
			clip: self.clip,
			thresholds: self.thresholds.clone(),
			wiring: self.wiring.clone(),
			tables: self.tables.clone(),
			action_table: self.action_table.clone(),
		}
	}

	/// Per decision: (threshold compares, LUT reads, popcounts).
	pub(crate) fn cost(&self) -> (usize, usize, usize)
	{
		(self.in_dim * self.bits, self.sizes.iter().sum(), self.out_dim)
	}

	/// The normaliser's standard deviation of input `d` (the CPU forward and the Metal blob both read it).
	fn sd(&self, d: usize) -> f32
	{
		(self.var[d] + DWC_VAR_EPS).sqrt()
	}

	/// The thermometer code of `x` (one byte per bit, feature-major).
	fn thermometer(&self, x: &[f32]) -> Vec<u8>
	{
		let mut bits = vec![0u8; self.in_dim * self.bits];
		for d in 0..self.in_dim
		{
			let z = ((x[d] - self.mean[d]) / self.sd(d)).clamp(-self.clip, self.clip);
			for (b, &t) in self.thresholds.iter().enumerate()
			{
				bits[d * self.bits + b] = (z > t) as u8;
			}
		}
		bits
	}

	fn layer(&self, l: usize, input: &[u8]) -> Vec<u8>
	{
		let (w, t) = (&self.wiring[l], &self.tables[l]);
		(0..self.sizes[l])
			.map(|j| {
				let mut addr = 0u32;
				for k in 0..self.n
				{
					addr |= (input[w[j * self.n + k] as usize] as u32) << k;
				}
				((t[j] >> addr) & 1) as u8
			})
			.collect()
	}

	pub(crate) fn forward(&self, x: &[f32], out: &mut [f32])
	{
		let mut h = self.thermometer(x);
		for l in 0..self.sizes.len()
		{
			h = self.layer(l, &h);
		}
		let g = self.group();
		for (a, slot) in out[..self.out_dim].iter_mut().enumerate()
		{
			let pop: usize = h[a * g..(a + 1) * g].iter().map(|&b| b as usize).sum();
			*slot = self.action_table[a * (g + 1) + pop];
		}
	}
}

impl DwcHead
{
	/// Same circuit shape (the GPU population is one specialization with one blob stride).
	pub(crate) fn same_shape(&self, o: &DwcHead) -> bool
	{
		(self.in_dim, self.out_dim, self.bits, self.n) == (o.in_dim, o.out_dim, o.bits, o.n) && self.sizes == o.sizes
	}

	/// Ok when the Metal kernel's private buffers hold this circuit (checked BEFORE any dispatch).
	pub(crate) fn gpu_fits(&self) -> Result<(), String>
	{
		if self.in_dim > DWC_GPU_MAX_IN || self.in_dim * self.bits > DWC_GPU_MAX_IN_BITS
		{
			return Err(format!(
				"dwc head: {} inputs x {} bits exceed the Metal kernel's {DWC_GPU_MAX_IN} inputs / {DWC_GPU_MAX_IN_BITS} thermometer bits",
				self.in_dim, self.bits
			));
		}
		if let Some(&s) = self.sizes.iter().find(|&&s| s > DWC_GPU_MAX_LUTS)
		{
			return Err(format!("dwc head: a {s}-LUT layer exceeds the Metal kernel's {DWC_GPU_MAX_LUTS}"));
		}
		Ok(())
	}

	/// The Metal blob, 32-bit words (floats as their bits; controller_rollout.metal `dwc_forward`):
	/// [L, bits, n, g, clip | sizes[L] | mean[in] | sd[in] | thresholds[bits] | action[out (g + 1)] |
	///  per layer: wiring[s n], tables[s] as (lo, hi) word pairs].
	pub(crate) fn gpu_blob(&self) -> Vec<f32>
	{
		let mut w: Vec<u32> = vec![self.sizes.len() as u32, self.bits as u32, self.n as u32, self.group() as u32, self.clip.to_bits()];
		w.extend(self.sizes.iter().map(|&s| s as u32));
		w.extend(self.mean.iter().map(|v| v.to_bits()));
		w.extend((0..self.in_dim).map(|d| self.sd(d).to_bits()));
		w.extend(self.thresholds.iter().chain(&self.action_table).map(|v| v.to_bits()));
		for (wire, table) in self.wiring.iter().zip(&self.tables)
		{
			w.extend_from_slice(wire);
			w.extend(table.iter().flat_map(|&t| [t as u32, (t >> 32) as u32]));
		}
		w.into_iter().map(f32::from_bits).collect()
	}

	/// LUTs per popcount group of the last layer.
	fn group(&self) -> usize
	{
		self.sizes[self.sizes.len() - 1] / self.out_dim
	}
}

fn check_shape(in_dim: usize, out_dim: usize, p: &DwcParts) -> Result<(), String>
{
	if in_dim == 0 || out_dim == 0 || p.bits == 0 || p.bits > DWC_MAX_BITS || p.n == 0 || p.n > DWC_MAX_N
	{
		return Err(format!(
			"dwc head: in_dim {in_dim} / out_dim {out_dim} must be > 0, bits {} in 1..={DWC_MAX_BITS}, n {} in 1..={DWC_MAX_N}",
			p.bits, p.n
		));
	}
	if p.sizes.is_empty() || p.sizes.iter().any(|&s| s == 0 || s > DWC_MAX_LUTS)
	{
		return Err(format!("dwc head: layer sizes {:?} (each 1..={DWC_MAX_LUTS}, at least one layer)", p.sizes));
	}
	let last = p.sizes[p.sizes.len() - 1];
	if last % out_dim != 0
	{
		return Err(format!("dwc head: the last layer's {last} LUTs do not split into {out_dim} popcount groups"));
	}
	if p.mean.len() != in_dim || p.var.len() != in_dim || p.thresholds.len() != p.bits
	{
		return Err(format!(
			"dwc head: mean/var/thresholds lengths {}/{}/{} != in_dim {in_dim} / bits {}",
			p.mean.len(),
			p.var.len(),
			p.thresholds.len(),
			p.bits
		));
	}
	if p.wiring.len() != p.sizes.len() || p.tables.len() != p.sizes.len()
	{
		return Err(format!("dwc head: {} wiring / {} table layers for {} sizes", p.wiring.len(), p.tables.len(), p.sizes.len()));
	}
	let need = out_dim * (last / out_dim + 1);
	if p.action_table.len() != need
	{
		return Err(format!("dwc head: action table {} floats, need out_dim x (g + 1) = {need}", p.action_table.len()));
	}
	check_layers(in_dim, p)
}

fn check_layers(in_dim: usize, p: &DwcParts) -> Result<(), String>
{
	let mut width = in_dim * p.bits;
	for (l, &s) in p.sizes.iter().enumerate()
	{
		if p.wiring[l].len() != s * p.n || p.tables[l].len() != s
		{
			return Err(format!("dwc head: layer {l}: {} wires / {} tables, need {} / {s}", p.wiring[l].len(), p.tables[l].len(), s * p.n));
		}
		if let Some(&w) = p.wiring[l].iter().find(|&&w| w as usize >= width)
		{
			return Err(format!("dwc head: layer {l} wires input {w} of a {width}-wide input"));
		}
		if p.n < DWC_MAX_N && p.tables[l].iter().any(|&t| t >> (1u32 << p.n) != 0)
		{
			return Err(format!("dwc head: layer {l} has truth-table bits above address 2^{} - 1", p.n));
		}
		width = s;
	}
	Ok(())
}

fn check_values(in_dim: usize, p: &DwcParts) -> Result<(), String>
{
	let finite = |v: &[f32]| v.iter().all(|x| x.is_finite());
	if !finite(&p.mean) || !finite(&p.var) || !finite(&p.thresholds) || !p.clip.is_finite() || p.clip <= 0.0
	{
		return Err("dwc head: non-finite mean/var/thresholds or clip <= 0".into());
	}
	if p.var.iter().any(|&v| v < 0.0)
	{
		return Err(format!("dwc head: a negative variance among the {in_dim} inputs"));
	}
	if p.action_table.iter().any(|&a| !(0.0..=1.0).contains(&a))
	{
		return Err("dwc head: the action table must lie in [0, 1] (the per-bank raw decode)".into());
	}
	Ok(())
}

#[cfg(test)]
mod tests
{
	use super::*;

	/// in 2, B 3, layers [4, 2] with n 2, out 2 (g = 1): every value hand-checkable.
	fn tiny() -> DwcHead
	{
		DwcHead::new(
			2,
			2,
			DwcParts {
				bits: 3,
				n: 2,
				sizes: vec![4, 2],
				mean: vec![0.0, 1.0],
				var: vec![1.0, 4.0],
				clip: 10.0,
				thresholds: vec![-1.0, 0.0, 1.0],
				// layer 0 reads input bits (6 wide); layer 1 reads layer-0 outputs (4 wide)
				wiring: vec![vec![0, 1, 1, 2, 3, 4, 4, 5], vec![0, 1, 2, 3]],
				// n = 2: table bit a = output at address a. 0b1000 = AND, 0b1110 = OR, 0b0110 = XOR, 0b0001 = NOR
				tables: vec![vec![0b1000, 0b1110, 0b0110, 0b0001], vec![0b1110, 0b1000]],
				action_table: vec![0.1, 0.9, 0.2, 0.8],
			},
		)
		.expect("tiny dwc")
	}

	#[test]
	fn tiny_forward_by_hand()
	{
		let h = tiny();
		let mut out = [0.0f32; 2];
		// x = (0.5, 1.0): z0 = 0.5 -> bits 1,1,0 ; z1 = 0 -> bits 1,0,0  => input bits [1,1,0,1,0,0]
		// layer 0: AND(b0,b1)=1, OR(b1,b2)=1, XOR(b3,b4)=1, NOR(b4,b5)=1  => [1,1,1,1]
		// layer 1: OR(1,1)=1, AND(1,1)=1  => pops 1, 1  => (0.9, 0.8)
		h.forward(&[0.5, 1.0], &mut out);
		assert_eq!(out, [0.9, 0.8]);
		// x = (-5, 1.0): z0 = -5 -> 0,0,0 ; z1 = 0 -> 1,0,0  => [0,0,0,1,0,0]
		// layer 0: AND 0, OR 0, XOR 1, NOR 1 => layer 1: OR(0,0)=0, AND(1,1)=1 => (0.1, 0.8)
		h.forward(&[-5.0, 1.0], &mut out);
		assert_eq!(out, [0.1, 0.8]);
	}

	#[test]
	fn clip_bounds_the_normalised_input()
	{
		let mut p = tiny().parts();
		p.thresholds = vec![-1.0, 0.0, 10.0];
		p.clip = 10.0;
		let h = DwcHead::new(2, 2, p).unwrap();
		let mut a = [0.0f32; 2];
		let mut b = [0.0f32; 2];
		// a huge x clamps to z = 10, never above the threshold at 10 (== the torch clamp then compare)
		h.forward(&[1e9, 1.0], &mut a);
		h.forward(&[10.0, 1.0], &mut b);
		assert_eq!(a, b);
	}

	#[test]
	fn refusals()
	{
		let ok = || tiny().parts();
		let bad = |f: &dyn Fn(&mut DwcParts)| {
			let mut p = ok();
			f(&mut p);
			DwcHead::new(2, 2, p).is_err()
		};
		assert!(bad(&|p| p.n = 7));
		assert!(bad(&|p| p.sizes = vec![4, 3]));
		assert!(bad(&|p| p.wiring[0][0] = 6));
		assert!(bad(&|p| p.wiring[1][0] = 4));
		assert!(bad(&|p| p.tables[0][0] = 1 << 4));
		assert!(bad(&|p| p.action_table[0] = 1.5));
		assert!(bad(&|p| p.action_table.pop().map_or((), |_| ())));
		assert!(bad(&|p| p.var[0] = -1.0));
		assert!(bad(&|p| p.mean = vec![0.0]));
		assert!(bad(&|p| p.clip = 0.0));
		assert!(DwcHead::new(2, 3, ok()).is_err(), "2 last-layer LUTs into 3 groups");
	}

	#[test]
	fn six_input_tables_use_all_64_bits()
	{
		// n = 6, one layer of 2 LUTs over 1 input x 63 bits; LUT 0 = constant 1 (all 64 bits set).
		let p = DwcParts {
			bits: 63,
			n: 6,
			sizes: vec![2],
			mean: vec![0.0],
			var: vec![1.0],
			clip: 10.0,
			thresholds: (0..63).map(|i| i as f32 - 31.0).collect(),
			wiring: vec![vec![0, 1, 2, 3, 4, 5, 62, 61, 60, 59, 58, 57]],
			tables: vec![vec![u64::MAX, 1u64 << 63]],
			action_table: vec![0.0, 0.5, 1.0],
		};
		let h = DwcHead::new(1, 1, p).unwrap();
		let mut out = [0.0f32; 1];
		// z = 10: bits 0..=41 set (t <= 9 < 10)... LUT 0 = 1; LUT 1 reads bits 62..57 (t = 31..26 > 10) = 0 -> addr 0 -> 0
		h.forward(&[10.0], &mut out);
		assert_eq!(out, [0.5]);
		// z = -10: no bit set; LUT 0 still 1 (constant), LUT 1 addr 0 -> 0
		h.forward(&[-10.0], &mut out);
		assert_eq!(out, [0.5]);
	}
}
