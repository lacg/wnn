//! CTRL-175: one dense layer of the MLP head's CPU forward, SIMD across NEURONS. Each neuron is still the head's
//! contract (mlp_head.rs): `acc = b; for i ascending { acc = fma(w[i], x[i], acc) }`. LANES neurons advance
//! together over the same input, so every neuron runs exactly its own scalar chain and the output is bit for bit
//! the one-neuron-at-a-time loop's. That loop is latency-bound (one fma at a time) and could never vectorise.
//! The Metal kernel reads the same blocks (mlp_head_ext.metal mlp_dense).

/// Neurons per block (mlp_head_ext.metal MLP_LANES).
const LANES: usize = 32;

#[derive(Clone, Debug)]
pub(crate) struct DenseBlocks
{
	n_in: usize,
	/// Blocks of LANES neurons: [bias x LANES | w[·][0] x LANES | w[·][1] x LANES | ...], padded with zeros.
	blocks: Vec<f32>,
}

impl DenseBlocks
{
	/// `wb` = the layer's row-major weights W[o][i], then its biases.
	pub(crate) fn new(wb: &[f32], n_in: usize, n_out: usize) -> Self
	{
		let stride = LANES * (n_in + 1);
		let mut blocks = vec![0.0f32; n_out.div_ceil(LANES) * stride];
		for o in 0..n_out
		{
			let (base, lane) = (o / LANES * stride, o % LANES);
			blocks[base + lane] = wb[n_in * n_out + o];
			for i in 0..n_in
			{
				blocks[base + (i + 1) * LANES + lane] = wb[o * n_in + i];
			}
		}
		Self { n_in, blocks }
	}

	/// The blocks as the kernel's blob carries them.
	pub(crate) fn blocks(&self) -> &[f32]
	{
		&self.blocks
	}

	/// out[o] = b[o] + Σ w[o][i]·x[i], each neuron its own ascending fma chain.
	pub(crate) fn forward(&self, x: &[f32], out: &mut [f32])
	{
		let x = &x[..self.n_in];
		for (block, o) in self.blocks.chunks_exact(LANES * (self.n_in + 1)).zip(out.chunks_mut(LANES))
		{
			let (bias, weights) = block.split_at(LANES);
			let mut acc: [f32; LANES] = bias.try_into().expect("LANES biases");
			for (w, &xi) in weights.chunks_exact(LANES).zip(x)
			{
				for (a, &wl) in acc.iter_mut().zip(w)
				{
					*a = wl.mul_add(xi, *a);
				}
			}
			o.copy_from_slice(&acc[..o.len()]);
		}
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	fn noise(n: usize, seed: u32) -> Vec<f32>
	{
		let mut s = seed;
		(0..n)
			.map(|_| {
				s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
				(s >> 8) as f32 / 8_388_608.0 - 1.0
			})
			.collect()
	}

	/// The pre-CTRL-175 loop, verbatim.
	fn scalar(wb: &[f32], x: &[f32], n_in: usize, n_out: usize) -> Vec<f32>
	{
		(0..n_out)
			.map(|o| {
				let mut acc = wb[n_in * n_out + o];
				for i in 0..n_in
				{
					acc = wb[o * n_in + i].mul_add(x[i], acc);
				}
				acc
			})
			.collect()
	}

	#[test]
	fn ctrl175_dense_blocks_equal_the_scalar_chain()
	{
		for (n_in, n_out) in [(1, 1), (57, 555), (555, 555), (555, 4), (3, 33), (256, 64)]
		{
			let (wb, x) = (noise(n_in * n_out + n_out, 7), noise(n_in, 11));
			let mut out = vec![0.0f32; n_out];
			DenseBlocks::new(&wb, n_in, n_out).forward(&x, &mut out);
			let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
			assert_eq!(bits(&out), bits(&scalar(&wb, &x, n_in, n_out)), "{n_in} -> {n_out}");
		}
	}

	#[test]
	#[ignore = "bench: cargo test ... ctrl175_dense_speed -- --ignored --nocapture"]
	fn ctrl175_dense_speed()
	{
		let (n_in, n_out) = (555, 555);
		let (wb, x) = (noise(n_in * n_out + n_out, 7), noise(n_in, 11));
		let d = DenseBlocks::new(&wb, n_in, n_out);
		let mut out = vec![0.0f32; n_out];
		let time = |f: &mut dyn FnMut()| {
			let t = std::time::Instant::now();
			(0..200).for_each(|_| f());
			t.elapsed().as_secs_f64() / 200.0 * 1e6
		};
		let blocks = time(&mut || d.forward(std::hint::black_box(&x), std::hint::black_box(&mut out)));
		let slow = time(&mut || drop(std::hint::black_box(scalar(&wb, std::hint::black_box(&x), n_in, n_out))));
		eprintln!("[ctrl175] 555 x 555 dense: scalar {slow:.1} us, blocks {blocks:.1} us, x{:.1}", slow / blocks);
	}
}
