//! `VoteBits`: one neuron's output on every held-out row of one fold, one bit
//! per row (row r at word r / 64, bit r % 64). Bits past `rows` are zero.

pub(crate) struct VoteBits
{
	words: Vec<u64>,
	rows: usize,
}

impl VoteBits
{
	/// Bit r = `fired(r)` for r in 0..rows.
	pub(crate) fn from_fn(rows: usize, fired: impl Fn(usize) -> bool) -> Self
	{
		let mut words = vec![0u64; rows.div_ceil(64)];
		for r in (0..rows).filter(|&r| fired(r))
		{
			words[r / 64] |= 1u64 << (r % 64);
		}
		Self { words, rows }
	}

	pub(crate) fn rows(&self) -> usize
	{
		self.rows
	}

	pub(crate) fn words(&self) -> &[u64]
	{
		&self.words
	}

	/// Heap bytes held.
	pub(crate) fn bytes(&self) -> usize
	{
		self.words.len() * 8
	}

	#[cfg(test)]
	pub(crate) fn bit(&self, row: usize) -> bool
	{
		(self.words[row / 64] >> (row % 64)) & 1 == 1
	}
}
