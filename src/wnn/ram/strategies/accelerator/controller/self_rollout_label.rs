//! CTRL-170 route 1 (ABI 103): the label source `SelfRollout` — one branch point's verdict, the
//! student improved by its OWN rollouts (one step of approximate policy iteration; no external
//! controller, no teacher is ever built — teacher_guard counts 0).
//!
//! At the branch state the student's decision read the output addresses `addrs` and decoded each bank
//! greedily to `decode`; the branches held bank `bank` at decode + δ·k, k ∈ {−1, 0, +1}, and flew on
//! greedily. `best_k` is the branch whose return beat k = 0 by more than the dead band in every draw
//! (and the draws agreed), else 0 (no label). The LABEL is the raw decode `target`: bank `bank` at
//! decode + δ·best_k, every other bank at its own current decode (written only when the round writes
//! all banks).

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct SelfRolloutLabel
{
	/// The branch state's output addresses (one per output neuron).
	pub(crate) addrs: Vec<u64>,
	/// The greedy raw decode per bank at the branch state.
	pub(crate) decode: Vec<f32>,
	pub(crate) bank: usize,
	/// −1 / +1 = a label; 0 = no label.
	pub(crate) best_k: i8,
	/// R_best − R_0 per draw (return units).
	pub(crate) gain: Vec<f64>,
	/// The best k per draw (before the agreement / dead-band filter).
	pub(crate) draw_best: Vec<i8>,
}

impl SelfRolloutLabel
{
	/// The label's raw decode per bank (decode + δ·best_k on the branched bank, clamped to [0, 1]).
	pub(crate) fn target(&self, delta: f32) -> Vec<f32>
	{
		let mut t = self.decode.clone();
		t[self.bank] = (t[self.bank] + delta * self.best_k as f32).clamp(0.0, 1.0);
		t
	}

	/// The banks the label writes.
	pub(crate) fn banks(&self, write_all: bool) -> Vec<bool>
	{
		(0..self.decode.len()).map(|m| write_all || m == self.bank).collect()
	}

	/// Whether this point produced a label.
	pub(crate) fn is_label(&self) -> bool
	{
		self.best_k != 0
	}
}
