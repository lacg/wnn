//! CTRL-170 (ABI 103): an additive perturbation of the output BANKS' raw decode — the one hook both
//! teacher-free CTRL-170 trainers fly (docs/ctrl170_teacher_free_design.md):
//!
//!   * `Coin` — arm R3 (Rank 2, perturbation writes): at EVERY decision, every bank b gets
//!     + sign · s_b · δ, s_b = ±1 a counter-RNG coin u = uniform(seed, step, 0, DIST_CH_BANK_NOISE, b)
//!     (s = +1 iff u < ½), step = the controller's decode_step (the physical step index, as the arm-R
//!     exploration coin). The antithetic twin flies the same seed with sign −1.
//!   * `Hold` — route 1 (Rank 1, rollout policy improvement): ONE bank held at + offset for the
//!     decisions whose decode_step lies in [from, until) (a branch of the self-rollout), 0 otherwise.
//!
//! The offset is in RAW decode units (the bank's [0, 1] decode span, before the CTBR spec decode or
//! the delta law), and the perturbed decode is clamped to [0, 1] like every decode. Set ONLY on a
//! trainer's own rollout clones (WnnController::set_bank_perturb), never on a scorer or Metal path; a
//! controller with None decodes bit for bit as before (ctrl170_flag_off_pins.rs).

/// counter_rng layer of the R3 bank coin (the controller.rs DIST_CH_* table: 12 TW tail, 13 the
/// arm-R exploration coin; never renumber).
pub(crate) const DIST_CH_BANK_NOISE: u64 = 14;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum BankPerturb
{
	/// R3: every bank, every decision: + sign · s · delta.
	Coin
	{
		delta: f32,
		seed: u64,
		sign: i8,
	},
	/// Route 1: bank `bank` + `offset` while from <= decode_step < until.
	Hold
	{
		bank: usize,
		offset: f32,
		from: u32,
		until: u32,
	},
}

impl BankPerturb
{
	/// The R3 coin of bank `bank` at decode step `step`: ±1.
	#[inline]
	pub(crate) fn coin(seed: u64, step: u32, bank: usize) -> i8
	{
		if ram_core::counter_rng::uniform(seed, step as u64, 0, DIST_CH_BANK_NOISE, bank as u64, 0) < 0.5 { 1 } else { -1 }
	}

	/// The signed direction (±1, 0 = none) this perturbation pushes bank `bank` at decode step `step`.
	#[inline]
	pub(crate) fn direction(&self, bank: usize, step: u32) -> i8
	{
		match *self
		{
			BankPerturb::Coin { seed, sign, .. } => sign * Self::coin(seed, step, bank),
			BankPerturb::Hold { bank: b, offset, from, until } =>
			{
				if b == bank && step >= from && step < until && offset != 0.0 { offset.signum() as i8 } else { 0 }
			}
		}
	}

	/// The raw-decode offset of bank `bank` at decode step `step`.
	#[inline]
	pub(crate) fn offset(&self, bank: usize, step: u32) -> f32
	{
		match *self
		{
			BankPerturb::Coin { delta, .. } => delta * self.direction(bank, step) as f32,
			BankPerturb::Hold { offset, .. } => offset * self.direction(bank, step).abs() as f32,
		}
	}

	/// Refuse a perturbation off its range: |δ| or |offset| in (0, 0.5], sign ±1, a bank < `banks`.
	pub(crate) fn validate(&self, banks: usize) -> Result<(), String>
	{
		match *self
		{
			BankPerturb::Coin { delta, sign, .. } =>
			{
				if !(delta.is_finite() && delta > 0.0 && delta <= 0.5) || (sign != 1 && sign != -1)
				{
					return Err(format!("bank perturbation: delta {delta} must be in (0, 0.5] and sign ±1 (got {sign})"));
				}
			}
			BankPerturb::Hold { bank, offset, from, until } =>
			{
				if bank >= banks || !(offset.is_finite() && offset.abs() <= 0.5) || until < from
				{
					return Err(format!("bank hold: bank {bank} (< {banks}), |offset| {offset} <= 0.5, [{from}, {until})"));
				}
			}
		}
		Ok(())
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	#[test]
	fn coin_is_antithetic_and_balanced()
	{
		let p = BankPerturb::Coin { delta: 0.0625, seed: 7, sign: 1 };
		let q = BankPerturb::Coin { delta: 0.0625, seed: 7, sign: -1 };
		let mut up = 0;
		for step in 0..4000u32
		{
			for b in 0..4
			{
				assert_eq!(p.offset(b, step), -q.offset(b, step));
				assert_eq!(p.offset(b, step).abs(), 0.0625);
				up += (p.direction(b, step) > 0) as i32;
			}
		}
		assert!((up - 8000).abs() < 300, "coin unbalanced: {up} of 16000 up");
	}

	#[test]
	fn hold_window_and_bank()
	{
		let h = BankPerturb::Hold { bank: 2, offset: -0.05, from: 10, until: 15 };
		assert_eq!(h.offset(2, 9), 0.0);
		assert_eq!(h.offset(2, 10), -0.05);
		assert_eq!(h.offset(2, 14), -0.05);
		assert_eq!(h.offset(2, 15), 0.0);
		assert_eq!(h.offset(1, 12), 0.0);
		assert_eq!(h.direction(2, 12), -1);
		assert!(BankPerturb::Hold { bank: 4, offset: 0.1, from: 0, until: 1 }.validate(4).is_err());
		assert!(BankPerturb::Coin { delta: 0.0, seed: 0, sign: 1 }.validate(4).is_err());
		assert!(BankPerturb::Coin { delta: 0.1, seed: 0, sign: 0 }.validate(4).is_err());
	}
}
