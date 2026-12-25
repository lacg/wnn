//! CTRL-170 R3: the controller's `ram_core::learn::PerturbEnv` — one student flight
//! (reward_writes.rs StudentFlight: the teacher-free episode, SimpleFlight's reward under THE RETURN
//! RULE) on a fresh clone of the FROZEN controller, its output banks decoded GREEDILY plus the
//! antithetic bank coin (bank_perturb.rs `Coin`, layer DIST_CH_BANK_NOISE), recording each decision's
//! output addresses and signed eligibilities (reward_writes.rs `bank_eligibility`).

use crate::bank_perturb::BankPerturb;
use crate::binary_credit::BinaryCredit;
use crate::controller::WnnController;
use crate::reward_writes::{FlightSink, StudentFlight};
use ram_core::learn::{EpisodeOutcome, PerturbEnv, RewardTrace};

pub(crate) struct BankRewardEnv<'a>
{
	pub(crate) c: &'a WnnController,
	pub(crate) flight: StudentFlight<'a>,
	/// Output units (motors × levels per motor).
	pub(crate) num_out: usize,
	/// The perturbation magnitude δ (raw decode units).
	pub(crate) delta: f32,
	/// The cells a BINARY decision credits (QUAD reads none of it).
	pub(crate) credit: BinaryCredit,
}

impl PerturbEnv for BankRewardEnv<'_>
{
	fn rollout(&self, episode_seed: u64, coin_seed: u64, sign: i8) -> (EpisodeOutcome, RewardTrace)
	{
		let mut cc = self.c.clone();
		cc.set_bank_perturb(Some(BankPerturb::Coin { delta: self.delta, seed: coin_seed, sign })).expect("validated by the trainer");
		let mut tr = RewardTrace::new(self.num_out);
		let out = self.flight.fly(&mut cc, episode_seed, FlightSink::BankTrace(&mut tr, self.credit));
		(out, tr)
	}
}
