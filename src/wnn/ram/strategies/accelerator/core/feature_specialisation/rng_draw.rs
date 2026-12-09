//! [`Draw`] over a sequential `rand::Rng` stream (the IDS operators' RNG).

use super::draw::Draw;
use rand::Rng;

pub struct RngDraw<'a, R: Rng>
{
	rng: &'a mut R,
}

impl<'a, R: Rng> RngDraw<'a, R>
{
	pub fn new(rng: &'a mut R) -> Self
	{
		Self { rng }
	}
}

impl<R: Rng> Draw for RngDraw<'_, R>
{
	fn below(&mut self, n: usize) -> usize
	{
		if n == 0
		{
			return 0;
		}
		self.rng.gen_range(0..n)
	}
}
