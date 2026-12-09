//! Per-unit rules on WHICH levels of a ladder a neuron may hold (WNN-11 flight-dynamics review).
//!
//! - ALLOWED mask: a quantum may only draw from a subset of the ladder (e.g. only the outer cuts of
//!   a feature whose inner cuts are irrelevant for this layer). Held bits on other levels are
//!   dropped by the projection.
//! - MIRROR centre `c` (sign-symmetric, zero-referenced features): levels `c-1` and `c` are the
//!   innermost cut on each side of zero. A unit that is held at all MUST hold both (the sign is the
//!   most valuable single bit), and further picks come in mirrored pairs `(c-1-d, c+d)`.

#[derive(Clone, Debug)]
pub struct LevelRules
{
	allowed: Vec<Vec<bool>>,
	mirror: Vec<Option<usize>>,
}

impl LevelRules
{
	/// No restriction: every level allowed, no mirror.
	pub fn open(sizes: &[usize]) -> Self
	{
		Self { allowed: sizes.iter().map(|&n| vec![true; n]).collect(), mirror: vec![None; sizes.len()] }
	}

	/// `masks[u]` = the allowed level positions of unit u (None = all).
	pub fn set_masks(&mut self, masks: Vec<Option<Vec<usize>>>) -> Result<(), String>
	{
		check_len(masks.len(), self.allowed.len(), "level masks")?;
		for (u, mask) in masks.into_iter().enumerate()
		{
			if let Some(levels) = mask
			{
				self.allowed[u] = mask_of(u, &levels, self.allowed[u].len())?;
			}
		}
		Ok(())
	}

	/// `centres[u]` = the first level on the positive side of zero (None = not sign-symmetric).
	pub fn set_mirrors(&mut self, centres: Vec<Option<usize>>) -> Result<(), String>
	{
		check_len(centres.len(), self.allowed.len(), "mirror centres")?;
		self.mirror = centres;
		Ok(())
	}

	/// Mirror centres must sit inside the ladder with both innermost levels allowed, and every
	/// quantum must fit the allowed levels (and cover the sign pair on a mirrored unit).
	pub fn validate(&self, quantum: &[u8]) -> Result<(), String>
	{
		for (u, &q) in quantum.iter().enumerate()
		{
			if (q as usize) > self.allowed_count(u)
			{
				return Err(format!("feature map: unit {u} quantum {q} > {} allowed levels", self.allowed_count(u)));
			}
			self.check_mirror(u, q as usize)?;
		}
		Ok(())
	}

	fn check_mirror(&self, u: usize, q: usize) -> Result<(), String>
	{
		let Some(c) = self.mirror[u] else { return Ok(()) };
		let inside = c >= 1 && c < self.allowed[u].len() && self.allowed[u][c - 1] && self.allowed[u][c];
		if !inside || q < 2
		{
			return Err(format!("feature map: unit {u} mirror centre {c} needs both innermost levels allowed and quantum >= 2"));
		}
		Ok(())
	}

	pub fn allowed(&self, unit: usize, level: usize) -> bool
	{
		self.allowed[unit][level]
	}

	pub fn allowed_count(&self, unit: usize) -> usize
	{
		self.allowed[unit].iter().filter(|&&a| a).count()
	}

	pub fn mirror_centre(&self, unit: usize) -> Option<usize>
	{
		self.mirror[unit]
	}

	/// Levels a held unit must include: the sign pair of a mirrored unit, else none.
	pub fn mandatory(&self, unit: usize) -> Vec<usize>
	{
		self.mirror[unit].map_or_else(Vec::new, |c| vec![c - 1, c])
	}
}

fn check_len(got: usize, want: usize, what: &str) -> Result<(), String>
{
	if got != want
	{
		return Err(format!("feature map: {got} {what} for {want} units"));
	}
	Ok(())
}

fn mask_of(u: usize, levels: &[usize], size: usize) -> Result<Vec<bool>, String>
{
	let mut mask = vec![false; size];
	for &l in levels
	{
		*mask.get_mut(l).ok_or_else(|| format!("feature map: unit {u} mask level {l} >= {size}"))? = true;
	}
	Ok(mask)
}
