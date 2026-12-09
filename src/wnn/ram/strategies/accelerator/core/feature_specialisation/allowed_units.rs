//! Which units a neuron may hold: the receptive-field constraint as FSN's input.
//!
//! With RF off every unit is HOME and there is no cross budget. With RF on, HOME is the neuron's
//! family (controller output bank family / IDS held family) and the units outside it may hold at
//! most `cross_budget_bits` bits in total (the RF cross budget, counted in bits). Specialists anchor
//! and grow inside HOME only; generalists may spend the cross budget.

#[derive(Clone, Debug)]
pub struct AllowedUnits
{
	home: Vec<bool>,
	cross_budget_bits: usize,
}

impl AllowedUnits
{
	/// RF off: every unit is home.
	pub fn all(num_units: usize) -> Self
	{
		Self { home: vec![true; num_units], cross_budget_bits: 0 }
	}

	/// RF on: `home_units` is the family, `cross_budget_bits` the out-of-family allowance.
	pub fn family(num_units: usize, home_units: &[usize], cross_budget_bits: usize) -> Result<Self, String>
	{
		let mut home = vec![false; num_units];
		for &u in home_units
		{
			*home.get_mut(u).ok_or_else(|| format!("allowed units: unit {u} >= {num_units}"))? = true;
		}
		Ok(Self { home, cross_budget_bits })
	}

	pub fn num_units(&self) -> usize
	{
		self.home.len()
	}

	pub fn is_home(&self, unit: usize) -> bool
	{
		self.home[unit]
	}

	pub fn cross_budget_bits(&self) -> usize
	{
		self.cross_budget_bits
	}

	pub fn home_units(&self) -> impl Iterator<Item = usize> + '_
	{
		(0..self.home.len()).filter(|&u| self.home[u])
	}
}
