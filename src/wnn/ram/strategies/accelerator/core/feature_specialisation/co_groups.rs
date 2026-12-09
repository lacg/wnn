//! Must-co-occur unit groups: a neuron holding any member of a group holds every member, each at
//! its quantum (e.g. the two components of one vector quantity whose magnitude is what matters).
//! The sampler takes and the projection completes or drops a group as one step.

#[derive(Clone, Debug)]
pub struct CoGroups
{
	group_of: Vec<Option<usize>>,
	groups: Vec<Vec<usize>>,
}

impl CoGroups
{
	pub fn none(num_units: usize) -> Self
	{
		Self { group_of: vec![None; num_units], groups: Vec::new() }
	}

	/// Disjoint groups of at least two distinct units each.
	pub fn new(num_units: usize, groups: Vec<Vec<usize>>) -> Result<Self, String>
	{
		let mut group_of = vec![None; num_units];
		for (g, members) in groups.iter().enumerate()
		{
			if members.len() < 2
			{
				return Err(format!("feature map: co-occur group {g} needs >= 2 units"));
			}
			for &u in members
			{
				let slot = group_of.get_mut(u).ok_or_else(|| format!("feature map: co-occur unit {u} >= {num_units}"))?;
				if slot.replace(g).is_some()
				{
					return Err(format!("feature map: unit {u} is in two co-occur groups (or twice in one)"));
				}
			}
		}
		Ok(Self { group_of, groups })
	}

	/// The units that travel with `unit` (itself included, in group order).
	pub fn members(&self, unit: usize) -> Vec<usize>
	{
		self.group_of[unit].map_or_else(|| vec![unit], |g| self.groups[g].clone())
	}

	pub fn same_group(&self, a: usize, b: usize) -> bool
	{
		a == b || (self.group_of[a].is_some() && self.group_of[a] == self.group_of[b])
	}
}
