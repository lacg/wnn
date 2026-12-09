//! How recorded rows are discretised for the dependence measures.

#[derive(Clone, Debug)]
pub struct DependenceSpec
{
	/// Per feature, its thermometer cuts (the run's address function: bit k = value >= cut k).
	pub cuts: Vec<Vec<f32>>,
	/// Per unit, the features it merges (e.g. a source row and its outer twin = one scalar). Every
	/// feature in at most one unit; the unit's code is the joint code of its features.
	pub units: Vec<Vec<usize>>,
	/// Equal-frequency bins of each label column (>= 2).
	pub label_bins: usize,
}

impl DependenceSpec
{
	pub fn validate(&self, n_feats: usize) -> Result<(), String>
	{
		if self.cuts.len() != n_feats
		{
			return Err(format!("dependence spec: {} cut lists for {n_feats} features", self.cuts.len()));
		}
		if self.label_bins < 2 || self.units.is_empty()
		{
			return Err("dependence spec: need label_bins >= 2 and >= 1 unit".into());
		}
		let mut seen = vec![false; n_feats];
		for (u, feats) in self.units.iter().enumerate()
		{
			check_unit(u, feats, &mut seen)?;
		}
		Ok(())
	}
}

fn check_unit(u: usize, feats: &[usize], seen: &mut [bool]) -> Result<(), String>
{
	if feats.is_empty()
	{
		return Err(format!("dependence spec: unit {u} has no feature"));
	}
	for &f in feats
	{
		let slot = seen.get_mut(f).ok_or_else(|| format!("dependence spec: unit {u} feature {f} out of range"))?;
		if std::mem::replace(slot, true)
		{
			return Err(format!("dependence spec: feature {f} is in two units"));
		}
	}
	Ok(())
}
