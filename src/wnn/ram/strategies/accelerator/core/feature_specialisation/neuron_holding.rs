//! One neuron's connections as the units it holds (mapped, distinct, in the neuron's own order).
//!
//! The order is preserved on purpose: bit position IS address semantics, so a repair keeps the
//! surviving bits where they were relative to each other and appends new bits at the end.

use super::allowed_units::AllowedUnits;
use super::feature_map::FeatureMap;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NeuronHolding
{
	bits: Vec<i64>,
}

impl NeuronHolding
{
	/// Drops leading/interior `-1` pads and repeated bits (first kept); refuses an unmapped bit.
	pub fn parse(map: &FeatureMap, connections: &[i64]) -> Result<Self, String>
	{
		let mut bits: Vec<i64> = Vec::with_capacity(connections.len());
		for &c in connections.iter().filter(|&&c| c >= 0)
		{
			map.unit_of(c).ok_or_else(|| format!("fsn: connection {c} is in no feature unit"))?;
			if !bits.contains(&c)
			{
				bits.push(c);
			}
		}
		Ok(Self { bits })
	}

	pub fn bits(&self) -> &[i64]
	{
		&self.bits
	}

	pub fn width(&self) -> usize
	{
		self.bits.len()
	}

	/// (unit, bits held) in order of first appearance.
	pub fn units(&self, map: &FeatureMap) -> Vec<(usize, usize)>
	{
		let mut out: Vec<(usize, usize)> = Vec::new();
		for u in self.bits.iter().filter_map(|&b| map.unit_of(b))
		{
			match out.iter_mut().find(|(v, _)| *v == u)
			{
				Some(entry) => entry.1 += 1,
				None => out.push((u, 1)),
			}
		}
		out
	}

	pub fn count(&self, map: &FeatureMap, unit: usize) -> usize
	{
		self.bits.iter().filter(|&&b| map.unit_of(b) == Some(unit)).count()
	}

	/// Level positions of `unit` this neuron holds.
	pub fn held_levels(&self, map: &FeatureMap, unit: usize) -> Vec<usize>
	{
		self.bits.iter().filter(|&&b| map.unit_of(b) == Some(unit)).map(|&b| map.level_of(b)).collect()
	}

	/// Bits held on units outside `allowed`'s home.
	pub fn cross_bits(&self, map: &FeatureMap, allowed: &AllowedUnits) -> usize
	{
		self.bits.iter().filter(|&&b| map.unit_of(b).is_some_and(|u| !allowed.is_home(u))).count()
	}

	/// The unit holding the most bits (ties: the first to appear).
	pub fn anchor(&self, map: &FeatureMap) -> Option<usize>
	{
		let units = self.units(map);
		let best = units.iter().map(|&(_, c)| c).max()?;
		units.iter().find(|&&(_, c)| c == best).map(|&(u, _)| u)
	}

	pub fn append(&mut self, bits: &[i64])
	{
		self.bits.extend_from_slice(bits);
	}

	pub fn drop_unit(&mut self, map: &FeatureMap, unit: usize)
	{
		self.bits.retain(|&b| map.unit_of(b) != Some(unit));
	}

	/// Drops `unit` together with its whole co-occur group.
	pub fn drop_group(&mut self, map: &FeatureMap, unit: usize)
	{
		map.groups().members(unit).into_iter().for_each(|m| self.drop_unit(map, m));
	}

	/// Drops the held bits whose level the unit's rules do not allow.
	pub fn drop_disallowed_levels(&mut self, map: &FeatureMap)
	{
		self.bits.retain(|&b| map.unit_of(b).is_some_and(|u| map.levels().allowed(u, map.level_of(b))));
	}

	pub fn remove_at(&mut self, index: usize)
	{
		self.bits.remove(index);
	}
}
