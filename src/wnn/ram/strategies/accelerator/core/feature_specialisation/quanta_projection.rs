//! THE idempotent FSN repair, applied to the output of every genome operator (the
//! `ReceptiveFields::project` pattern). Per neuron, unless it is already satisfied (then it draws
//! nothing and is returned as is):
//!   0. pads (`-1`), repeated bits and bits on disallowed levels are dropped;
//!   1. cross units over the RF cross budget are dropped with their group, the least-held first;
//!   2. each unit below its quantum (or missing its sign pair) is topped up if the cap and budget
//!      allow, else dropped with its group;
//!   3. an incomplete co-occur group is completed if the cap and budget allow, else dropped;
//!   4. a neuron above `max_bits` loses whole groups, the least-held first; a lone group is shallowed
//!      level by level (never below a quantum, never a sign level);
//!   5. a neuron below `min_bits` grows by its own DERIVED role recipe (a drawn one when empty).
//! Surviving bits keep their relative order and new bits are appended, so a repair disturbs the
//! address semantics as little as possible. After one pass the neuron is satisfied, so a second
//! pass changes nothing.

use super::allowed_units::AllowedUnits;
use super::draw::Draw;
use super::feature_map::FeatureMap;
use super::neuron_holding::NeuronHolding;
use super::projected_genome::ProjectedGenome;
use super::specialisation::{check_layout, FeatureSpecialisation};
use super::specialist_sampler::SpecialistSampler;

pub struct QuantaProjection<'a>
{
	fs: &'a FeatureSpecialisation,
	sampler: SpecialistSampler<'a>,
}

impl<'a> QuantaProjection<'a>
{
	pub fn new(fs: &'a FeatureSpecialisation) -> Self
	{
		Self { fs, sampler: SpecialistSampler::new(fs) }
	}

	/// Re-project a flat genome. `allowed` is one entry per neuron, or one shared entry.
	/// `draw.seek_neuron(n)` is called before neuron n, so a counter draw is order-free.
	pub fn project(&self, widths: &[usize], connections: &[i64], allowed: &[AllowedUnits], draw: &mut impl Draw) -> Result<ProjectedGenome, String>
	{
		check_layout(widths, connections)?;
		check_allowed_len(allowed, widths.len())?;
		allowed.iter().try_for_each(|a| self.fs.check_allowed(a))?;
		let mut out = ProjectedGenome { widths: Vec::with_capacity(widths.len()), connections: Vec::new(), changed: Vec::new() };
		let mut start = 0;
		for (n, &w) in widths.iter().enumerate()
		{
			draw.seek_neuron(n);
			let old = &connections[start..start + w];
			let new = self.project_neuron(old, &allowed[n.min(allowed.len() - 1)], draw)?;
			push_neuron(&mut out, n, old, new);
			start += w;
		}
		Ok(out)
	}

	/// One neuron; returns its repaired connections (identical when already satisfied).
	pub fn project_neuron(&self, connections: &[i64], allowed: &AllowedUnits, draw: &mut impl Draw) -> Result<Vec<i64>, String>
	{
		let mut holding = NeuronHolding::parse(self.map(), connections)?;
		if self.fs.satisfied(connections, &holding, allowed)
		{
			return Ok(connections.to_vec());
		}
		holding.drop_disallowed_levels(self.map());
		self.enforce_cross_budget(&mut holding, allowed);
		self.enforce_quanta(&mut holding, allowed, draw);
		self.enforce_groups(&mut holding, allowed, draw);
		self.enforce_cap(&mut holding);
		self.enforce_floor(&mut holding, allowed, draw);
		Ok(holding.bits().to_vec())
	}

	fn map(&self) -> &FeatureMap
	{
		self.fs.map()
	}

	fn enforce_cross_budget(&self, holding: &mut NeuronHolding, allowed: &AllowedUnits)
	{
		while holding.cross_bits(self.map(), allowed) > allowed.cross_budget_bits()
		{
			let cross: Vec<(usize, usize)> = holding.units(self.map()).into_iter().filter(|&(u, _)| !allowed.is_home(u)).collect();
			let Some(u) = least_held(&cross) else { break };
			holding.drop_group(self.map(), u);
		}
	}

	/// Units below quantum or missing their sign pair: top up when the cap and budget allow, else
	/// drop the unit's group.
	fn enforce_quanta(&self, holding: &mut NeuronHolding, allowed: &AllowedUnits, draw: &mut impl Draw)
	{
		for (u, _) in holding.units(self.map())
		{
			let deficit = self.fs.deficit(holding, u);
			if deficit == 0 || holding.count(self.map(), u) == 0
			{
				continue;
			}
			match self.can_add(holding, &[(u, deficit)], allowed)
			{
				true => self.sampler.take_levels(holding, u, deficit, draw),
				false => holding.drop_group(self.map(), u),
			}
		}
	}

	/// A held unit whose co-occur partners are missing: add them at quantum, else drop the group.
	fn enforce_groups(&self, holding: &mut NeuronHolding, allowed: &AllowedUnits, draw: &mut impl Draw)
	{
		for (u, _) in holding.units(self.map())
		{
			let missing: Vec<(usize, usize)> = self.missing_partners(holding, u);
			if missing.is_empty() || holding.count(self.map(), u) == 0
			{
				continue;
			}
			match self.can_add(holding, &missing, allowed)
			{
				true => self.sampler.take_unit(holding, u, draw),
				false => holding.drop_group(self.map(), u),
			}
		}
	}

	fn missing_partners(&self, holding: &NeuronHolding, u: usize) -> Vec<(usize, usize)>
	{
		let members = self.map().groups().members(u);
		members.into_iter().filter(|&m| holding.count(self.map(), m) == 0).map(|m| (m, self.map().quantum(m))).collect()
	}

	/// (unit, bits) additions fit under the cap, and their out-of-home bits under the budget.
	fn can_add(&self, holding: &NeuronHolding, adds: &[(usize, usize)], allowed: &AllowedUnits) -> bool
	{
		let total: usize = adds.iter().map(|&(_, b)| b).sum();
		let cross: usize = adds.iter().filter(|&&(u, _)| !allowed.is_home(u)).map(|&(_, b)| b).sum();
		let budget_ok = cross == 0 || holding.cross_bits(self.map(), allowed) + cross <= allowed.cross_budget_bits();
		holding.width() + total <= self.fs.max_bits() && budget_ok
	}

	/// Above the cap: drop whole groups, the least-held first; a lone group is shallowed.
	fn enforce_cap(&self, holding: &mut NeuronHolding)
	{
		while holding.width() > self.fs.max_bits()
		{
			let units = holding.units(self.map());
			let lone = units.iter().all(|&(u, _)| self.map().groups().same_group(units[0].0, u));
			match lone
			{
				true => self.shallow_one(holding),
				false => holding.drop_group(self.map(), least_held(&units).expect("non-empty")),
			}
		}
	}

	/// Removes the last bit whose unit is above its quantum and whose level is not mandatory.
	/// Always exists: the group's quanta (the step) fit under max_bits by spec validation.
	fn shallow_one(&self, holding: &mut NeuronHolding)
	{
		let map = self.map();
		let spare = |b: i64| map.unit_of(b).is_some_and(|u| holding.count(map, u) > map.quantum(u) && !map.levels().mandatory(u).contains(&map.level_of(b)));
		let at = holding.bits().iter().rposition(|&b| spare(b)).expect("a group within the step fits the cap");
		holding.remove_at(at);
	}

	/// Below the floor: grow by the derived role (a drawn role for an emptied neuron).
	fn enforce_floor(&self, holding: &mut NeuronHolding, allowed: &AllowedUnits, draw: &mut impl Draw)
	{
		if holding.width() >= self.fs.min_bits()
		{
			return;
		}
		if holding.width() == 0
		{
			let role = self.sampler.draw_role(draw);
			*holding = NeuronHolding::parse(self.map(), &self.sampler.fresh_with_role(role, allowed, draw)).expect("sampler draws mapped bits");
			return;
		}
		let role = self.fs.derive_role(holding).expect("non-empty neuron has a role");
		self.sampler.grow(holding, role, allowed, draw);
	}
}

/// The unit with the fewest held bits (ties: the LAST to appear, so the anchor side survives).
fn least_held(units: &[(usize, usize)]) -> Option<usize>
{
	let fewest = units.iter().map(|&(_, c)| c).min()?;
	units.iter().rev().find(|&&(_, c)| c == fewest).map(|&(u, _)| u)
}

fn check_allowed_len(allowed: &[AllowedUnits], num_neurons: usize) -> Result<(), String>
{
	if allowed.len() == 1 || allowed.len() == num_neurons
	{
		return Ok(());
	}
	Err(format!("fsn: {} allowed entries for {num_neurons} neurons (need 1 or one per neuron)", allowed.len()))
}

fn push_neuron(out: &mut ProjectedGenome, n: usize, old: &[i64], new: Vec<i64>)
{
	if new.as_slice() != old
	{
		out.changed.push(n);
	}
	out.widths.push(new.len());
	out.connections.extend(new);
}
