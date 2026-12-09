//! WNN-11 quanta-aware GA mutation (design section 5, "Operators"). It replaces the index drift
//! (+-k bit moves that cross feature boundaries) and the uniform width resize when FSN is on.
//!
//! Each neuron is picked with probability `rate` (one Bernoulli draw per neuron, at its own
//! counter coordinate, so the draw count of a neuron never depends on its neighbours). A picked
//! neuron takes ONE move of its kind, drawn uniformly:
//!   Connections: re-level (one held, non-mandatory level moves to a free allowed level of the SAME
//!                unit: the quantum is kept) | swap (a non-anchor unit's group is dropped and a new
//!                unit is taken by the neuron's derived role recipe);
//!   Bits:        deepen (a held unit gains one free allowed level) | add (a new unit at quantum, by
//!                the role recipe) | drop (a non-anchor unit's group goes) | thin (a unit above its
//!                quantum loses one non-mandatory level).
//! A move that has nothing to act on is a no-op. The result is NOT re-projected here: every
//! operator site ends in [`super::QuantaProjection`] (the one repair, width bounds included), so
//! the caller runs mutate -> project, as with every other operator.

use super::allowed_units::AllowedUnits;
use super::draw::Draw;
use super::feature_map::FeatureMap;
use super::neuron_holding::NeuronHolding;
use super::projected_genome::ProjectedGenome;
use super::specialisation::{check_layout, FeatureSpecialisation};
use super::specialist_sampler::SpecialistSampler;

/// Which mutation axis a call serves (the GA's CONNECTIONS or BITS stage).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MutationKind
{
	Connections,
	Bits,
}

pub struct QuantaMutation<'a>
{
	fs: &'a FeatureSpecialisation,
	sampler: SpecialistSampler<'a>,
}

impl<'a> QuantaMutation<'a>
{
	pub fn new(fs: &'a FeatureSpecialisation) -> Self
	{
		Self { fs, sampler: SpecialistSampler::new(fs) }
	}

	/// Mutates a flat genome; `changed` lists the neurons whose connections moved.
	pub fn mutate(&self, widths: &[usize], connections: &[i64], allowed: &[AllowedUnits], kind: MutationKind, rate: f64, draw: &mut impl Draw) -> Result<ProjectedGenome, String>
	{
		check_layout(widths, connections)?;
		let mut out = ProjectedGenome { widths: Vec::with_capacity(widths.len()), connections: Vec::new(), changed: Vec::new() };
		let mut start = 0;
		for (n, &w) in widths.iter().enumerate()
		{
			draw.seek_neuron(n);
			let old = &connections[start..start + w];
			let new = self.mutate_neuron(old, allowed_for(allowed, n)?, kind, rate, draw)?;
			if new.as_slice() != old
			{
				out.changed.push(n);
			}
			out.widths.push(new.len());
			out.connections.extend(new);
			start += w;
		}
		Ok(out)
	}

	/// One neuron: a Bernoulli(rate) pick, then one move of `kind`.
	pub fn mutate_neuron(&self, connections: &[i64], allowed: &AllowedUnits, kind: MutationKind, rate: f64, draw: &mut impl Draw) -> Result<Vec<i64>, String>
	{
		if !draw.bernoulli(rate)
		{
			return Ok(connections.to_vec());
		}
		let mut holding = NeuronHolding::parse(self.map(), connections)?;
		match (kind, draw.below(if kind == MutationKind::Connections { 2 } else { 4 }))
		{
			(MutationKind::Connections, 0) => self.relevel(&mut holding, draw),
			(MutationKind::Connections, _) => self.swap(&mut holding, allowed, draw),
			(MutationKind::Bits, 0) => self.deepen(&mut holding, allowed, draw),
			(MutationKind::Bits, 1) => self.add(&mut holding, allowed, draw),
			(MutationKind::Bits, 2) =>
			{
				self.drop_unit(&mut holding, draw);
			}
			(MutationKind::Bits, _) => self.thin(&mut holding, draw),
		}
		Ok(holding.bits().to_vec())
	}

	fn map(&self) -> &FeatureMap
	{
		self.fs.map()
	}

	/// One held, non-mandatory level moves to a free allowed level of the same unit.
	fn relevel(&self, holding: &mut NeuronHolding, draw: &mut impl Draw)
	{
		let movable: Vec<usize> = (0..holding.width()).filter(|&i| self.movable(holding, i)).collect();
		if movable.is_empty()
		{
			return;
		}
		let at = movable[draw.below(movable.len())];
		let u = self.map().unit_of(holding.bits()[at]).expect("parsed bits are mapped");
		self.sampler.take_levels(holding, u, 1, draw);
		holding.remove_at(at);
	}

	/// Bit `i` is not a mandatory level and its unit has a free allowed level to move to.
	fn movable(&self, holding: &NeuronHolding, i: usize) -> bool
	{
		let b = holding.bits()[i];
		let u = self.map().unit_of(b).expect("parsed bits are mapped");
		!self.map().levels().mandatory(u).contains(&self.map().level_of(b)) && holding.count(self.map(), u) < self.map().allowed_levels(u)
	}

	/// A non-anchor unit's group goes; one new unit comes by the derived role recipe.
	fn swap(&self, holding: &mut NeuronHolding, allowed: &AllowedUnits, draw: &mut impl Draw)
	{
		let Some(role) = self.fs.derive_role(holding) else { return };
		if !self.drop_unit(holding, draw)
		{
			return;
		}
		if let Some(u) = self.sampler.next_unit(holding, role, allowed, draw)
		{
			self.sampler.take_unit(holding, u, draw);
		}
	}

	/// A held unit with a free allowed level gains one.
	fn deepen(&self, holding: &mut NeuronHolding, allowed: &AllowedUnits, draw: &mut impl Draw)
	{
		let cross_room = holding.cross_bits(self.map(), allowed) < allowed.cross_budget_bits();
		let cands: Vec<usize> = holding
			.units(self.map())
			.into_iter()
			.filter(|&(u, c)| c < self.map().allowed_levels(u) && (allowed.is_home(u) || cross_room))
			.map(|(u, _)| u)
			.collect();
		if !cands.is_empty()
		{
			let u = cands[draw.below(cands.len())];
			self.sampler.take_levels(holding, u, 1, draw);
		}
	}

	/// One new unit at quantum, by the derived role recipe (a drawn role for an empty neuron).
	fn add(&self, holding: &mut NeuronHolding, allowed: &AllowedUnits, draw: &mut impl Draw)
	{
		let role = self.fs.derive_role(holding).unwrap_or_else(|| self.sampler.draw_role(draw));
		if let Some(u) = self.sampler.next_unit(holding, role, allowed, draw)
		{
			self.sampler.take_unit(holding, u, draw);
		}
	}

	/// A non-anchor unit's group goes (true when one went).
	fn drop_unit(&self, holding: &mut NeuronHolding, draw: &mut impl Draw) -> bool
	{
		let anchor = holding.anchor(self.map());
		let cands: Vec<usize> = holding.units(self.map()).into_iter().map(|(u, _)| u).filter(|&u| Some(u) != anchor).collect();
		if cands.is_empty()
		{
			return false;
		}
		holding.drop_group(self.map(), cands[draw.below(cands.len())]);
		true
	}

	/// A unit above its quantum loses one non-mandatory level.
	fn thin(&self, holding: &mut NeuronHolding, draw: &mut impl Draw)
	{
		let map = self.map();
		let spare: Vec<usize> = (0..holding.width())
			.filter(|&i| {
				let b = holding.bits()[i];
				let u = map.unit_of(b).expect("parsed bits are mapped");
				holding.count(map, u) > map.quantum(u) && !map.levels().mandatory(u).contains(&map.level_of(b))
			})
			.collect();
		if !spare.is_empty()
		{
			holding.remove_at(spare[draw.below(spare.len())]);
		}
	}
}

/// One shared `allowed` entry, or one per neuron.
fn allowed_for(allowed: &[AllowedUnits], n: usize) -> Result<&AllowedUnits, String>
{
	match allowed.len()
	{
		0 => Err("fsn mutate: no allowed-units entry".into()),
		1 => Ok(&allowed[0]),
		_ => allowed.get(n).ok_or_else(|| format!("fsn mutate: no allowed-units entry for neuron {n}")),
	}
}
