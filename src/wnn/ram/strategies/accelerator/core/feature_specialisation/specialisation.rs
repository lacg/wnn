//! The validated FSN bundle (map + correlation + spec) and the read-only views of a neuron.

use super::allowed_units::AllowedUnits;
use super::correlation_table::CorrelationTable;
use super::feature_map::FeatureMap;
use super::neuron_holding::NeuronHolding;
use super::neuron_role::NeuronRole;
use super::specialisation_spec::SpecialisationSpec;

#[derive(Clone, Debug)]
pub struct FeatureSpecialisation
{
	map: FeatureMap,
	corr: CorrelationTable,
	spec: SpecialisationSpec,
}

impl FeatureSpecialisation
{
	pub fn new(map: FeatureMap, corr: CorrelationTable, spec: SpecialisationSpec) -> Result<Self, String>
	{
		if corr.num_units() != map.num_units()
		{
			return Err(format!("fsn: correlation table is {0}x{0}, map has {1} units", corr.num_units(), map.num_units()));
		}
		spec.validate(map.max_step_bits())?;
		Ok(Self { map, corr, spec })
	}

	pub fn map(&self) -> &FeatureMap
	{
		&self.map
	}

	pub fn corr(&self) -> &CorrelationTable
	{
		&self.corr
	}

	pub fn spec(&self) -> &SpecialisationSpec
	{
		&self.spec
	}

	pub fn min_bits(&self) -> usize
	{
		self.spec.min_bits as usize
	}

	pub fn max_bits(&self) -> usize
	{
		self.spec.max_bits as usize
	}

	/// `allowed` must cover the map and leave a specialist enough home bits to reach `min_bits`.
	pub fn check_allowed(&self, allowed: &AllowedUnits) -> Result<(), String>
	{
		if allowed.num_units() != self.map.num_units()
		{
			return Err(format!("fsn: allowed covers {} units, map has {}", allowed.num_units(), self.map.num_units()));
		}
		let home_bits: usize = allowed.home_units().map(|u| self.map.allowed_levels(u)).sum();
		if home_bits < self.min_bits()
		{
			return Err(format!("fsn: home units hold {home_bits} bits < min_bits {}", self.min_bits()));
		}
		Ok(())
	}

	/// Specialist iff every held unit has C >= floor to the anchor (the unit with the most bits) or
	/// travels in the anchor's co-occur group.
	/// None for an empty neuron.
	pub fn derive_role(&self, holding: &NeuronHolding) -> Option<NeuronRole>
	{
		let anchor = holding.anchor(&self.map)?;
		let floor = self.spec.corr_floor as f64;
		let coherent = holding.units(&self.map).iter().all(|&(u, _)| self.map.groups().same_group(anchor, u) || self.corr.get(anchor, u) >= floor);
		Some(if coherent { NeuronRole::Specialist } else { NeuronRole::Generalist })
	}

	/// The invariant the projection restores: canonical bits (no pads, no repeats), only allowed
	/// levels, every held unit at its quantum with its mandatory (sign) levels, co-occur groups
	/// complete, width in [min, max], and the cross budget respected.
	pub fn satisfied(&self, connections: &[i64], holding: &NeuronHolding, allowed: &AllowedUnits) -> bool
	{
		holding.bits() == connections
			&& (self.min_bits()..=self.max_bits()).contains(&holding.width())
			&& holding.units(&self.map).iter().all(|&(u, _)| self.unit_ok(holding, u))
			&& holding.cross_bits(&self.map, allowed) <= allowed.cross_budget_bits()
	}

	/// One held unit: allowed levels only, quantum reached, sign pair held, group complete.
	fn unit_ok(&self, holding: &NeuronHolding, u: usize) -> bool
	{
		let held = holding.held_levels(&self.map, u);
		held.iter().all(|&l| self.map.levels().allowed(u, l))
			&& held.len() >= self.map.quantum(u)
			&& self.map.levels().mandatory(u).iter().all(|l| held.contains(l))
			&& self.map.groups().members(u).iter().all(|&m| holding.count(&self.map, m) > 0)
	}

	/// Bits still needed for `u` to be at its quantum with its mandatory levels.
	pub(super) fn deficit(&self, holding: &NeuronHolding, u: usize) -> usize
	{
		let held = holding.held_levels(&self.map, u);
		let missing = self.map.levels().mandatory(u).iter().filter(|l| !held.contains(l)).count();
		missing + self.map.quantum(u).saturating_sub(held.len() + missing)
	}

	/// Share of non-empty neurons whose DERIVED role is specialist (reported, never enforced).
	pub fn realised_specialist_share(&self, widths: &[usize], connections: &[i64]) -> Result<f64, String>
	{
		let roles = self.map_neurons(widths, connections, |h| self.derive_role(h))?;
		let roles: Vec<NeuronRole> = roles.into_iter().flatten().collect();
		let specialists = roles.iter().filter(|&&r| r == NeuronRole::Specialist).count();
		Ok(if roles.is_empty() { 0.0 } else { specialists as f64 / roles.len() as f64 })
	}

	/// Per neuron `sum_u log2(c_u + 1)`: the log2 bound on addresses a neuron can reach when every
	/// unit is a thermometer / one-hot block (design section 7).
	pub fn reachable_bits(&self, widths: &[usize], connections: &[i64]) -> Result<Vec<f64>, String>
	{
		self.map_neurons(widths, connections, |h| h.units(&self.map).iter().map(|&(_, c)| ((c + 1) as f64).log2()).sum())
	}

	fn map_neurons<T>(&self, widths: &[usize], connections: &[i64], f: impl Fn(&NeuronHolding) -> T) -> Result<Vec<T>, String>
	{
		check_layout(widths, connections)?;
		let mut start = 0;
		let mut out = Vec::with_capacity(widths.len());
		for &w in widths
		{
			out.push(f(&NeuronHolding::parse(&self.map, &connections[start..start + w])?));
			start += w;
		}
		Ok(out)
	}
}

/// `connections` must be exactly the concatenation of `widths`.
pub(super) fn check_layout(widths: &[usize], connections: &[i64]) -> Result<(), String>
{
	let total: usize = widths.iter().sum();
	if total != connections.len()
	{
		return Err(format!("fsn: {} connections for {total} bits", connections.len()));
	}
	Ok(())
}
