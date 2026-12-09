//! Encoded bit -> feature unit map, with per-unit quantum, anchor prior and level/group rules.
//!
//! A unit is ONE measured feature: its bits listed in THRESHOLD order (low to high). The bits may
//! come from several encoded blocks: an outer twin is the same scalar as its source, so source and
//! twin are one merged ladder (x bits on it reach x+1 patterns, not a product). Bits outside every
//! unit (the controller's forced state prefix, a pad) are not in the map: the sampler never draws
//! them and the projection refuses them. Optional rules (all domain-blind data): allowed-level
//! masks and sign-symmetric mirror centres ([`LevelRules`]) and must-co-occur groups ([`CoGroups`]).

use super::co_groups::CoGroups;
use super::level_rules::LevelRules;

/// Marker for an encoded bit that belongs to no unit.
const NO_UNIT: u32 = u32::MAX;

#[derive(Clone, Debug)]
pub struct FeatureMap
{
	unit_of_bit: Vec<u32>,
	level_of_bit: Vec<u32>,
	unit_bits: Vec<Vec<i64>>,
	quantum: Vec<u8>,
	weight: Vec<f64>,
	levels: LevelRules,
	groups: CoGroups,
}

impl FeatureMap
{
	/// `unit_bits[u]` = the bits of unit u in level order; `quantum[u]` in [1, |unit|];
	/// `weight[u]` >= 0 is the anchor prior (None = the unit's share of the encoded bits);
	/// `input_bits` = the encoded input width: every unit bit must lie in [0, input_bits).
	pub fn new(unit_bits: Vec<Vec<i64>>, quantum: Vec<u8>, weight: Option<Vec<f32>>, input_bits: usize) -> Result<Self, String>
	{
		let weight = weight.unwrap_or_else(|| unit_bits.iter().map(|b| b.len() as f32).collect());
		check_lengths(&unit_bits, &quantum, &weight)?;
		check_quanta(&unit_bits, &quantum)?;
		check_weights(&weight)?;
		let (unit_of_bit, level_of_bit) = index_bits(&unit_bits, input_bits)?;
		let weight = weight.into_iter().map(f64::from).collect();
		let levels = LevelRules::open(&unit_bits.iter().map(Vec::len).collect::<Vec<_>>());
		let groups = CoGroups::none(unit_bits.len());
		Ok(Self { unit_of_bit, level_of_bit, unit_bits, quantum, weight, levels, groups })
	}

	/// Restrict each unit's quanta to a subset of its levels (None = all levels).
	pub fn with_level_masks(mut self, masks: Vec<Option<Vec<usize>>>) -> Result<Self, String>
	{
		self.levels.set_masks(masks)?;
		self.levels.validate(&self.quantum)?;
		Ok(self)
	}

	/// Sign-symmetric units: `centres[u]` = first level above zero (None = not symmetric).
	pub fn with_mirror_centres(mut self, centres: Vec<Option<usize>>) -> Result<Self, String>
	{
		self.levels.set_mirrors(centres)?;
		self.levels.validate(&self.quantum)?;
		Ok(self)
	}

	/// Must-co-occur groups (disjoint, >= 2 units each).
	pub fn with_co_groups(mut self, groups: Vec<Vec<usize>>) -> Result<Self, String>
	{
		self.groups = CoGroups::new(self.num_units(), groups)?;
		Ok(self)
	}

	pub fn levels(&self) -> &LevelRules
	{
		&self.levels
	}

	pub fn groups(&self) -> &CoGroups
	{
		&self.groups
	}

	/// Bits one growth step on `unit` adds: the quanta of its whole co-occur group.
	pub fn step_bits(&self, unit: usize) -> usize
	{
		self.groups.members(unit).iter().map(|&m| self.quantum(m)).sum()
	}

	/// The largest growth step (what the spec's cap must leave room for).
	pub fn max_step_bits(&self) -> usize
	{
		(0..self.num_units()).map(|u| self.step_bits(u)).max().unwrap_or(1)
	}

	/// Allowed levels of `unit` (what a quantum may draw from).
	pub fn allowed_levels(&self, unit: usize) -> usize
	{
		self.levels.allowed_count(unit)
	}

	pub fn num_units(&self) -> usize
	{
		self.unit_bits.len()
	}

	/// The unit of encoded bit `bit` (None for a negative pad or an unmapped bit).
	pub fn unit_of(&self, bit: i64) -> Option<usize>
	{
		let u = *usize::try_from(bit).ok().and_then(|b| self.unit_of_bit.get(b))?;
		(u != NO_UNIT).then_some(u as usize)
	}

	/// Level position of a mapped bit inside its unit.
	pub fn level_of(&self, bit: i64) -> usize
	{
		self.level_of_bit[bit as usize] as usize
	}

	pub fn unit_bits(&self, unit: usize) -> &[i64]
	{
		&self.unit_bits[unit]
	}

	pub fn unit_size(&self, unit: usize) -> usize
	{
		self.unit_bits[unit].len()
	}

	pub fn quantum(&self, unit: usize) -> usize
	{
		self.quantum[unit] as usize
	}

	pub fn weight(&self, unit: usize) -> f64
	{
		self.weight[unit]
	}
}

fn check_lengths(unit_bits: &[Vec<i64>], quantum: &[u8], weight: &[f32]) -> Result<(), String>
{
	if unit_bits.is_empty()
	{
		return Err("feature map: no units".into());
	}
	if quantum.len() != unit_bits.len() || weight.len() != unit_bits.len()
	{
		return Err(format!(
			"feature map: {} units but {} quanta and {} weights",
			unit_bits.len(),
			quantum.len(),
			weight.len()
		));
	}
	Ok(())
}

fn check_quanta(unit_bits: &[Vec<i64>], quantum: &[u8]) -> Result<(), String>
{
	for (u, (bits, &q)) in unit_bits.iter().zip(quantum).enumerate()
	{
		if q == 0 || q as usize > bits.len()
		{
			return Err(format!("feature map: unit {u} quantum {q} must be in [1, {}]", bits.len()));
		}
	}
	Ok(())
}

fn check_weights(weight: &[f32]) -> Result<(), String>
{
	match weight.iter().position(|w| !w.is_finite() || *w < 0.0)
	{
		Some(u) => Err(format!("feature map: unit {u} weight {} must be finite and >= 0", weight[u])),
		None => Ok(()),
	}
}

/// (unit_of_bit, level_of_bit) over [0, input_bits); refuses out-of-range or shared bits. The
/// range check runs BEFORE the tables are allocated, so a bad index is an error, never a huge
/// allocation (abort) or a capacity-overflow panic.
fn index_bits(unit_bits: &[Vec<i64>], input_bits: usize) -> Result<(Vec<u32>, Vec<u32>), String>
{
	check_bit_range(unit_bits, input_bits)?;
	let (mut unit_of, mut level_of) = (vec![NO_UNIT; input_bits], vec![0u32; input_bits]);
	for (u, bits) in unit_bits.iter().enumerate()
	{
		for (level, &bit) in bits.iter().enumerate()
		{
			let slot = bit as usize;
			if unit_of[slot] != NO_UNIT
			{
				return Err(format!("feature map: bit {bit} is in units {} and {u}", unit_of[slot]));
			}
			(unit_of[slot], level_of[slot]) = (u as u32, level as u32);
		}
	}
	Ok((unit_of, level_of))
}

fn check_bit_range(unit_bits: &[Vec<i64>], input_bits: usize) -> Result<(), String>
{
	for (u, bits) in unit_bits.iter().enumerate()
	{
		if let Some(&bit) = bits.iter().find(|&&b| usize::try_from(b).map_or(true, |s| s >= input_bits))
		{
			return Err(format!("feature map: unit {u} bit {bit} is outside the encoded input [0, {input_bits})"));
		}
	}
	Ok(())
}
