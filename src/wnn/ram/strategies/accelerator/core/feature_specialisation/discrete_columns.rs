//! Discrete columns (dense codes 0..arity) built from raw values: a unit's thermometer code at
//! its features' cuts, or a label's equal-frequency bin. Codes are densely re-labelled, so the
//! arity is the number of codes that actually occur (information measures are invariant to it).

use std::collections::HashMap;

use super::trace_dependence::average_ranks;

#[derive(Clone, Debug)]
pub struct DiscreteColumn
{
	pub codes: Vec<u32>,
	pub arity: usize,
}

impl DiscreteColumn
{
	/// Dense re-labelling of arbitrary u64 keys, in order of first appearance.
	pub fn from_keys(keys: impl Iterator<Item = u64>) -> Self
	{
		let mut index: HashMap<u64, u32> = HashMap::new();
		let codes: Vec<u32> = keys
			.map(|k| {
				let next = index.len() as u32;
				*index.entry(k).or_insert(next)
			})
			.collect();
		Self { codes, arity: index.len() }
	}

	/// The thermometer level of `value` at `cuts` (sorted): the number of cuts <= value, i.e. the
	/// number of set bits under the controller's `value >= cut` encoding.
	pub fn level(sorted_cuts: &[f32], value: f32) -> u64
	{
		sorted_cuts.partition_point(|&c| c <= value) as u64
	}

	/// The joint thermometer code of several columns (one unit), each at its own cuts.
	pub fn thermometer(columns: &[Vec<f32>], cuts: &[Vec<f32>]) -> Self
	{
		let sorted: Vec<Vec<f32>> = cuts.iter().map(|c| sorted_copy(c)).collect();
		let radix: Vec<u64> = sorted.iter().map(|c| c.len() as u64 + 1).collect();
		let n = columns.first().map_or(0, Vec::len);
		Self::from_keys((0..n).map(|r| mixed_radix(columns, &sorted, &radix, r)))
	}

	/// Equal-frequency bins by AVERAGE rank (bin = floor(rank * bins / n)): tied values always
	/// share a bin, and a heavy tie (a saturated label) takes the bin of its mid rank instead of
	/// swallowing a neighbour.
	pub fn quantile(column: &[f32], bins: usize) -> Self
	{
		let n = column.len().max(1) as f64;
		let ranks = average_ranks(column);
		Self::from_keys(ranks.iter().map(|&r| ((r * bins as f64 / n) as u64).min(bins as u64 - 1)))
	}
}

fn sorted_copy(v: &[f32]) -> Vec<f32>
{
	let mut s = v.to_vec();
	s.sort_by(f32::total_cmp);
	s
}

fn mixed_radix(columns: &[Vec<f32>], cuts: &[Vec<f32>], radix: &[u64], row: usize) -> u64
{
	columns.iter().zip(cuts).zip(radix).fold(0u64, |acc, ((col, c), &r)| acc * r + DiscreteColumn::level(c, col[row]))
}
