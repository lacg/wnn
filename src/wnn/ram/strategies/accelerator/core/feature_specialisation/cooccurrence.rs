//! Elite co-occurrence: lift of unit pairs held by the same neuron (the FUTURE correlation source,
//! design section 3 item 3). Meaningful only for lineages that searched their connections; today's
//! winners give chance-level lifts (WNN-11 diagnostic).

use super::feature_map::FeatureMap;
use super::specialisation::check_layout;

/// `lift[a][b] = N * n_ab / (n_a * n_b)` over the N neurons of the given genome(s), where n_a is
/// the number of neurons holding unit a and n_ab those holding both. Connections in no unit (pads,
/// the controller's forced prefix) are ignored. 0 where a unit is never held; 0 on the diagonal.
pub fn feature_cooccurrence(map: &FeatureMap, bits_per_neuron: &[usize], connections: &[i64]) -> Result<Vec<f32>, String>
{
	check_layout(bits_per_neuron, connections)?;
	let u = map.num_units();
	let (mut single, mut pair) = (vec![0u64; u], vec![0u64; u * u]);
	let mut start = 0;
	for &w in bits_per_neuron
	{
		let held = held_units(map, &connections[start..start + w]);
		count_neuron(&held, u, &mut single, &mut pair);
		start += w;
	}
	Ok(lift_table(&single, &pair, bits_per_neuron.len()))
}

fn held_units(map: &FeatureMap, slots: &[i64]) -> Vec<usize>
{
	let mut held: Vec<usize> = slots.iter().filter_map(|&b| map.unit_of(b)).collect();
	held.sort_unstable();
	held.dedup();
	held
}

fn count_neuron(held: &[usize], u: usize, single: &mut [u64], pair: &mut [u64])
{
	for (i, &a) in held.iter().enumerate()
	{
		single[a] += 1;
		for &b in &held[i + 1..]
		{
			pair[a * u + b] += 1;
			pair[b * u + a] += 1;
		}
	}
}

fn lift_table(single: &[u64], pair: &[u64], neurons: usize) -> Vec<f32>
{
	let u = single.len();
	(0..u * u).map(|i| lift_at(single, pair, neurons, i / u, i % u)).collect()
}

fn lift_at(single: &[u64], pair: &[u64], neurons: usize, a: usize, b: usize) -> f32
{
	let denom = single[a] * single[b];
	if a == b || denom == 0
	{
		return 0.0;
	}
	(neurons as f64 * pair[a * single.len() + b] as f64 / denom as f64) as f32
}
