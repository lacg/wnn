//! `UnitMap` — the reward-write UNITS of a trained IDS genome: one unit per DISTINCT neuron, i.e.
//! logical neurons with the same (cluster, width, connections) — the multiplicity layer's
//! `NeuronKey` identity — are ONE unit. Supervised training writes such duplicates identically
//! (and the multiplicity layer stores them once), so the reward pass must too: one coin, one
//! tally, one commit per duplicate set, whichever trainer path (collapsed or plain) produced the
//! export. Each unit reads at its representative (lowest) logical neuron's site; every member
//! site is written on materialisation.

use crate::adaptive::{GenomeExport, NeuronSite};

pub(crate) struct UnitMap
{
	/// Logical neuron (genome order, cluster-major) → its read site.
	pub sites: Vec<NeuronSite>,
	/// Logical neuron → unit.
	pub unit_of: Vec<u32>,
	/// Unit → representative logical neuron (its lowest).
	pub rep: Vec<usize>,
	/// Logical neurons per cluster (cluster order).
	pub neurons_per_cluster: Vec<usize>,
}

impl UnitMap
{
	pub fn new(export: &GenomeExport, neurons_per_cluster: &[usize]) -> Result<UnitMap, String>
	{
		let sites = export.neuron_sites(neurons_per_cluster)?;
		// (cluster, group, padded connection tuple): a group fixes the padded width, and two
		// neurons of one cluster share a group and tuple iff their NeuronKeys are equal.
		let clusters = neurons_per_cluster.iter().enumerate().flat_map(|(c, &n)| std::iter::repeat(c).take(n));
		let keys = clusters.zip(&sites).map(|(c, site)| {
			let width = export.groups[site.group].bits;
			(c, site.group, &export.connections[site.conn_start..site.conn_start + width])
		});
		let grouping = ram_core::unit_grouping::UnitGrouping::by_key(keys);
		let unit_of: Vec<u32> = (0..sites.len()).map(|l| grouping.index_of(l)).collect();
		let units = grouping.num_groups();
		let mut rep = vec![usize::MAX; units];
		for (l, &u) in unit_of.iter().enumerate()
		{
			let r = &mut rep[u as usize];
			*r = (*r).min(l);
		}
		if rep.contains(&usize::MAX)
		{
			return Err("ids_rw: a physical unit has no logical neuron in the export".to_string());
		}
		Ok(UnitMap { sites, unit_of, rep, neurons_per_cluster: neurons_per_cluster.to_vec() })
	}

	#[inline]
	pub fn units(&self) -> usize
	{
		self.rep.len()
	}

	/// The representative site of `unit`.
	#[inline]
	pub fn site(&self, unit: usize) -> &NeuronSite
	{
		&self.sites[self.rep[unit]]
	}
}
