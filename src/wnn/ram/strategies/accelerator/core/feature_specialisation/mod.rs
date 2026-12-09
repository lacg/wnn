//! WNN-11 feature-specialised neurons (docs/wnn11_feature_specialised_neurons_design.md, P1).
//!
//! A CONSTRAINT on the connectivity map, not a new neuron type. Every encoded input bit belongs to
//! a feature UNIT (one thermometer or one-hot block, listed in level order). A neuron that touches
//! a unit holds at least that unit's QUANTUM of its bits, so it resolves the feature usefully, and
//! the configured width becomes a FLOOR: a neuron adds whole quanta until it reaches `min_bits`,
//! never above `max_bits`. SPECIALIST neurons grow by CORRELATION with the units they already hold;
//! GENERALIST neurons ignore correlation and draw the next unit by its prior weight.
//!
//! Domain-blind: the unit map, quanta, weights and the correlation table arrive as data built host
//! side (controller physics table, IDS families, measured traces). Nothing here names a feature.
//!
//! Host-side GA operator only: the runtime sees connection indices, so there is no GPU twin.
//! When the flag is off the module is never reached ([`project_genome`] with `None` returns
//! without a single draw), so every operator stays bit-identical.
//!
//! Luiz decision 1 (09/12/2026): the specialist share is SAMPLED at init and neurogenesis and the
//! realised share is REPORTED ([`FeatureSpecialisation::realised_specialist_share`]), never
//! enforced by re-assigning roles. Luiz decision 2: generalists take every unit at its quantum,
//! ignore C and draw the next unit by weight.

mod allowed_units;
mod co_groups;
mod correlation_table;
mod cooccurrence;
mod counter_draw;
mod dependence_spec;
mod dependence_tables;
mod discrete_columns;
mod draw;
mod entropy;
mod feature_map;
mod level_picker;
mod level_rules;
mod neuron_holding;
mod neuron_role;
mod projected_genome;
mod quanta_mutation;
mod quanta_projection;
mod rng_draw;
mod specialisation;
mod specialisation_spec;
mod specialist_sampler;
mod spill_policy;
mod trace_dependence;
mod trace_records;

pub use allowed_units::AllowedUnits;
pub use co_groups::CoGroups;
pub use cooccurrence::feature_cooccurrence;
pub use correlation_table::CorrelationTable;
pub use counter_draw::CounterDraw;
pub use dependence_spec::DependenceSpec;
pub use dependence_tables::DependenceTables;
pub use discrete_columns::DiscreteColumn;
pub use draw::Draw;
pub use feature_map::FeatureMap;
pub use level_rules::LevelRules;
pub use neuron_holding::NeuronHolding;
pub use neuron_role::NeuronRole;
pub use projected_genome::ProjectedGenome;
pub use quanta_mutation::{MutationKind, QuantaMutation};
pub use quanta_projection::QuantaProjection;
pub use rng_draw::RngDraw;
pub use specialisation::FeatureSpecialisation;
pub use specialisation_spec::{LevelSpread, SpecialisationSpec};
pub use specialist_sampler::SpecialistSampler;
pub use spill_policy::SpillPolicy;
pub use trace_dependence::feature_trace_dependence;
pub use trace_records::TraceRecords;

/// THE flag gate every operator site calls. `None` (feature specialisation off) returns `Ok(None)`
/// without touching `draw`, so the caller keeps its genome byte for byte.
pub fn project_genome(
	fs: Option<&FeatureSpecialisation>,
	widths: &[usize],
	connections: &[i64],
	allowed: &[AllowedUnits],
	draw: &mut impl Draw,
) -> Result<Option<ProjectedGenome>, String>
{
	match fs
	{
		None => Ok(None),
		Some(fs) => QuantaProjection::new(fs).project(widths, connections, allowed, draw).map(Some),
	}
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

#[cfg(test)]
#[path = "rules_tests.rs"]
mod rules_tests;

#[cfg(test)]
#[path = "trace_tests.rs"]
mod trace_tests;

#[cfg(test)]
#[path = "mutation_tests.rs"]
mod mutation_tests;

#[cfg(test)]
#[path = "spill_tests.rs"]
mod spill_tests;

#[cfg(test)]
#[path = "dependence_tests.rs"]
mod dependence_tests;
