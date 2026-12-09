//! A neuron's growth recipe. Drawn for a fresh neuron; DERIVED from the connections otherwise
//! (never stored in the genome, so it survives whole-neuron crossover).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NeuronRole
{
	/// Grows by correlation with the units it holds.
	Specialist,
	/// Grows by the weight prior, ignoring correlation; may use the cross budget.
	Generalist,
}
