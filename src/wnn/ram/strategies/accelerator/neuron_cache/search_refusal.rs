//! `SearchRefusal`: carries an evaluation's refusal OUT of a Rust search.
//!
//! The GA / TS search (`ram_core::neighbor_search`) scores its genomes through
//! a closure that returns plain rows — it has no error channel, and it breeds
//! the genomes itself, so the PyO3 entry point cannot vet them first. A
//! refused evaluation (the neuron vote cache refusing an out-of-scope bred
//! genome) is recorded here instead of panicking: the batch scores as
//! `REFUSED_ROW` (never viable), every later evaluation of the search returns
//! at once without training, and the entry point turns the recorded refusal
//! into a Python ValueError when the search returns — its candidates are
//! discarded, the flow fails, the worker lives.

use std::sync::Mutex;

/// (ce, acc, f1, fpr) of a genome that was refused: the worst of each.
pub(crate) const REFUSED_ROW: (f64, f64, f64, f64) = (f64::INFINITY, 0.0, 0.0, 1.0);

#[derive(Default)]
pub(crate) struct SearchRefusal
{
	first: Mutex<Option<String>>,
}

impl SearchRefusal
{
	/// The search rows of one evaluation of `count` genomes: `evaluate()`'s
	/// (ce, acc, f1, fpr), or `REFUSED_ROW`s once anything was refused.
	pub(crate) fn rows(
		&self,
		count: usize,
		evaluate: impl FnOnce() -> Result<Vec<(f64, f64, f64, f64, f64, u32)>, String>,
	) -> Vec<(f64, f64, f64, f64)>
	{
		if self.refused()
		{
			return vec![REFUSED_ROW; count];
		}
		match evaluate()
		{
			Ok(rows) => rows.into_iter().map(|(ce, acc, f1, fpr, _, _)| (ce, acc, f1, fpr)).collect(),
			Err(refusal) =>
			{
				self.record(refusal);
				vec![REFUSED_ROW; count]
			}
		}
	}

	/// The first refusal of the search, if any (a poisoned lock is read through).
	pub(crate) fn into_refusal(self) -> Option<String>
	{
		self.first.into_inner().unwrap_or_else(|poisoned| poisoned.into_inner())
	}

	fn refused(&self) -> bool
	{
		self.first.lock().map_or(true, |first| first.is_some())
	}

	fn record(&self, refusal: String)
	{
		if let Ok(mut first) = self.first.lock()
		{
			first.get_or_insert(refusal);
		}
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	#[test]
	fn a_refusal_stops_every_later_evaluation()
	{
		let refusal = SearchRefusal::default();
		assert_eq!(refusal.rows(1, || Ok(vec![(0.5, 0.9, 0.8, 0.1, 0.5, 7)])), vec![(0.5, 0.9, 0.8, 0.1)]);
		assert_eq!(refusal.rows(2, || Err("first".to_string())), vec![REFUSED_ROW; 2]);
		let mut ran = false;
		assert_eq!(refusal.rows(3, || { ran = true; Err("second".to_string()) }), vec![REFUSED_ROW; 3]);
		assert!(!ran, "after a refusal nothing is evaluated");
		assert_eq!(refusal.into_refusal().as_deref(), Some("first"));
	}

	#[test]
	fn a_clean_search_carries_no_refusal()
	{
		let refusal = SearchRefusal::default();
		refusal.rows(1, || Ok(vec![(0.5, 0.9, 0.8, 0.1, 0.5, 7)]));
		assert!(refusal.into_refusal().is_none());
	}
}
