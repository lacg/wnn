//! Dense U x U unit-correlation prior in [0, 1] (built host side: a*domain + (1-a)*measured).
//!
//! The diagonal is ignored: a unit is never "correlated with itself" for growth purposes.

#[derive(Clone, Debug)]
pub struct CorrelationTable
{
	n: usize,
	values: Vec<f32>,
}

impl CorrelationTable
{
	/// `values` row-major, `n * n` entries, each finite and in [0, 1].
	pub fn new(n: usize, values: Vec<f32>) -> Result<Self, String>
	{
		if values.len() != n * n
		{
			return Err(format!("correlation table: {} values for {n} x {n}", values.len()));
		}
		if let Some(i) = values.iter().position(|v| !(0.0..=1.0).contains(v))
		{
			return Err(format!("correlation table: entry ({}, {}) = {} not in [0, 1]", i / n, i % n, values[i]));
		}
		Ok(Self { n, values })
	}

	/// The all-zero table: no unit is correlated with any other (specialists fall back to the
	/// best-available rule, which then reduces to the weight prior).
	pub fn zeros(n: usize) -> Self
	{
		Self { n, values: vec![0.0; n * n] }
	}

	pub fn num_units(&self) -> usize
	{
		self.n
	}

	/// C[a][b]; 0 on the diagonal.
	pub fn get(&self, a: usize, b: usize) -> f64
	{
		if a == b
		{
			return 0.0;
		}
		self.values[a * self.n + b] as f64
	}
}
