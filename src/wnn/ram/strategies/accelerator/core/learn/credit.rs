//! Credit assignment of the reward-write rule: discounted returns, the antithetic-twin advantage
//! (the twin IS the baseline, no critic — CTRL-147 ruling D5), the batch SD that normalises it, and
//! the integer vote weight of a normalised advantage.

/// Discounted returns G_t = Σ γ^k r_{t+k} of one reward sequence (a loss already ended it;
/// truncation is not bootstrapped).
pub fn discounted_returns(r: &[f32], gamma: f64) -> Vec<f64>
{
	let mut g = vec![0.0f64; r.len()];
	let mut acc = 0.0f64;
	for t in (0..r.len()).rev()
	{
		acc = r[t] as f64 + gamma * acc;
		g[t] = acc;
	}
	g
}

/// The twin advantages of one pair: A_a[t] = G_a[t] − G_b[t] (0 past the twin's end), and back.
pub fn twin_advantages(ga: &[f64], gb: &[f64]) -> (Vec<f64>, Vec<f64>)
{
	let at = |g: &[f64], t: usize| g.get(t).copied().unwrap_or(0.0);
	(
		(0..ga.len()).map(|t| ga[t] - at(gb, t)).collect(),
		(0..gb.len()).map(|t| gb[t] - at(ga, t)).collect(),
	)
}

/// The population SD of every advantage of the batch, flattened in episode order.
pub fn batch_sd(advs: &[Vec<f64>]) -> f64
{
	let all: Vec<f64> = advs.iter().flatten().copied().collect();
	let n = all.len().max(1) as f64;
	let mean = all.iter().sum::<f64>() / n;
	(all.iter().map(|a| (a - mean) * (a - mean)).sum::<f64>() / n).sqrt()
}

/// The integer vote weight of a normalised advantage: clamp(round(w_scale·|A|), 0, w_max).
#[inline]
pub fn vote_weight(a_norm: f64, w_scale: f64, w_max: u32) -> u32
{
	(w_scale * a_norm.abs()).round().clamp(0.0, w_max as f64) as u32
}
