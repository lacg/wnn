//! CTRL-146 (ABI 90): a CHAIN of quintic (5th-degree) Hermite segments, shared knots for both
//! axes — the primitive of the smooth shapes: the SimpleFlight POLYNOMIAL (Chen et al. 2025,
//! §V-A.1 p. 4: "multiple randomly generated 5-degree polynomial segments", 1.5–4 s each) and the
//! waypoint mission's min-jerk transfers / holds (every junction at rest).
//!
//! Junction j carries (p, v, a) per axis; segment j (knot t_j → t_{j+1}, h = t_{j+1} − t_j) is the
//! unique quintic matching both junctions' (p, v, a) — so the chain is C² (p, v, a continuous).
//! NOTE: the paper says C1–C3 ("first, second, and third derivatives"); a quintic with free
//! junction states can match only p, v, a at both ends (6 conditions), i.e. C². The reference code
//! (omni_drones/envs/utils/chained_polynomial.py) also imposes three conditions per end. C² is
//! what is implemented and reported (CTRL-146 prereg, open choice A3).
//!
//! With τ = s − t_j: x(τ) = c0 + c1τ + c2τ² + c3τ³ + c4τ⁴ + c5τ⁵, c0 = p0, c1 = v0, c2 = a0/2,
//!   Δp = p1 − p0 − v0h − a0h²/2,  Δv = v1 − v0 − a0h,  Δa = a1 − a0,
//!   c3 = (20Δp − 8Δv·h + Δa·h²)/(2h³), c4 = (−30Δp + 14Δv·h − 2Δa·h²)/(2h⁴), c5 = (12Δp − 6Δv·h + Δa·h²)/(2h⁵).
//! Before t_0 the chain reads junction 0's state; after the last knot it HOLDS the last position.

/// One junction: per axis [p, v, a].
pub(crate) type Junction = [[f64; 3]; 2];

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct QuinticChain
{
	knots: Vec<f64>,
	/// Per segment, per axis, c0..c5.
	coeffs: Vec<[[f64; 6]; 2]>,
	last: [f64; 2],
}

/// The quintic coefficients of one axis over a segment of length h.
pub(crate) fn quintic_coeffs(s0: [f64; 3], s1: [f64; 3], h: f64) -> [f64; 6]
{
	let [p0, v0, a0] = s0;
	let [p1, v1, a1] = s1;
	let dp = p1 - p0 - v0 * h - 0.5 * a0 * h * h;
	let dv = v1 - v0 - a0 * h;
	let da = a1 - a0;
	let (h2, h3) = (h * h, h * h * h);
	[
		p0,
		v0,
		0.5 * a0,
		(20.0 * dp - 8.0 * dv * h + da * h2) / (2.0 * h3),
		(-30.0 * dp + 14.0 * dv * h - 2.0 * da * h2) / (2.0 * h3 * h),
		(12.0 * dp - 6.0 * dv * h + da * h2) / (2.0 * h3 * h2),
	]
}

/// (x, x', x'') of one axis' quintic at τ.
fn eval_poly(c: &[f64; 6], tau: f64) -> (f64, f64, f64)
{
	let x = c[0] + tau * (c[1] + tau * (c[2] + tau * (c[3] + tau * (c[4] + tau * c[5]))));
	let dx = c[1] + tau * (2.0 * c[2] + tau * (3.0 * c[3] + tau * (4.0 * c[4] + tau * 5.0 * c[5])));
	let ddx = 2.0 * c[2] + tau * (6.0 * c[3] + tau * (12.0 * c[4] + tau * 20.0 * c[5]));
	(x, dx, ddx)
}

impl QuinticChain
{
	/// `knots` (>= 2, knots[0] = 0, strictly increasing) and one junction per knot.
	pub(crate) fn new(knots: Vec<f64>, junctions: &[Junction]) -> Result<Self, String>
	{
		if knots.len() < 2 || knots.len() != junctions.len() || knots[0] != 0.0
		{
			return Err(format!("quintic chain: need >= 2 knots from t = 0 and one junction per knot ({} / {})", knots.len(), junctions.len()));
		}
		if knots.windows(2).any(|w| !(w[1] > w[0])) || junctions.iter().flatten().flatten().any(|x| !x.is_finite())
		{
			return Err("quintic chain: knots must be strictly increasing and every junction finite".into());
		}
		let coeffs = (0..knots.len() - 1)
			.map(|j| {
				let h = knots[j + 1] - knots[j];
				[quintic_coeffs(junctions[j][0], junctions[j + 1][0], h), quintic_coeffs(junctions[j][1], junctions[j + 1][1], h)]
			})
			.collect();
		let l = junctions[junctions.len() - 1];
		Ok(QuinticChain { knots, coeffs, last: [l[0][0], l[1][0]] })
	}

	/// Shape and its first two s-derivatives at s.
	pub(crate) fn eval(&self, s: f64) -> ([f64; 2], [f64; 2], [f64; 2])
	{
		let n = self.knots.len();
		if s >= self.knots[n - 1]
		{
			return (self.last, [0.0; 2], [0.0; 2]);
		}
		let j = self.knots.partition_point(|&t| t <= s).max(1) - 1;
		let tau = (s - self.knots[j]).max(0.0);
		let (x, dx, ddx) = eval_poly(&self.coeffs[j][0], tau);
		let (y, dy, ddy) = eval_poly(&self.coeffs[j][1], tau);
		([x, y], [dx, dy], [ddx, ddy])
	}

	/// The peak speed over segment j, sampled at `n` + 1 points (the polynomial draw's speed bound).
	pub(crate) fn peak_speed_of(s0: &Junction, s1: &Junction, h: f64, n: usize) -> f64
	{
		let (cx, cy) = (quintic_coeffs(s0[0], s1[0], h), quintic_coeffs(s0[1], s1[1], h));
		(0..=n)
			.map(|i| {
				let tau = h * i as f64 / n as f64;
				let (vx, vy) = (eval_poly(&cx, tau).1, eval_poly(&cy, tau).1);
				(vx * vx + vy * vy).sqrt()
			})
			.fold(0.0, f64::max)
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	fn chain() -> QuinticChain
	{
		let j = [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [[0.7, 0.3, -0.2], [-0.4, 0.1, 0.5]], [[0.1, 0.0, 0.0], [0.2, 0.0, 0.0]]];
		QuinticChain::new(vec![0.0, 2.0, 5.0], &j).unwrap()
	}

	/// Each junction's (p, v, a) is met from both sides: the chain is C².
	#[test]
	fn junction_states_are_met_from_both_sides()
	{
		let c = chain();
		let (p, v, a) = c.eval(2.0);
		let (pl, vl, al) = c.eval(2.0 - 1e-9);
		for k in 0..2
		{
			assert!((p[k] - pl[k]).abs() < 1e-8 && (v[k] - vl[k]).abs() < 1e-7 && (a[k] - al[k]).abs() < 1e-6);
		}
		assert!((p[0] - 0.7).abs() < 1e-12 && (v[1] - 0.1).abs() < 1e-12 && (a[1] - 0.5).abs() < 1e-12);
		let (pe, ve, _) = c.eval(5.0 - 1e-12);
		assert!((pe[0] - 0.1).abs() < 1e-9 && ve[0].abs() < 1e-9);
		assert_eq!(c.eval(7.0), ([0.1, 0.2], [0.0; 2], [0.0; 2]), "holds after the last knot");
	}

	#[test]
	fn derivatives_match_finite_differences()
	{
		let (c, h) = (chain(), 1e-6);
		for s in [0.3, 1.1, 2.5, 4.2]
		{
			let (m, z, p) = (c.eval(s - h), c.eval(s), c.eval(s + h));
			for k in 0..2
			{
				assert!(((p.0[k] - m.0[k]) / (2.0 * h) - z.1[k]).abs() < 1e-6);
				assert!(((p.1[k] - m.1[k]) / (2.0 * h) - z.2[k]).abs() < 1e-5);
			}
		}
	}

	/// A rest-to-rest segment is the min-jerk profile: peak speed 1.875·L/h at mid-segment.
	#[test]
	fn rest_to_rest_is_min_jerk()
	{
		let a = [[0.0; 3], [0.0; 3]];
		let b = [[1.0, 0.0, 0.0], [0.0; 3]];
		let v = QuinticChain::peak_speed_of(&a, &b, 2.0, 2000);
		assert!((v - 1.875 * 1.0 / 2.0).abs() < 1e-9, "{v}");
	}
}
