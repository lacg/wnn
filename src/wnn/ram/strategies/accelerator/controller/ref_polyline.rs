//! CTRL-146 (ABI 90): a PIECEWISE-LINEAR path, per axis — the primitive of the two "infeasible"
//! SimpleFlight shapes (Chen et al. 2025, RA-L, §V-A.1 p. 4–5): the pentagram (both axes on the
//! same knots, straight edges at constant speed) and the zigzag (each axis on its OWN knots, the
//! reference code's `diff_axis=True`). Velocity steps at the knots; acceleration is 0 between
//! them (the feed-forward sees no impulse — by design, these shapes are infeasible corners).
//!
//! Axis k is the knot list (t_j, x_j), t_0 = 0 strictly increasing; the value is linear between
//! knots and HOLDS the last knot after it (v = 0). A time exactly on a knot reads the segment to
//! its right (the left-closed convention of the reference code's searchsorted).

/// One axis: knot times and values (same length >= 1, times[0] = 0, strictly increasing).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PolylineAxis
{
	times: Vec<f64>,
	values: Vec<f64>,
}

/// Two axes (WORLD x, y).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Polyline
{
	axes: [PolylineAxis; 2],
}

impl PolylineAxis
{
	pub(crate) fn new(times: Vec<f64>, values: Vec<f64>) -> Result<Self, String>
	{
		if times.is_empty() || times.len() != values.len() || times[0] != 0.0
		{
			return Err(format!("polyline: need >= 1 knot starting at t = 0 and one value per knot ({} / {})", times.len(), values.len()));
		}
		if times.windows(2).any(|w| !(w[1] > w[0])) || times.iter().chain(values.iter()).any(|x| !x.is_finite())
		{
			return Err("polyline: knot times must be strictly increasing and every entry finite".into());
		}
		Ok(PolylineAxis { times, values })
	}

	/// (x, dx/ds) at s (s < 0 reads the first segment's start value).
	pub(crate) fn eval(&self, s: f64) -> (f64, f64)
	{
		let n = self.times.len();
		let j = self.times.partition_point(|&t| t <= s);
		if j >= n
		{
			return (self.values[n - 1], 0.0);
		}
		if j == 0
		{
			return (self.values[0], 0.0);
		}
		let (t0, t1, x0, x1) = (self.times[j - 1], self.times[j], self.values[j - 1], self.values[j]);
		let slope = (x1 - x0) / (t1 - t0);
		(x0 + (s - t0) * slope, slope)
	}
}

impl Polyline
{
	pub(crate) fn new(x: PolylineAxis, y: PolylineAxis) -> Self
	{
		Polyline { axes: [x, y] }
	}

	/// Shape and its first two s-derivatives at s (the second is 0: straight segments).
	pub(crate) fn eval(&self, s: f64) -> ([f64; 2], [f64; 2], [f64; 2])
	{
		let (x, dx) = self.axes[0].eval(s);
		let (y, dy) = self.axes[1].eval(s);
		([x, y], [dx, dy], [0.0, 0.0])
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	#[test]
	fn linear_between_knots_left_closed_and_holds_after()
	{
		let a = PolylineAxis::new(vec![0.0, 1.0, 3.0], vec![0.0, 2.0, 1.0]).unwrap();
		assert_eq!(a.eval(0.5), (1.0, 2.0));
		assert_eq!(a.eval(1.0), (2.0, -0.5), "a knot reads its right segment");
		assert_eq!(a.eval(2.0), (1.5, -0.5));
		assert_eq!(a.eval(9.0), (1.0, 0.0));
		assert!(PolylineAxis::new(vec![0.0, 0.0], vec![1.0, 1.0]).is_err());
		assert!(PolylineAxis::new(vec![0.1], vec![1.0]).is_err());
	}
}
