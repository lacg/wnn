//! CTRL-176 (ABI 117): the scorers' attitude error is the exact angle, down to zero. The old 2·acos(dot) could not
//! report anything between 0 and 0.0396° in f32 and read small angles low.

use crate::axis_split::angle_rel;

/// The exact angle between two f32 quaternions, in f64.
fn exact(a: [f32; 4], b: [f32; 4]) -> f64
{
	let (a, b) = (a.map(f64::from), b.map(f64::from));
	let d = [
		a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3],
		a[0] * b[1] - a[1] * b[0] - a[2] * b[3] + a[3] * b[2],
		a[0] * b[2] + a[1] * b[3] - a[2] * b[0] - a[3] * b[1],
		a[0] * b[3] - a[1] * b[2] + a[2] * b[1] - a[3] * b[0],
	];
	2.0 * (d[1] * d[1] + d[2] * d[2] + d[3] * d[3]).sqrt().atan2(d[0].abs())
}

/// A unit quaternion `angle` rad about a fixed skew axis.
fn turn(angle: f64) -> [f32; 4]
{
	let (s, c) = (angle / 2.0).sin_cos();
	let n = (0.6f64 * 0.6 + 0.5 * 0.5 + 0.2 * 0.2).sqrt();
	[c as f32, (s * 0.6 / n) as f32, (s * -0.5 / n) as f32, (s * 0.2 / n) as f32]
}

/// Every angle from 1e-5° to 179°, against level and against a tilted reference, both quaternion signs.
#[test]
fn ctrl176_the_error_is_the_exact_angle()
{
	let mut worst = 0.0f64;
	for r in [[1.0f32, 0.0, 0.0, 0.0], turn(0.3), turn(-0.5)]
	{
		for i in 0..4000
		{
			let q = turn((1e-5f64 * (179.0f64 / 1e-5).powf(i as f64 / 3999.0)).to_radians());
			let want = exact(r, q);
			let got = angle_rel(r, q) as f64;
			assert_eq!(angle_rel(r, q).to_bits(), angle_rel(r, q.map(|v| -v)).to_bits(), "q and -q are one attitude");
			worst = worst.max((got - want).abs());
		}
	}
	assert!(worst < 1.2e-6, "worst {worst:e} rad");
}

/// The blind spot: 0.01° must read 0.01°, not 0 or 0.0396.
#[test]
fn ctrl176_small_angles_are_reported()
{
	for deg in [1e-3f64, 1e-2, 2e-2, 3.9e-2, 5e-2]
	{
		let got = (angle_rel([1.0, 0.0, 0.0, 0.0], turn(deg.to_radians())) as f64).to_degrees();
		assert!((got - deg).abs() < 1e-5 * deg.max(1.0), "{deg} deg read {got}");
	}
	assert_eq!(angle_rel([1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]), 0.0);
}

/// The step that ends a diverged episode adds 0, not NaN, to the episode's error sum.
#[test]
fn ctrl176_a_non_finite_attitude_reads_zero()
{
	for bad in [f32::NAN, f32::INFINITY]
	{
		assert_eq!(angle_rel([1.0, 0.0, 0.0, 0.0], [bad, 0.0, 0.0, 0.0]), 0.0);
		assert_eq!(angle_rel([1.0, 0.0, 0.0, 0.0], [1.0, bad, 0.0, 0.0]), 0.0);
	}
}
