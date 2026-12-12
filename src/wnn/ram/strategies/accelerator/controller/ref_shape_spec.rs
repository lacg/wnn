//! CTRL-146 (ABI 90): WHICH shape a SHAPE reference flies and how an episode's path is DRAWN.
//!
//! Sources (docs/papers/chen2025_simpleflight.md; the paper = Chen et al. 2025, RA-L, arXiv:2412.11764,
//! §V-A.1 "Benchmark Trajectories", p. 4–5; the reference code = github.com/thu-uav/SimpleFlight,
//! omni_drones/envs/{single/track.py, utils/pointed_star.py, utils/zigzag.py,
//! utils/chained_polynomial.py}, branch main, read 11/12/2026, no commit pinned):
//!
//! PENTAGRAM (paper c.: "sequentially visits the five vertices of a pentagram at a constant velocity
//!   ... 0.5m/s and 1m/s"). The paper gives no size; the code's eval (track.py, eval_traj='pentagram')
//!   is NPointedStar(num_points=5, speed=1.0, radius=0.7): vertices on a circle of radius 0.7 m at
//!   θ_i = 2πi/5, visited in the order idx_k = 2k mod 5 (skip n//2), straight edges at constant speed
//!   (chord 2R·sin 72° = 1.331 m). The code flies from the CENTRE to the first vertex in 1 s; here the
//!   star starts ON its first vertex (the figure-8's P(0) shift) and the shared C² ramp replaces that
//!   leg. `laps` passes (the paper: "three single-run trials" — a lap count is not printed; DRAFT 2).
//! ZIGZAG (paper d.: "randomly selected waypoints, with x− and y− coordinates distributed between
//!   −1m and 1m ... straight lines, with time intervals randomly chosen between 1s and 1.5s ... 0 to
//!   2m/s"). The code's eval is RandomZigzag(max_D=[1,1,0], min_dt=1.0, max_dt=1.5, diff_axis=True):
//!   EACH AXIS on its own knots, dt ~ U[1, 1.5] s, the knot values ALTERNATE in sign (even knots
//!   U[0, 1], odd U[−1, 0]), linear from the origin (t = 0) to the first knot. Implemented as such.
//! POLYNOMIAL (paper b.: "multiple randomly generated 5-degree polynomial segments. The duration of
//!   each segment is randomly selected between 1.5s and 4s. The velocity ... ranges from 0 to 1m/s
//!   ... continuity of the first, second, and third derivatives"). Neither the paper nor the code
//!   pins the junction distribution reproducibly (the code draws junction (p, v, a) in [−scale, scale]
//!   with scale 2.5 at eval and no speed bound). CLOSEST DOCUMENTED (CTRL-146 open choice A3): quintic
//!   Hermite segments (ref_quintic_chain.rs, C²), h ~ U[1.5, 4] s, junction 0 = the origin at rest,
//!   junction j >= 1: p ~ U[−1, 1]², v ~ U[−0.5, 0.5]², a ~ U[−0.5, 0.5]² per axis, REJECTED (up to
//!   256 redraws, then a rest stop at the previous point) until the segment's peak speed <= 1 m/s —
//!   the paper's printed speed range.
//! WAYPOINTS: the CTRL-146 Part B mission (ref_mission.rs), DRAFT.
//!
//! Random shapes draw PER EPISODE from a fixed TEST seed (episode e on its own counter seed, as a
//! scorer fold): every unit and every controller flies the same 100 paths.

use rand::{Rng, SeedableRng};

use crate::ref_mission::MissionPlan;
use crate::ref_polyline::{Polyline, PolylineAxis};
use crate::ref_quintic_chain::{Junction, QuinticChain};
use crate::ref_shape::{ShapePath, ShapeTraj};

/// The TEST seeds of the random shapes (fixed; documented in the prereg).
pub(crate) const ZIGZAG_TEST_SEED: u64 = 146_001;
pub(crate) const POLY_TEST_SEED: u64 = 146_002;
/// The scored length of a random shape (s, after the ramp) — DRAFT (open choice A4).
pub(crate) const RANDOM_SHAPE_S: f64 = 20.0;
/// The reference code's eval pentagram radius (m).
pub(crate) const PENTAGRAM_RADIUS_M: f64 = 0.7;
/// DRAFT lap count of the pentagram (open choice A2).
pub(crate) const PENTAGRAM_LAPS: f64 = 2.0;
/// The path is drawn this far past the scored end (s): the lead row and a preview tail read past it.
const PATH_MARGIN_S: f64 = 3.0;
/// Salts of the per-episode draws (disturbance_episode_seed(seed ^ salt, e)).
const ZIGZAG_SALT: u64 = 0xC146_2162_A600_0001;
const POLY_SALT: u64 = 0xC146_9017_0000_0002;
/// The polynomial draw's speed bound (paper: 0–1 m/s) and its redraw budget.
const POLY_VMAX: f64 = 1.0;
const POLY_TRIES: usize = 256;

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ShapeSpec
{
	Pentagram { speed: f64, radius: f64, laps: f64 },
	Zigzag { seed: u64, duration_s: f64 },
	Poly { seed: u64, duration_s: f64 },
	Waypoints(MissionPlan),
}

fn num(s: &str, what: &str) -> Result<f64, String>
{
	s.parse::<f64>().map_err(|_| format!("shape: {what} {s:?} is not a number"))
}

impl ShapeSpec
{
	/// "pentagram:<speed m/s>[:<laps>]" | "zigzag[:<seed>]" | "poly[:<seed>]" | "waypoints".
	pub(crate) fn parse(name: &str) -> Result<Self, String>
	{
		let parts: Vec<&str> = name.split(':').collect();
		let seed = |d: u64| -> Result<u64, String> { parts.get(1).map_or(Ok(d), |s| s.parse::<u64>().map_err(|_| format!("shape {name:?}: seed must be an integer"))) };
		let spec = match (parts[0], parts.len())
		{
			("pentagram", 2 | 3) => ShapeSpec::Pentagram {
				speed: num(parts[1], "pentagram speed")?,
				radius: PENTAGRAM_RADIUS_M,
				laps: parts.get(2).map_or(Ok(PENTAGRAM_LAPS), |l| num(l, "pentagram laps"))?,
			},
			("zigzag", 1 | 2) => ShapeSpec::Zigzag { seed: seed(ZIGZAG_TEST_SEED)?, duration_s: RANDOM_SHAPE_S },
			("poly", 1 | 2) => ShapeSpec::Poly { seed: seed(POLY_TEST_SEED)?, duration_s: RANDOM_SHAPE_S },
			("waypoints", 1) => ShapeSpec::Waypoints(MissionPlan::test()),
			_ => return Err(format!("shape {name:?}: need pentagram:<speed>[:<laps>] | zigzag[:<seed>] | poly[:<seed>] | waypoints")),
		};
		spec.validate()?;
		Ok(spec)
	}

	pub(crate) fn validate(&self) -> Result<(), String>
	{
		let ok = |x: f64| x.is_finite() && x > 0.0;
		match self
		{
			ShapeSpec::Pentagram { speed, radius, laps } if ok(*speed) && ok(*radius) && ok(*laps) => Ok(()),
			ShapeSpec::Zigzag { duration_s, .. } | ShapeSpec::Poly { duration_s, .. } if ok(*duration_s) && *duration_s <= 600.0 => Ok(()),
			ShapeSpec::Waypoints(p) => p.validate(),
			s => Err(format!("shape: bad parameters {s:?}")),
		}
	}

	/// The wire floats (a probe fixture line; `from_floats` inverts it).
	pub(crate) fn to_floats(&self) -> Vec<f64>
	{
		match self
		{
			ShapeSpec::Pentagram { speed, radius, laps } => vec![1.0, *speed, *radius, *laps],
			ShapeSpec::Zigzag { seed, duration_s } => vec![2.0, *seed as f64, *duration_s],
			ShapeSpec::Poly { seed, duration_s } => vec![3.0, *seed as f64, *duration_s],
			ShapeSpec::Waypoints(p) => [vec![4.0], p.to_floats()].concat(),
		}
	}

	/// (Read by the row-B probe's fixture, a test-side host.)
	#[cfg_attr(not(test), allow(dead_code))]
	pub(crate) fn from_floats(f: &[f64]) -> Result<Self, String>
	{
		let seed = |x: f64| (x >= 0.0 && x.fract() == 0.0 && x < 9.0e15).then_some(x as u64).ok_or_else(|| format!("shape: bad seed {x}"));
		let spec = match (f.first().copied(), f.len())
		{
			(Some(1.0), 4) => ShapeSpec::Pentagram { speed: f[1], radius: f[2], laps: f[3] },
			(Some(2.0), 3) => ShapeSpec::Zigzag { seed: seed(f[1])?, duration_s: f[2] },
			(Some(3.0), 3) => ShapeSpec::Poly { seed: seed(f[1])?, duration_s: f[2] },
			(Some(4.0), _) => ShapeSpec::Waypoints(MissionPlan::from_floats(&f[1..])?),
			_ => return Err(format!("shape: malformed wire {f:?}")),
		};
		spec.validate()?;
		Ok(spec)
	}

	/// The canonical name (cache stems): pentagram-v<speed>-l<laps>, zigzag-s<seed>, poly-s<seed>, waypoints[-custom].
	pub(crate) fn tag(&self) -> String
	{
		match self
		{
			ShapeSpec::Pentagram { speed, radius, laps } =>
			{
				let r = if *radius == PENTAGRAM_RADIUS_M { String::new() } else { format!("-r{radius}") };
				format!("pentagram-v{speed}-l{laps}{r}")
			}
			ShapeSpec::Zigzag { seed, duration_s } => format!("zigzag-s{seed}-d{duration_s}"),
			ShapeSpec::Poly { seed, duration_s } => format!("poly-s{seed}-d{duration_s}"),
			ShapeSpec::Waypoints(p) => if *p == MissionPlan::test() { "waypoints".into() } else { "waypoints-custom".into() },
		}
	}

	/// The scored length after the ramp (s).
	pub(crate) fn duration_s(&self) -> f64
	{
		match self
		{
			ShapeSpec::Pentagram { speed, radius, laps } => laps * 5.0 * pentagram_chord(*radius) / speed,
			ShapeSpec::Zigzag { duration_s, .. } | ShapeSpec::Poly { duration_s, .. } => *duration_s,
			ShapeSpec::Waypoints(p) => p.duration_s(),
		}
	}

	/// The ramp this shape flies: the given one, except the mission (its slots are absolute: no warp).
	pub(crate) fn ramp_s(&self, ramp_s: f64) -> f64
	{
		if matches!(self, ShapeSpec::Waypoints(_)) { 0.0 } else { ramp_s }
	}

	/// True when every episode draws its own path (zigzag / polynomial).
	pub(crate) fn per_episode(&self) -> bool
	{
		matches!(self, ShapeSpec::Zigzag { .. } | ShapeSpec::Poly { .. })
	}

	pub(crate) fn mission(&self) -> Option<&MissionPlan>
	{
		match self
		{
			ShapeSpec::Waypoints(p) => Some(p),
			_ => None,
		}
	}

	/// Episode `ep`'s reference (`ep` is ignored by the deterministic shapes).
	pub(crate) fn traj(&self, ep: u64, ramp_s: f64) -> Result<ShapeTraj, String>
	{
		let ramp = self.ramp_s(ramp_s);
		let end = self.duration_s() + ramp + PATH_MARGIN_S;
		let path = match self
		{
			ShapeSpec::Pentagram { speed, radius, laps } => ShapePath::Polyline(pentagram(*speed, *radius, (laps.ceil() + 1.0) as usize)?),
			ShapeSpec::Zigzag { seed, .. } => ShapePath::Polyline(zigzag(&mut rng(*seed ^ ZIGZAG_SALT, ep), end)?),
			ShapeSpec::Poly { seed, .. } => ShapePath::Quintic(poly(&mut rng(*seed ^ POLY_SALT, ep), end)?),
			ShapeSpec::Waypoints(p) => ShapePath::Quintic(p.chain()?),
		};
		ShapeTraj::new(path, ramp)
	}
}

fn rng(seed: u64, ep: u64) -> rand::rngs::SmallRng
{
	rand::rngs::SmallRng::seed_from_u64(crate::controller::disturbance_episode_seed(seed, ep))
}

/// The edge of an n = 5 star skipping 2: the chord of 144° on radius R.
pub(crate) fn pentagram_chord(radius: f64) -> f64
{
	2.0 * radius * (std::f64::consts::PI * 2.0 / 5.0).sin()
}

fn pentagram(speed: f64, radius: f64, laps: usize) -> Result<Polyline, String>
{
	let dt = pentagram_chord(radius) / speed;
	let edges = 5 * laps;
	let times: Vec<f64> = (0..=edges).map(|k| k as f64 * dt).collect();
	let vertex = |k: usize| std::f64::consts::TAU * ((2 * k) % 5) as f64 / 5.0;
	let xs = (0..=edges).map(|k| radius * vertex(k).cos()).collect();
	let ys = (0..=edges).map(|k| radius * vertex(k).sin()).collect();
	Ok(Polyline::new(PolylineAxis::new(times.clone(), xs)?, PolylineAxis::new(times, ys)?))
}

/// One axis of the code's RandomZigzag: alternating-sign knots, dt ~ U[1, 1.5], from the origin.
fn zigzag_axis(r: &mut impl Rng, end: f64) -> Result<PolylineAxis, String>
{
	let (mut times, mut values, mut t) = (vec![0.0], vec![0.0], 0.0);
	let mut j = 0usize;
	while t <= end
	{
		t += r.gen_range(1.0..1.5);
		let u: f64 = r.gen_range(0.0..1.0);
		values.push(if j % 2 == 0 { u } else { u - 1.0 });
		times.push(t);
		j += 1;
	}
	PolylineAxis::new(times, values)
}

fn zigzag(r: &mut impl Rng, end: f64) -> Result<Polyline, String>
{
	let x = zigzag_axis(r, end)?;
	let y = zigzag_axis(r, end)?;
	Ok(Polyline::new(x, y))
}

fn poly(r: &mut impl Rng, end: f64) -> Result<QuinticChain, String>
{
	let mut knots = vec![0.0];
	let mut js: Vec<Junction> = vec![[[0.0; 3]; 2]];
	while knots[knots.len() - 1] <= end
	{
		let h = r.gen_range(1.5..4.0);
		let prev = js[js.len() - 1];
		let mut next = None;
		for _ in 0..POLY_TRIES
		{
			let mut ax = || [r.gen_range(-1.0..1.0), r.gen_range(-0.5..0.5), r.gen_range(-0.5..0.5)];
			let cand: Junction = [ax(), ax()];
			if QuinticChain::peak_speed_of(&prev, &cand, h, 64) <= POLY_VMAX
			{
				next = Some(cand);
				break;
			}
		}
		js.push(next.unwrap_or([[prev[0][0], 0.0, 0.0], [prev[1][0], 0.0, 0.0]]));
		knots.push(knots[knots.len() - 1] + h);
	}
	QuinticChain::new(knots, &js)
}

#[cfg(test)]
mod tests
{
	use super::*;
	use crate::ref_traj::RefSample;

	fn norm(v: [f64; 2]) -> f64
	{
		(v[0] * v[0] + v[1] * v[1]).sqrt()
	}

	fn samples(sp: &ShapeSpec, ep: u64) -> Vec<RefSample>
	{
		let t = sp.traj(ep, 1.0).unwrap();
		let n = ((sp.duration_s() + sp.ramp_s(1.0)) / 0.01) as usize;
		(0..=n).map(|k| t.sample(k as f64 * 0.01)).collect()
	}

	#[test]
	fn names_and_wire_round_trip()
	{
		for n in ["pentagram:1", "pentagram:0.5:1", "zigzag", "zigzag:7", "poly", "waypoints"]
		{
			let s = ShapeSpec::parse(n).unwrap();
			assert_eq!(ShapeSpec::from_floats(&s.to_floats()).unwrap(), s, "{n}");
		}
		for bad in ["pentagram", "pentagram:0", "zigzag:x", "fig8", "poly:1:2", "waypoints:1"]
		{
			assert!(ShapeSpec::parse(bad).is_err(), "{bad}");
		}
		assert_eq!(ShapeSpec::parse("pentagram:1").unwrap().tag(), "pentagram-v1-l2");
	}

	/// Every shape starts on the vehicle at rest (the shift + the ramp), like the figure-8.
	#[test]
	fn every_shape_starts_at_the_origin_at_rest()
	{
		for n in ["pentagram:1", "zigzag", "poly", "waypoints"]
		{
			let s = ShapeSpec::parse(n).unwrap();
			for ep in [0u64, 5, 99]
			{
				let r = s.traj(ep, 1.0).unwrap().sample(0.0);
				assert!(norm(r.p) < 1e-12 && norm(r.v) == 0.0 && norm(r.a) == 0.0, "{n} ep {ep}: {r:?}");
			}
		}
	}

	/// Pentagram: after the ramp the speed is the commanded constant, the star spans the 0.7 m circle,
	/// and a lap is 5 chords long.
	#[test]
	fn pentagram_speed_and_size()
	{
		for v in [0.5, 1.0]
		{
			let s = ShapeSpec::parse(&format!("pentagram:{v}")).unwrap();
			let rs = samples(&s, 0);
			let after: Vec<&RefSample> = rs.iter().skip(110).collect();
			assert!(after.iter().all(|r| (norm(r.v) - v).abs() < 1e-9), "speed must be constant {v}");
			let reach = rs.iter().map(|r| norm([r.p[0] + 0.7, r.p[1]])).fold(0.0, f64::max);
			assert!((reach - 0.7).abs() < 1e-9, "every vertex on the 0.7 m circle around the centre (start = (0.7, 0)): {reach}");
			assert!((s.duration_s() - 2.0 * 5.0 * 1.3315 / v).abs() < 1e-3);
		}
	}

	/// Zigzag: inside [−1, 1]² (relative to the origin); per-axis speed <= 2 m/s (a value step <= 2 m over a
	/// knot interval >= 1 s); episodes differ; the same episode is reproducible.
	#[test]
	fn zigzag_box_speed_and_determinism()
	{
		let s = ShapeSpec::parse("zigzag").unwrap();
		let (a, b) = (samples(&s, 3), samples(&s, 4));
		assert_eq!(a, samples(&s, 3));
		assert_ne!(a, b);
		for r in &a
		{
			assert!(r.p.iter().all(|x| x.abs() <= 1.0 + 1e-12) && r.v.iter().all(|x| x.abs() <= 2.0 + 1e-12), "{r:?}");
		}
	}

	/// Polynomial: speed <= 1 m/s everywhere (the rejection bound, checked densely), C² (v and a continuous).
	#[test]
	fn polynomial_speed_bound_and_smoothness()
	{
		let s = ShapeSpec::parse("poly").unwrap();
		for ep in 0..20u64
		{
			let rs = samples(&s, ep);
			assert!(rs.iter().all(|r| norm(r.v) <= POLY_VMAX + 0.02), "ep {ep}: peak speed {}", rs.iter().map(|r| norm(r.v)).fold(0.0, f64::max));
			for w in rs.windows(2)
			{
				assert!(norm([w[1].a[0] - w[0].a[0], w[1].a[1] - w[0].a[1]]) < 1.0, "a jumps: ep {ep}");
			}
		}
	}

	/// The shape kinds feed RefTable like the figure-8 does (row = the f64 sample cast once).
	#[test]
	fn shapes_build_reference_tables()
	{
		use crate::ref_table::RefTable;
		use crate::ref_traj::RefTraj;
		let s = ShapeSpec::parse("poly").unwrap();
		let tr = RefTraj::Shape(std::sync::Arc::new(s.traj(2, 1.0).unwrap()));
		let t = RefTable::build(&tr, 3000, 0.001, 150);
		let r = tr.sample(1.234);
		assert_eq!(t.row(1234), [r.p[0], r.p[1], r.v[0], r.v[1], r.a[0], r.a[1]].map(|x| x as f32));
	}
}
