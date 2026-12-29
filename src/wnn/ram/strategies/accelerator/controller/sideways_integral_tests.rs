//! CTRL-220: the sideways position integral on the MPCOF cascade: 0 is the shipped law, it pushes against a standing offset, it waits at
//! the tilt limit, and the offset-free observer never reads a position.

use crate::cascade_dhat::CascadeDhat;
use crate::position_loop::PositionLoop;
use crate::ref_table::RefTable;
use crate::ref_traj::{Fig8, RefTraj};
use crate::rival_probe::RivalProbe;
use crate::sideways_integral::SidewaysIntegral;
use crate::track_law::TrackLaw;

const G: f64 = 9.81;
const DT: f64 = 1e-3;

fn hold() -> PositionLoop
{
	PositionLoop::from_plant(G, 1.0, 1.0, 0.5236).unwrap()
}

/// A sum of nothing leaves both laws as the cascade flies them.
#[test]
fn nothing_summed_is_the_shipped_law()
{
	let (pl, mut i) = (hold(), SidewaysIntegral::new(0.2, 1.0, 10, DT));
	let s = [0.3f32, -0.2, 0.0, 0.1, -0.4, 0.0];
	let (r, p) = pl.tilt_ref(-(s[0] as f64), s[3] as f64, -(s[1] as f64), s[4] as f64);
	let c = i.command(None, &pl, s, 0);
	assert_eq!((c.target, c.coll_ff), ([r as f32, p as f32, 0.0], 0.0));
	i.reset();
	let tab = RefTable::build(&RefTraj::Fig8(Fig8::test(5.5, 1.0).unwrap()), 4000, DT, 150);
	let law = TrackLaw::new(pl, 0.78, 0.69).unwrap();
	assert_eq!(i.command(Some((&law, &tab, 2300)), &pl, s, 0), law.command(&tab, 2300, s, 0.0));
}

/// 0.1 m behind in x and y for 2 s: k_i·0.1·2 more push towards +x (pitch > 0) and +y (roll < 0), summed once per decision.
#[test]
fn it_pushes_against_a_standing_offset()
{
	let (pl, mut i) = (hold(), SidewaysIntegral::new(0.2, 1.0, 10, DT));
	let s = [-0.1f32, -0.1, 0.0, 0.0, 0.0, 0.0];
	let first = i.command(None, &pl, s, 0).target;
	(1..2000).for_each(|t| { i.command(None, &pl, s, t); });
	let a = i.accel();
	assert!((a[0] - 0.04).abs() < 1e-6 && (a[1] - 0.04).abs() < 1e-6, "{a:?}");
	let last = i.command(None, &pl, s, 2001).target;
	assert!(last[1] > first[1] && last[0] < first[0], "{first:?} {last:?}");
}

/// At the tilt limit it waits, on the hold and on the path; its push never passes 2 m/s².
#[test]
fn it_waits_at_the_tilt_limit_and_is_bounded()
{
	let (pl, mut i) = (hold(), SidewaysIntegral::new(0.2, 1.0, 10, DT));
	let far = [-20.0f32, 0.0, 0.0, 0.0, 0.0, 0.0];
	(0..1000).for_each(|t| { i.command(None, &pl, far, t); });
	assert_eq!(i.accel(), [0.0; 2]);
	let tab = RefTable::build(&RefTraj::Fig8(Fig8::test(5.5, 1.0).unwrap()), 4000, DT, 150);
	let law = TrackLaw::new(pl, 0.78, 0.69).unwrap();
	(0..1000).for_each(|t| { i.command(Some((&law, &tab, t)), &pl, far, t); });
	assert_eq!(i.accel(), [0.0; 2]);
	(0..100_000).for_each(|_| i.add([1.0, -1.0], (0.0, 0.0), 0.5236));
	assert!((i.accel()[0] - 2.0).abs() < 1e-9 && (i.accel()[1] + 2.0).abs() < 1e-9);
}

/// The scorer: off is the shipped row to the bit, on is another flight, and every episode starts from nothing summed.
#[test]
fn the_scorer_flies_it_only_when_asked()
{
	let bits = |r: [f64; 8]| r.map(f64::to_bits);
	let shipped = bits(crate::fair_rival_tests::fly_cascade(None).unwrap());
	assert_eq!(shipped, bits(crate::fair_rival_tests::fly_cascade(Some(&mut RivalProbe::measure_only())).unwrap()));
	let armed = |k: f64| RivalProbe::measure_only().with_sideways_integral(SidewaysIntegral::new(k, 1.0, 10, DT));
	assert_eq!(shipped, bits(crate::fair_rival_tests::fly_cascade(Some(&mut armed(0.0))).unwrap()), "gain 0 is the shipped law");
	let mut p = armed(0.2);
	let on = bits(crate::fair_rival_tests::fly_cascade(Some(&mut p)).unwrap());
	assert_ne!(shipped, on);
	assert_eq!(on, bits(crate::fair_rival_tests::fly_cascade(Some(&mut p)).unwrap()), "a second call starts afresh");
}

/// The answer to "does the observer cover it": it is fed the gyro and the motor commands, nothing else. A drone that hovers still, tilted against
/// a standing sideways push and off its point, reads the same there as at its point: no estimate, so nothing to correct.
#[test]
fn the_observer_reads_nothing_of_a_standing_offset()
{
	let mut o = CascadeDhat::new([100.0, 100.0, 10.0], 0.2, DT as f32, 0.25, 0.1);
	(0..5000).for_each(|_| o.observe([0.0; 3], [0.7; 4]));
	assert_eq!(o.dhat(), [0.0; 3]);
}
