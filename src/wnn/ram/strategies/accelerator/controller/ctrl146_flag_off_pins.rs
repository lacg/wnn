//! CTRL-146 (ABI 90): the shape kinds and the waypoint-mission record are ADDITIVE.
//!
//!   (a) the figure-8 warp moved to ref_traj::time_warp verbatim: bit-identical to the ABI-89 body;
//!   (b) a record with no mission IS the TrackEpisode (the 7 floats, the crash), so every existing
//!       host's track_out is byte-identical;
//!   (c) MEASUREMENT ONLY, through the REAL scorers (the WNN's rollout_one_core and the rival's
//!       score_classical_baseline_core): the shape wire (host-built table + the mission record) against the
//!       SAME table passed as the ABI-89 5-tuple moves neither the score row nor the 7 tracking floats of any
//!       episode — it only appends the mission record;
//!   (d) the mission record is non-vacuous on a flown episode (WP0 settled by a tracking controller).

use crate::abi38_pins::{ics, ARM, ASYM, DT, EPS, G, INERTIA, KD, KT};
use crate::abi38_pins::{PID_ATT, PID_ATT_HZ, PID_HOVER_N, PID_LPF_HZ, PID_OUT_LIMIT_N, PID_RATE};
use crate::controller::WnnController;
use crate::ctrl101_phase_a_tests::{episodes, LEAD};
use crate::ctrl101_track_trace_tests::trained_student;
use crate::ctrl86_flag_off_pins::{LAG, ROTOR_DRAG};
use crate::ref_mission::MissionPlan;
use crate::ref_shape_spec::ShapeSpec;
use crate::ref_table::{ScorerRef, TrackEpisode, TRACK_SINK};
use crate::ref_traj::Fig8;
use crate::stage1::Stage1Cfg;
use crate::track_arg::TrackArg;

/// A short mission (3 waypoints, 0.5 s slots) so a debug-build scorer call stays fast.
fn plan() -> MissionPlan
{
	MissionPlan { slot_s: 0.5, transfer_s: 0.2, dwell_s: 0.05, radii: vec![0.15, 0.5], wps: vec![[0.0, 0.0], [0.15, 0.0], [0.15, 0.1]] }
}

const STEPS: usize = 1500;

fn bits(v: &[f64]) -> Vec<u64>
{
	v.iter().map(|x| x.to_bits()).collect()
}

/// The mission reference: armed = the shape wire (the host builds the table, arms the record); off = the
/// SAME table handed in as the ABI-89 5-tuple (no record).
fn mission_arg(armed: bool) -> TrackArg
{
	let spec = ShapeSpec::Waypoints(plan());
	let (steps, w0) = crate::track_pyapi::shape_steps(&spec, 1.0, DT as f64).unwrap();
	assert_eq!((steps, w0), (STEPS, 0));
	if armed
	{
		let lead_s = LEAD as f64 * DT as f64;
		let wire = crate::shape_wire::ShapeWire { dt: DT as f64, ramp_s: 1.0, lead_s, tail_s: 0.0, spec }.to_floats();
		return TrackArg { table: Vec::new(), lead: LEAD, per_episode: false, w0, crash_m: 1.0, shape: Some(wire) };
	}
	let (table, per_episode) = crate::track_pyapi::shape_tables(&spec, EPS, STEPS, DT as f64, LEAD, 1.0, 0).unwrap();
	(table, LEAD, per_episode, w0, 1.0).into()
}

pub(crate) fn stage1(armed: bool) -> Stage1Cfg
{
	let kw = Some(mission_arg(armed));
	episodes(crate::stage1::scorer_track(&kw, EPS, STEPS, "ctrl146 pin").unwrap())
}

/// (a) The ABI-89 Fig8::warp body, kept here as the pin.
fn warp_abi89(tr: f64, t: f64) -> (f64, f64, f64)
{
	if t >= tr
	{
		return (t - 0.5 * tr, 1.0, 0.0);
	}
	let tau = t / tr;
	let (t2, t3) = (tau * tau, tau * tau * tau);
	(tr * (t3 - 0.5 * t3 * tau), 3.0 * t2 - 2.0 * t3, 6.0 * (tau - t2) / tr)
}

#[test]
fn ctrl146_fig8_warp_is_the_abi89_body()
{
	for ramp in [0.0, 0.4, 1.0]
	{
		let f = Fig8::test(5.5, ramp).unwrap();
		for k in 0..5000
		{
			let t = k as f64 * 0.000_731;
			let (a, b) = (f.warp(t), warp_abi89(ramp, t));
			assert_eq!([a.0.to_bits(), a.1.to_bits(), a.2.to_bits()], [b.0.to_bits(), b.1.to_bits(), b.2.to_bits()], "ramp {ramp} t {t}");
		}
	}
}

/// (b) No mission: the record is the TrackEpisode, sample for sample, crash included.
#[test]
fn ctrl146_record_without_mission_is_the_track_episode()
{
	let tab = crate::ref_table::RefTable::build(&crate::ref_traj::RefTraj::Hold, 100, 0.001, 10).flat();
	let r = ScorerRef::from_kwargs(&tab, false, 1, 100, 10, 5, 1.0).unwrap();
	let (mut a, mut b) = (TrackEpisode::default(), r.record(0));
	for k in 1..=60usize
	{
		let d = [0.01 * k as f64, -0.003 * k as f64, 0.002];
		assert_eq!(a.sample(k, d, k > 5, 1.0), b.sample(k, d, k > 5, 1.0));
	}
	a.crash(61);
	b.crash(61);
	assert_eq!(bits(&a.flat()), bits(&b.flat()));
	assert!(b.crashed && b.flat().len() == TRACK_SINK);
}

/// rollout_one_core: (row, sink).
fn wnn(c: &WnnController, s1: &Stage1Cfg) -> (Vec<f64>, Vec<f64>)
{
	let (q0, w0) = ics();
	let mut cc = c.clone();
	let levels = cc.levels_per_motor();
	let mut sink = Vec::new();
	let row = crate::cpu_score::rollout_one_core(
		&mut cc, &q0, &w0, EPS, STEPS, DT, ARM, KT, KD, INERTIA, G, LAG, [0.0; 3],
		true, [0.0; 3], 0.0, 0.1, ASYM, 0.0107, 0.0, 0.0, 777,
		0.0, 0, 0, 0.2, levels, 4, None, None, None, 1.0, 0.4, None, Some(s1), None, None,
		Some(&mut sink), None, None,
	);
	(row.to_vec(), sink)
}

/// score_classical_baseline_core (MPCOF-est, teacher 4): (row, sink).
pub(crate) fn rival(s1: &Stage1Cfg, armed: bool) -> (Vec<f64>, Vec<f64>)
{
	let (q0, w0) = ics();
	let kw = Some(mission_arg(armed));
	let mut sink = Vec::new();
	let r = crate::dagger_train::score_classical_baseline_core(
		4, q0, w0, STEPS, 5.0,
		true, [0.0; 3], 0.0, 0.1, ASYM, 0.0107, 0.0, 0.0, 777, 0.0, 0, 0, 0.2,
		ARM, KT, KD, INERTIA, G, DT,
		PID_ATT, PID_RATE, PID_OUT_LIMIT_N, PID_HOVER_N, PID_ATT_HZ, PID_LPF_HZ,
		true, 2.0, 0.1,
		true, 0.0, vec![0.0; EPS], vec![0.0; EPS], s1.mass.clone(), vec![0.0; EPS],
		2.0, 1.0, 0.25,
		vec![0.0; EPS], vec![0.0; EPS], 1.0, 1.0, 40f64.to_radians(), 0.0,
		LAG, true, ROTOR_DRAG, true, 10,
		0, (0.0, 0.0), crate::stress_opts::StressKwargs::OFF, None, (0.0, None), None,
		None, false, None, &kw, crate::track_att_ref::TrackAttRef::Led, Some(&mut sink), None, None, None,
	)
	.expect("rival must score");
	(vec![r.0, r.1, r.2, r.3, r.4, r.5, r.6, r.7, r.8, r.9], sink)
}

/// The 7 tracking floats of every episode of a sink of `width` floats per episode.
fn base7(sink: &[f64], width: usize) -> Vec<f64>
{
	sink.chunks(width).flat_map(|e| e[..TRACK_SINK].to_vec()).collect()
}

/// (c) + (d): arming the mission is measurement only on both real scorers.
#[test]
fn ctrl146_mission_is_measurement_only_through_the_real_scorers()
{
	let width = TRACK_SINK + 3 * (2 + 2);
	let c = trained_student();
	let (off, on) = (stage1(false), stage1(true));
	let (r0, k0) = wnn(&c, &off);
	let (r1, k1) = wnn(&c, &on);
	assert_eq!(bits(&r0), bits(&r1), "the mission record moved the WNN row");
	assert_eq!((k0.len(), k1.len()), (EPS * TRACK_SINK, EPS * width));
	assert_eq!(bits(&k0), bits(&base7(&k1, width)), "the mission record moved the WNN tracking floats");
	let (p0, s0) = rival(&off, false);
	let (p1, s1) = rival(&on, true);
	assert_eq!(bits(&p0), bits(&p1), "the mission record moved the rival row");
	assert_eq!(bits(&s0), bits(&base7(&s1, width)), "the mission record moved the rival tracking floats");
	// (d) the MPCOF rival, a model-based tracker, settles WP0 (the origin, from its small IC offset) at
	// the loose radius in at least one episode — the record is not vacuous.
	let wp0_loose: Vec<f64> = s1.chunks(width).map(|e| e[TRACK_SINK + 1]).collect();
	assert!(wp0_loose.iter().any(|&t| t >= 0.0), "no episode settled WP0 within 0.5 m: {wp0_loose:?}");
}
