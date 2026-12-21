//! CTRL-172 (ABI 109): THE bit-exact home gate of FlightStackBatch. Driving OUR plant
//! (HomePlantBatch) through the flight stack — the truth exported, imported into the stack's shadow,
//! the command decided, the latency ring in the stack, the plant stepped outside — must reproduce the
//! scorers' rollouts BIT FOR BIT: every per-step trace row (TRUE position, velocity, attitude, the
//! commanded pwm, the held CTBR setpoint, the measured altitude input, the attitude error, the window
//! and verdict columns) of every episode, for the WNN (cpu_score::rollout_one_core) and for every
//! classical rival (dagger_train::score_classical_baseline_core): PID, LQI, MPCOF rows A, B, B88, C.
//! And THE trace scorer (trace_score.rs) on the stack's rows reproduces the WNN row's err / stable /
//! steady / pos / hold-pos and each rival episode's mean err and verdict.
//!
//! The plant carries the all-in perturbations the stack must split correctly: the per-episode plant
//! lag and inertia scale, control latency 8-12 ms (held by the stack, disarmed in the plant), lab
//! mocap, gusts, gyro noise + bias walk, accelerometer noise, observation delay and IMU dropout.

use crate::abi38_pins::{ics, ARM, ASYM, DT, EPS, G, INERTIA, KD, KT};
use crate::abi38_pins::{PID_ATT, PID_ATT_HZ, PID_HOVER_N, PID_LPF_HZ, PID_OUT_LIMIT_N, PID_RATE};
use crate::ctrl101_phase_a_tests::{episodes, LEAD};
use crate::ctrl103_flag_off_pins::{cfg_of, episodes_of, student_of, train, Combo, MOCAP};
use crate::ctrl86_flag_off_pins::{LAG, ROTOR_DRAG};
use crate::episode_arm::DistSpec;
use crate::flight_stack_batch::FlightStackBatch;
use crate::flight_stack_shared::{RivalStackParts, StackShared};
use crate::ref_table::RefTable;
use crate::ref_traj::{Fig8, RefTraj};
use crate::rival_probe::RivalProbe;
use crate::trace_score::{TraceEpisodeScore, EPISODE_SCORE_LEN};
use crate::track_trace::{TrackTrace, TRACE_ROW};

const SEED: u64 = 777;
const RIVAL_STEPS: usize = 600;
const RIVAL_W0: usize = 150;

fn bits(v: &[f64]) -> Vec<u64>
{
	v.iter().map(|x| x.to_bits()).collect()
}

/// The W2 weather of the gate: every sensor-state channel on (gust, gyro noise + bias walk, accel
/// noise, dropout / freeze, observation delay) plus wear and the D7 torque scale.
fn dist() -> DistSpec
{
	DistSpec {
		tau_bias: [1e-6, -1e-6, 0.0],
		gust_sigma: 2e-5,
		gust_tau_c: 0.1,
		motor_asym: ASYM,
		gyro_sigma: 0.0107,
		gyro_bias_walk: 3.88e-5,
		accel_sigma: 0.126,
		dropout_prob: 0.002,
		dropout_len_steps: 5,
		obs_delay_steps: 2,
		torque_scale_jitter: 0.2,
	}
}

/// Fly a stack on OUR plant through the batched API; (kept rows, episode scores).
fn fly_home(shared: StackShared, eps: &[usize]) -> (Vec<f64>, Vec<f64>)
{
	let steps = shared.steps;
	let mut fs = FlightStackBatch::from_shared(shared);
	fs.reset_core(eps, true).expect("reset");
	let mut plant = fs.home_plant_core();
	assert_eq!(bits(&fs.truth_core().iter().map(|v| *v as f64).collect::<Vec<_>>()), bits(&plant.truth_core().iter().map(|v| *v as f64).collect::<Vec<_>>()), "the stack's initial state is the plant's");
	for _ in 0..=steps
	{
		let x = plant.truth_core();
		let u = fs.act_core(&x).expect("act");
		if fs.done_core().iter().all(|d| *d)
		{
			break;
		}
		// The exported disturbance is the one the plant adds next (the foreign plant's dist_t).
		let (dw, dp) = (fs.disturbance_core(), plant.disturbance_core());
		for (w, u4) in u.chunks(4).enumerate()
		{
			if u4[0].is_finite()
			{
				assert_eq!(dw[3 * w..3 * w + 3].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), dp[3 * w..3 * w + 3].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "world {w}: exported disturbance torque");
			}
		}
		plant.step_core(&u).expect("plant step");
	}
	assert!(fs.done_core().iter().all(|d| *d), "every episode ended within steps + 1 calls");
	(fs.take_rows(), fs.take_scores())
}

fn first_diff(a: &[f64], b: &[f64]) -> String
{
	match a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits())
	{
		None => format!("lengths {} vs {}", a.len(), b.len()),
		Some(i) => format!("row {} col {}: stack {} vs scorer {}", i / TRACE_ROW, i % TRACE_ROW, a[i], b[i]),
	}
}

// ---------------------------------------------------------------------------------------------
// WNN
// ---------------------------------------------------------------------------------------------

fn wnn_gate(combo: Combo, what: &str)
{
	let cfg = cfg_of(combo);
	let (c, _) = train(&cfg, &student_of(combo));
	let mut s1 = episodes_of(combo, &cfg);
	// The all-in per-episode plant: lag T ~ U(0.16, 0.24) s, inertia ±20 %, latency 8-12 ms.
	s1.ep_motor_lag = crate::train_lag_range::scorer_episode_lags(Some((0.16, 0.24)), s1.plant.actuator(LAG), true, true, SEED, EPS, "ctrl172").unwrap();
	s1.ep_plant = crate::plant_jitter::scorer_episode_plant(0.2, Some((8.0, 12.0)), DT, true, true, SEED, EPS, "ctrl172").unwrap();
	s1.validate(EPS).expect("gate fixture");
	let steps = crate::ctrl103_flag_off_pins::SCORE_STEPS;
	let (q0, w0) = ics();
	let eps: Vec<usize> = (0..EPS).collect();
	let d = dist();
	let mut cc = c.clone();
	let levels = cc.levels_per_motor();
	let mut tr = TrackTrace::new(3, &eps);
	let row = crate::cpu_score::rollout_one_core(
		&mut cc, &q0, &w0, EPS, steps, DT, ARM, KT, KD, INERTIA, G, LAG, [0.0; 3],
		true, d.tau_bias, d.gust_sigma, d.gust_tau_c, d.motor_asym, d.gyro_sigma, d.gyro_bias_walk, d.accel_sigma, SEED,
		d.dropout_prob, d.dropout_len_steps, d.obs_delay_steps, d.torque_scale_jitter, levels, 4, None, None, None, 1.0, 0.4, None,
		Some(&s1), None, None, None, Some(&mut tr), None,
	);
	let want = tr.into_rows();
	let parts = crate::cpu_score::wnn_stack_parts(c, 3, &q0, &w0, EPS, steps, DT, [ARM, KT, KD], INERTIA, G, LAG, [0.0; 3], Some(d), SEED, Some(s1));
	let (got, scores) = fly_home(StackShared::from_wnn(parts).unwrap(), &eps);
	assert_eq!(got.len(), want.len(), "{what}: rows {} vs {}", got.len() / TRACE_ROW, want.len() / TRACE_ROW);
	assert!(bits(&got) == bits(&want), "{what}: {}", first_diff(&got, &want));
	// THE trace scorer on the stack's episodes == the scorer's aggregate row (same summation order).
	let (mut s_err, mut s_st, mut s_steady, mut s_pos, mut s_hold, mut n_hold) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
	for e in scores.chunks(1 + EPISODE_SCORE_LEN)
	{
		s_err += e[1];
		s_steady += e[2];
		s_pos += e[3];
		if e[4].is_finite()
		{
			s_hold += e[4];
			n_hold += 1;
		}
		s_st += e[5];
	}
	let n = EPS as f64;
	for (col, v) in [(1, s_err / n), (2, s_st / n), (5, s_steady / n), (13, s_pos / n), (17, crate::cpu_score::hold_mean(s_hold, n_hold))]
	{
		assert_eq!(v.to_bits(), row[col].to_bits(), "{what}: row[{col}] {} != trace-scored {v}", row[col]);
	}
	eprintln!("[ctrl172 gate] {what}: {} rows bit-exact, stable {:.2} err {:.3}° steady {:.3}° pos {:.4} m", got.len() / TRACE_ROW, row[2], row[1].to_degrees(), row[5].to_degrees(), row[13]);
}

#[test]
fn flight_stack_reproduces_the_wnn_scorer_hold()
{
	wnn_gate(Combo { track: false, alt_integral: 2, sensor: Some(&MOCAP) }, "WNN hold (pole3, mocap)");
}

#[test]
fn flight_stack_reproduces_the_wnn_scorer_figure8()
{
	wnn_gate(Combo { track: true, alt_integral: 1, sensor: Some(&MOCAP) }, "WNN figure-8 (pi, mocap)");
}

// ---------------------------------------------------------------------------------------------
// Rivals
// ---------------------------------------------------------------------------------------------

/// One classical rival configuration.
#[derive(Clone)]
struct Rival
{
	name: &'static str,
	teacher: u8,
	hold: usize,
	est: bool,
	probe: Option<RivalProbe>,
	model_lag: Option<f32>,
	alt_integral: u8,
}

fn rivals() -> Vec<Rival>
{
	let b = RivalProbe::measure_only().with_bias_comp();
	let b88 = RivalProbe::measure_only().with_mpc_weights(100.0, 0.125, 1.0).with_observer_gain(0.02).with_bias_comp();
	vec![
		Rival { name: "PID firmware cascade est-fed", teacher: 0, hold: 0, est: true, probe: None, model_lag: None, alt_integral: 0 },
		Rival { name: "LQI est-fed", teacher: 3, hold: 0, est: true, probe: None, model_lag: None, alt_integral: 0 },
		Rival { name: "MPCOF>rate row A est-fed", teacher: 4, hold: 10, est: true, probe: None, model_lag: None, alt_integral: 0 },
		Rival { name: "MPCOF>rate row B (bias comp) + alt-I", teacher: 4, hold: 10, est: true, probe: Some(b), model_lag: None, alt_integral: 1 },
		Rival { name: "MPCOF>rate row B88 (tuned) + alt-I", teacher: 4, hold: 10, est: true, probe: Some(b88), model_lag: Some(0.25), alt_integral: 1 },
		Rival { name: "MPCOF>rate row C oracle-fed", teacher: 4, hold: 10, est: false, probe: None, model_lag: None, alt_integral: 0 },
	]
}

fn track_kw(fig8: bool) -> crate::stage1::TrackKwarg
{
	fig8.then(|| {
		let flat = RefTable::build(&RefTraj::Fig8(Fig8::test(5.5, 0.4).unwrap()), RIVAL_STEPS, DT as f64, LEAD).flat();
		(flat, LEAD, false, RIVAL_W0, 1.0).into()
	})
}

/// score_classical_baseline_core on the all-in stage-2 episodes: (row, per-episode [err deg,
/// stable], trace rows) — or, with `stack`, the parsed configuration in the slot.
fn rival_call(r: &Rival, fig8: bool, trace_eps: Option<&[usize]>, stack: Option<&mut Option<RivalStackParts>>) -> (Vec<f64>, Vec<[f64; 2]>, Vec<f64>)
{
	let (q0, w0) = ics();
	let mass = episodes(None).mass;
	let d = dist();
	let kw = track_kw(fig8);
	let mut per_ep = Vec::new();
	let mut tr = trace_eps.map(|e| TrackTrace::new(0, e));
	let mut probe = r.probe.clone();
	let stress = crate::stress_opts::StressKwargs { model_motor_lag_s: r.model_lag, ..crate::stress_opts::StressKwargs::OFF };
	let x = crate::dagger_train::score_classical_baseline_core(
		r.teacher, q0, w0, RIVAL_STEPS, 5.0,
		true, d.tau_bias, d.gust_sigma, d.gust_tau_c, d.motor_asym, d.gyro_sigma, d.gyro_bias_walk, d.accel_sigma, SEED,
		d.dropout_prob, d.dropout_len_steps, d.obs_delay_steps, d.torque_scale_jitter,
		ARM, KT, KD, INERTIA, G, DT,
		PID_ATT, PID_RATE, PID_OUT_LIMIT_N, PID_HOVER_N, PID_ATT_HZ, PID_LPF_HZ,
		r.est, 2.0, 0.1,
		true, 0.0, vec![0.0; EPS], vec![0.0; EPS], mass, vec![0.0; EPS],
		2.0, 1.0, 0.25,
		vec![0.3, -0.2, 0.1, -0.4], vec![-0.1, 0.25, -0.3, 0.2], 1.0, 1.0, 40f64.to_radians(), 0.0,
		LAG, true, ROTOR_DRAG, true, r.hold,
		r.alt_integral, (0.0, 0.0), stress, Some((0.16, 0.24)), (0.2, Some((8.0, 12.0))), Some(&MOCAP[..]),
		probe.as_mut(), false, Some(&mut per_ep), &kw, crate::track_att_ref::TrackAttRef::Led,
		None, None, tr.as_mut(), stack,
	)
	.expect("rival call");
	(vec![x.0, x.1, x.2, x.3, x.4, x.5, x.6, x.7, x.8, x.9], per_ep, tr.map(TrackTrace::into_rows).unwrap_or_default())
}

fn rival_gate(fig8: bool)
{
	let eps: Vec<usize> = (0..EPS).collect();
	for r in rivals()
	{
		let what = format!("{} ({})", r.name, if fig8 { "figure-8" } else { "hold" });
		let (row, per_ep, want) = rival_call(&r, fig8, Some(&eps), None);
		let mut slot = None;
		let (nan_row, ..) = rival_call(&r, fig8, None, Some(&mut slot));
		assert!(nan_row.iter().all(|v| v.is_nan()), "{what}: the stack call must fly nothing");
		let shared = StackShared::from_rival(slot.expect("slot filled")).unwrap();
		let (got, scores) = fly_home(shared, &eps);
		assert_eq!(got.len(), want.len(), "{what}: rows {} vs {}", got.len() / TRACE_ROW, want.len() / TRACE_ROW);
		assert!(bits(&got) == bits(&want), "{what}: {}", first_diff(&got, &want));
		for (e, s) in scores.chunks(1 + EPISODE_SCORE_LEN).enumerate()
		{
			assert_eq!(s[0], e as f64, "{what}: episode order");
			assert_eq!(s[1].to_degrees().to_bits(), per_ep[e][0].to_bits(), "{what} ep {e}: trace-scored err vs the scorer's");
			assert_eq!(s[5], per_ep[e][1], "{what} ep {e}: verdict");
		}
		eprintln!("[ctrl172 gate] {what}: {} rows bit-exact, stable {:.2} err {:.3}° pos {:.4} m", got.len() / TRACE_ROW, row[0], row[1], row[4]);
	}
}

#[test]
fn flight_stack_reproduces_every_rival_hold()
{
	rival_gate(false);
}

#[test]
fn flight_stack_reproduces_every_rival_figure8()
{
	rival_gate(true);
}

/// The stack refuses a plant without translation (a foreign simulator flies a free body).
#[test]
fn flight_stack_needs_translation()
{
	let (q0, w0) = ics();
	let c = student_of(Combo { track: false, alt_integral: 0, sensor: None });
	let parts = crate::cpu_score::wnn_stack_parts(c, 0, &q0, &w0, EPS, 100, DT, [ARM, KT, KD], INERTIA, G, LAG, [0.0; 3], None, SEED, None);
	assert!(StackShared::from_wnn(parts).is_err_and(|e| e.contains("translation=True")));
}

/// The trace scorer's hold window starts at ceil(0.8·steps) (the scorers' tail_start).
#[test]
fn trace_scorer_tail_start()
{
	assert_eq!(TraceEpisodeScore::tail_start(500), 400);
	assert_eq!(TraceEpisodeScore::tail_start(10000), 8000);
	assert_eq!(TraceEpisodeScore::tail_start(7), 6);
}
