//! rival_probe.rs — (1) the probe is inert when off (bit-identity with the shipped
//! scorer), (2) its two options do what they say, (3) the `#[ignore]` VAL-unit sweeps
//! pre-registered in docs/ctrl_indi_teacher_spec.md §10.
//!
//! The sweeps read a fixture written by scripts/ctrl_indi_val_fixture.py: one text file
//! per val unit holding the EXACT arguments the shipped Python samplers hand
//! `score_classical_baseline` for the MPCOF>rate(h10) rival row (one `key v v v ...` line
//! per argument). The episode set is therefore the scorer's own — nothing is re-sampled
//! here. Run (one sweep at a time, niced, capped threads):
//!
//!   WNN_INDI_PROBE_FIXTURE=/tmp/ctrl_indi_probe/fixture RAYON_NUM_THREADS=4 nice -n 10 \
//!     cargo test -p ram_controller --lib --no-default-features --release \
//!     rival_probe_tests::val_sweep -- --ignored --nocapture --test-threads 1

use crate::rival_probe::{RivalProbe, RivalProbeReport, StudentAlphabet};
use std::collections::HashMap;

type Row = (f64, f64, f64, f64, f64, f64, f64, f64);

fn bits(t: Row) -> [u64; 8]
{
	[t.0, t.1, t.2, t.3, t.4, t.5, t.6, t.7].map(f64::to_bits)
}

/// The abi38 cascade-rival fixture (stage 2, L4C-like, est-fed, tilt reference).
fn small(teacher: u8, use_est: bool, probe: Option<&mut RivalProbe>) -> pyo3::PyResult<Row>
{
	use crate::abi38_pins::*;
	let (q0, w0) = ics();
	let s1 = stage2();
	crate::dagger_train::score_classical_baseline_probed(
		teacher, q0, w0, 600, 5.0,
		true, [0.0; 3], 0.0, 0.1, ASYM, 0.0107, 0.0, 0.0, 777, 0.0, 0, 0, 0.2,
		ARM, KT, KD, INERTIA, G, DT,
		PID_ATT, PID_RATE, PID_OUT_LIMIT_N, PID_HOVER_N, PID_ATT_HZ, PID_LPF_HZ,
		use_est, 2.0, 0.1,
		true, 0.0, s1.init_z.clone(), s1.init_vz.clone(), s1.mass.clone(), s1.collective_frac.clone(),
		2.0, 1.0, 0.25,
		s1.init_x.clone(), s1.init_y.clone(), 1.0, 1.0, 0.5236,
		0.20, true, 0.0, true, 10,
		0, (0.0, 0.0), crate::stress_opts::StressKwargs::OFF, None, (0.0, None), None, // alt_integral off; no per-episode lag; CTRL-89 jitter off
		probe, &None, None, None,
	)
	.map(crate::dagger_train::rival_first8)
}

/// Probe off ⇒ the shipped scorer, bit for bit — for both cascade rivals and both feeds.
#[test]
fn probe_off_is_the_shipped_scorer()
{
	for teacher in [0u8, 4]
	{
		for use_est in [false, true]
		{
			let shipped = small(teacher, use_est, None).unwrap();
			let mut p = RivalProbe::measure_only();
			let probed = small(teacher, use_est, Some(&mut p)).unwrap();
			assert_eq!(bits(shipped), bits(probed), "teacher {teacher} est {use_est}: a measure-only probe moved the score");
			let r = p.report();
			assert!(r.episodes > 0 && r.hold_abs.iter().all(|v| v.is_finite()), "{r:?}");
			if !use_est
			{
				assert_eq!(r.fed_bias_abs, [0.0; 2], "oracle-fed: the fed quaternion IS the truth");
			}
		}
	}
}

/// The shipped gain passed explicitly is the shipped scorer; another gain is not.
#[test]
fn observer_gain_override_reaches_the_teacher_and_only_when_asked()
{
	let shipped = small(4, true, None).unwrap();
	let mut same = RivalProbe::measure_only().with_observer_gain(crate::ctbr_mpcof::CTBR_MPC_L_GAIN);
	assert_eq!(bits(shipped), bits(small(4, true, Some(&mut same)).unwrap()));
	let mut fast = RivalProbe::measure_only().with_observer_gain(0.2);
	assert_ne!(bits(shipped), bits(small(4, true, Some(&mut fast)).unwrap()), "gain 0.2 changed nothing");
	// The firmware attitude stage has no observer: refused, not silently ignored.
	let mut pid = RivalProbe::measure_only().with_observer_gain(0.2);
	assert!(small(0, true, Some(&mut pid)).is_err());
	let mut bad = RivalProbe::measure_only().with_observer_gain(0.0);
	assert!(small(4, true, Some(&mut bad)).is_err());
}

/// Bias compensation needs an estimator-fed row, changes the flight, and its
/// prediction explains part of the fed attitude's bias.
#[test]
fn bias_compensation_is_est_only_and_tracks_the_bias()
{
	let mut oracle = RivalProbe::measure_only().with_bias_comp();
	assert!(small(4, false, Some(&mut oracle)).is_err(), "bias_comp on an oracle-fed row must be refused");
	let shipped = small(4, true, None).unwrap();
	let mut p = RivalProbe::measure_only().with_bias_comp();
	let comp = small(4, true, Some(&mut p)).unwrap();
	assert_ne!(bits(shipped), bits(comp));
	let r = p.report();
	assert!(
		r.comp_resid_abs[0] < r.fed_bias_abs[0] && r.comp_resid_abs[1] < r.fed_bias_abs[1],
		"the predictor does not reduce the fed bias: {r:?}"
	);
}

/// CTRL-103 (ABI 80, prereg prerequisite item 4): a row-B fixture carries the run's
/// `alt_integral` (scripts/ctrl_indi_val_fixture.py) and the probe flies it unless a Tweak
/// overrides; an absent key (every older fixture) is OFF.
#[test]
fn row_b_fixture_carries_alt_integral()
{
	let dir = std::env::temp_dir().join(format!("ctrl103_rowb_fixture_{}", std::process::id()));
	std::fs::create_dir_all(&dir).unwrap();
	let unit = |extra: &str| {
		let p = dir.join("unit_1.txt");
		std::fs::write(&p, format!("unit_seed 1.0
dist_seed 7
{extra}")).unwrap();
		Unit::load(&p, false)
	};
	assert_eq!(unit("").alt_integral(), 0, "an older fixture (no key) is off");
	assert_eq!(unit("alt_integral 0.0
").alt_integral(), 0);
	assert_eq!(unit("alt_integral 2.0
").alt_integral(), 2, "pole3");
	assert_eq!(unit("alt_integral 1.0
").alt_integral(), 1, "pi");
	assert!(std::panic::catch_unwind(|| unit("alt_integral 2.5
").alt_integral()).is_err(), "a non-mode refuses");
	assert_eq!(Tweak::default().alt_integral, None, "the default Tweak defers to the fixture");
	let _ = std::fs::remove_dir_all(&dir);
}

/// CTRL-119 (ABI 85): the row-B fixture keys `track_trace_eps` (a trace file beside the fixture)
/// and `track_att_ref` (0 led | 1 now). Absent keys (every older fixture) = no trace, led.
#[test]
fn row_b_fixture_carries_trace_and_att_ref()
{
	use crate::track_att_ref::TrackAttRef;
	let dir = std::env::temp_dir().join(format!("ctrl119_rowb_fixture_{}", std::process::id()));
	std::fs::create_dir_all(&dir).unwrap();
	let unit = |extra: &str| {
		let p = dir.join("unit_1.txt");
		std::fs::write(&p, format!("unit_seed 1.0\ndist_seed 7\ninit_qs {}\n{extra}", "1.0 0.0 0.0 0.0 ".repeat(4))).unwrap();
		Unit::load(&p, false)
	};
	assert!(unit("").new_trace().is_none(), "an older fixture (no key) traces nothing");
	assert_eq!(unit("").track_att_ref(), TrackAttRef::Led, "an older fixture (no key) is led");
	assert_eq!(unit("track_att_ref 0.0\n").track_att_ref(), TrackAttRef::Led);
	assert_eq!(unit("track_att_ref 1.0\n").track_att_ref(), TrackAttRef::Now);
	assert!(std::panic::catch_unwind(|| unit("track_att_ref 2.0\n").track_att_ref()).is_err(), "a non-mode refuses");
	assert!(std::panic::catch_unwind(|| unit("track_trace_eps 4.0\n").new_trace()).is_err(), "an episode out of range refuses");
	assert!(std::panic::catch_unwind(|| unit("track_trace_eps 1.5\n").new_trace()).is_err(), "a non-index refuses");
	let u = unit("track_trace_eps 0.0 3.0\n");
	let tr = u.new_trace().expect("asked");
	assert!(tr.wants(0) && tr.wants(3) && !tr.wants(1));
	// The file round-trips: raw little-endian f64, beside the fixture, named by row and unit.
	let p = u.trace_path("B");
	assert_eq!(p, dir.join("trace_rowB_unit_1.f64"));
	let _ = std::fs::remove_file(&p);
	u.write_trace("B", None);
	assert!(!p.exists(), "no trace asked, no file");
	u.write_trace("B", Some(tr));
	assert_eq!(std::fs::read(&p).unwrap().len(), 0, "an unflown trace writes an empty file");
	let _ = std::fs::remove_dir_all(&dir);
}

/// CTRL-146 (ABI 90): the row-B fixture's `track_shape` + `track_shape_ctl` lines become the SAME shape wire the
/// Python scorers pass (the host-built table = the builder's); the fixture's steps must be the shape's length;
/// a figure fixture (track_fig8) is unchanged.
#[test]
fn row_b_fixture_carries_a_shape()
{
	use crate::ref_shape_spec::ShapeSpec;
	let dir = std::env::temp_dir().join(format!("ctrl146_rowb_fixture_{}", std::process::id()));
	std::fs::create_dir_all(&dir).unwrap();
	let unit = |extra: &str| {
		let p = dir.join("unit_1.txt");
		std::fs::write(&p, format!("unit_seed 1.0\ndist_seed 7\naf_dt 0.01\ninit_qs {}\n{extra}", "1.0 0.0 0.0 0.0 ".repeat(4))).unwrap();
		Unit::load(&p, false)
	};
	let floats = |n: &str| ShapeSpec::parse(n).unwrap().to_floats().iter().map(|x| format!("{x:?}")).collect::<Vec<_>>().join(" ");
	let ctl = "track_shape_ctl 1.0 0.15 1.0\n";
	let u = unit(&format!("steps 3000.0\ntrack_shape {}\n{ctl}", floats("waypoints")));
	let t = u.track().expect("a shape fixture flies a reference");
	assert!(t.table.is_empty() && t.shape.is_some() && (t.lead, t.w0, t.per_episode) == (15, 0, false));
	let r = crate::stage1::scorer_track(&Some(t), 4, 3000, "fixture").unwrap().unwrap();
	assert!(r.has_mission());
	let (want, _) = crate::track_pyapi::track_shape_tables("waypoints", 4, 3000, 0.01, 0.15, 1.0, 0.0).unwrap();
	assert_eq!(r.flat(), want, "the fixture's reference is the builder's");
	let z = unit(&format!("steps 2100.0\ntrack_shape {}\n{ctl}", floats("zigzag")));
	let zr = crate::stage1::scorer_track(&z.track(), 4, 2100, "fixture").unwrap().unwrap();
	assert!(zr.per_episode() && !zr.has_mission());
	assert!(std::panic::catch_unwind(|| unit(&format!("steps 2999.0\ntrack_shape {}\n{ctl}", floats("waypoints"))).track()).is_err(), "wrong steps");
	assert!(unit("steps 100.0\n").track().is_none(), "no reference line: the hold task");
	let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------------
// The val-unit sweeps (ignored: minutes of CPU, need the fixture).
// ---------------------------------------------------------------------------------

pub(crate) struct Unit
{
	pub(crate) seed: u64,
	/// Parsed as an integer: a u64 seed does not survive an f64.
	dist_seed: u64,
	f: HashMap<String, Vec<f64>>,
	/// CTRL-119: the fixture file (a requested trace is written beside it).
	path: std::path::PathBuf,
}

impl Unit
{
	fn load(path: &std::path::Path, allow_test: bool) -> Unit
	{
		let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
		let mut f = HashMap::new();
		let mut dist_seed = None;
		for line in text.lines().filter(|l| !l.trim().is_empty())
		{
			let mut it = line.split_whitespace();
			let key = it.next().unwrap().to_string();
			if key == "dist_seed"
			{
				dist_seed = Some(it.next().unwrap().parse::<u64>().expect("dist_seed: not a u64"));
				continue;
			}
			let vals: Vec<f64> = it.map(|v| v.parse().unwrap_or_else(|_| panic!("{key}: bad number {v}"))).collect();
			f.insert(key, vals);
		}
		let seed = f["unit_seed"][0] as u64;
		// Report-only units never enter a tuning read (spec §10.1).
		assert!(allow_test || !(99990101..=99990400).contains(&seed), "unit {seed} is a TEST unit — refused");
		Unit { seed, dist_seed: dist_seed.expect("fixture has no dist_seed"), f, path: path.to_path_buf() }
	}

	pub(crate) fn v(&self, k: &str) -> &Vec<f64>
	{
		self.f.get(k).unwrap_or_else(|| panic!("fixture has no key {k}"))
	}

	pub(crate) fn s(&self, k: &str) -> f64
	{
		let v = self.v(k);
		assert_eq!(v.len(), 1, "{k} is not a scalar");
		v[0]
	}

	pub(crate) fn b(&self, k: &str) -> bool
	{
		self.s(k) != 0.0
	}

	pub(crate) fn v32(&self, k: &str) -> Vec<f32>
	{
		self.v(k).iter().map(|&x| x as f32).collect()
	}

	pub(crate) fn a32<const N: usize>(&self, k: &str) -> [f32; N]
	{
		let v = self.v32(k);
		v.try_into().unwrap_or_else(|_| panic!("{k}: wrong length"))
	}

	pub(crate) fn a64<const N: usize>(&self, k: &str) -> [f64; N]
	{
		self.v(k).clone().try_into().unwrap_or_else(|_| panic!("{k}: wrong length"))
	}

	/// CTRL-83 (ABI 66): the stress the fixture carries — each key present only when the
	/// Python row set it (a stressed CTRL-83 cell), so every older fixture is OFF.
	fn stress_kw(&self) -> crate::stress_opts::StressKwargs
	{
		let opt = |k: &str| self.f.get(k).map(|v| v[0] as f32);
		crate::stress_opts::StressKwargs {
			model_motor_lag_s: opt("model_motor_lag_s"),
			payload_step_s: opt("payload_step_s"),
			payload_mass_scale: opt("payload_mass_scale").unwrap_or(1.0),
		}
	}

	/// CTRL-83 cell `all` (ABI 69): the per-episode plant-lag range `train_motor_lag_range lo hi`,
	/// present only when the Python row set it — every older fixture flies the fixed lag.
	fn ep_lag_range(&self) -> Option<(f32, f32)>
	{
		self.f.get("train_motor_lag_range").map(|v| {
			assert_eq!(v.len(), 2, "train_motor_lag_range: expected lo hi");
			(v[0] as f32, v[1] as f32)
		})
	}

	/// CTRL-89 (ABI 70): the plant jitter the fixture carries (inertia_jitter, control_latency_ms)
	/// — written by rowb.py / ctrl_indi_val_fixture.py from the stressed config's stress_kwargs()
	/// (control_latency_ms only when set); absent keys ⇒ OFF, so every older fixture is the
	/// ABI-68 row.
	fn jitter_kw(&self) -> (f32, Option<(f32, f32)>)
	{
		let j = self.f.get("inertia_jitter").map_or(0.0, |v| v[0] as f32);
		let lat = self.f.get("control_latency_ms").map(|v| {
			assert_eq!(v.len(), 2, "control_latency_ms needs (lo, hi) ms");
			(v[0] as f32, v[1] as f32)
		});
		(j, lat)
	}

	/// CTRL-103 (ABI 80): the altitude integrator mode the fixture carries (`alt_integral` —
	/// scripts/ctrl_indi_val_fixture.py writes the run's EpisodeConfig.alt_integral_kwargs(),
	/// else the scorer's default 0); an absent key is OFF, so every older fixture is the
	/// ABI-79 row. A Tweak's explicit mode overrides it.
	fn alt_integral(&self) -> u8
	{
		self.f.get("alt_integral").map_or(0, |v| {
			let m = v[0];
			assert!(m == m.trunc() && (0.0..=2.0).contains(&m), "alt_integral: expected 0, 1 or 2, got {m}");
			m as u8
		})
	}

	/// CTRL-100 (ABI 75): the position sensor the fixture carries (`pos_sensor` + the
	/// pos_sensor::POS_SENSOR_KW_LEN values) — written from EpisodeConfig.stress_kwargs() only
	/// when set, so every older fixture flies the truth (the ABI-74 row).
	fn pos_sensor(&self) -> Option<Vec<f32>>
	{
		self.f.get("pos_sensor").map(|v| v.iter().map(|&x| x as f32).collect())
	}

	fn episodes(&self) -> usize
	{
		self.v("init_qs").len() / 4
	}

	/// CTRL-117 (ABI 85): the G5 tracking attitude-error reference the fixture carries
	/// (`track_att_ref 0|1` = led | now, indi_fixture.line's encoding); absent ⇒ led (every older
	/// fixture, the ABI-84 row).
	fn track_att_ref(&self) -> crate::track_att_ref::TrackAttRef
	{
		match self.f.get("track_att_ref").map(|v| v[0])
		{
			None => crate::track_att_ref::TrackAttRef::Led,
			Some(x) if x == 0.0 => crate::track_att_ref::TrackAttRef::Led,
			Some(x) if x == 1.0 => crate::track_att_ref::TrackAttRef::Now,
			Some(x) => panic!("track_att_ref: expected 0 (led) or 1 (now), got {x}"),
		}
	}

	/// CTRL-119 (ABI 85): a trace buffer when the fixture asks for one (`track_trace_eps e…`,
	/// 1..=32 episode indices); absent ⇒ None (every older fixture: no trace, nothing written).
	fn new_trace(&self) -> Option<crate::track_trace::TrackTrace>
	{
		let eps: Vec<usize> = self.f.get("track_trace_eps")?.iter().map(|&e| {
			assert!(e >= 0.0 && e == e.trunc(), "track_trace_eps: {e} is not an episode index");
			e as usize
		}).collect();
		crate::track_trace::TrackTrace::validate_eps(&eps, self.episodes(), "row-B fixture").unwrap_or_else(|e| panic!("unit {}: {e}", self.seed));
		Some(crate::track_trace::TrackTrace::new(0, &eps))
	}

	/// Where row `row`'s trace of this unit goes: beside the fixture file.
	fn trace_path(&self, row: &str) -> std::path::PathBuf
	{
		self.path.with_file_name(format!("trace_row{row}_unit_{}.f64", self.seed))
	}

	/// Write a requested trace (raw little-endian f64, TRACE_ROW per row); None writes nothing.
	fn write_trace(&self, row: &str, trace: Option<crate::track_trace::TrackTrace>)
	{
		let Some(tr) = trace else { return };
		let rows = tr.into_rows();
		let bytes: Vec<u8> = rows.iter().flat_map(|x| x.to_le_bytes()).collect();
		let p = self.trace_path(row);
		std::fs::write(&p, bytes).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
		println!("[trace] row {row} unit {} rows {} -> {}", self.seed, rows.len() / crate::track_trace::TRACE_ROW, p.display());
	}

	fn score(&self, use_est: bool, probe: Option<&mut RivalProbe>) -> Row
	{
		self.score_tweaked(use_est, Tweak::default(), probe)
	}

	/// CTRL-101 (ABI 78): the fixture's TEST reference `track_fig8 T ramp_s lead_s crash_m`
	/// (written by logs/controller/ctrl101/track.py), as the scorers' `track` kwarg: the table
	/// from the Rust builder (phase 0, d = +1, no rotation), window start = the ramp. None when
	/// the line is absent (every older fixture: the hold task).
	fn track(&self) -> crate::stage1::TrackKwarg
	{
		if let Some(t) = self.track_shape()
		{
			return Some(t);
		}
		let v = self.f.get("track_fig8")?;
		assert_eq!(v.len(), 4, "track_fig8: expected T ramp_s lead_s crash_m");
		let (steps, dt) = (self.s("steps") as usize, self.s("af_dt"));
		let table = crate::track_pyapi::track_reference_table(v[0], steps, dt, v[2], v[1], 0.0, 1.0, 0.0, 0.0).expect("track_fig8 table");
		let lead = crate::ref_table::RefTable::lead_steps(v[2], dt).expect("lead");
		Some((table, lead, false, (v[1] / dt).round() as usize, v[3]).into())
	}

	/// CTRL-146 (ABI 90): the fixture's SHAPE reference — `track_shape <wire floats>` (ShapeSpec::to_floats,
	/// written by wnn.control_bench.scoring.track via track_shape_floats) + `track_shape_ctl ramp_s lead_s crash_m`
	/// — as the SAME shape wire the Python scorers pass (shape_wire.rs: the host builds one shared table or one per
	/// flown episode, and arms the mission record for a waypoint mission). None when the line is absent.
	fn track_shape(&self) -> crate::stage1::TrackKwarg
	{
		let spec = crate::ref_shape_spec::ShapeSpec::from_floats(self.f.get("track_shape")?).expect("track_shape wire");
		let c = self.f.get("track_shape_ctl").expect("track_shape needs track_shape_ctl ramp_s lead_s crash_m");
		assert_eq!(c.len(), 3, "track_shape_ctl: expected ramp_s lead_s crash_m");
		let (steps, dt) = (self.s("steps") as usize, self.s("af_dt"));
		let (want, w0) = crate::track_pyapi::shape_steps(&spec, c[0], dt).expect("shape steps");
		assert_eq!(steps, want, "track_shape: the fixture's steps must be the shape's TEST length");
		let lead = crate::ref_table::RefTable::lead_steps(c[1], dt).expect("lead");
		let per_episode = spec.per_episode();
		let wire = crate::shape_wire::ShapeWire { dt, ramp_s: c[0], lead_s: c[1], tail_s: 0.0, spec }.to_floats();
		Some(crate::track_arg::TrackArg { table: Vec::new(), lead, per_episode, w0, crash_m: c[2], shape: Some(wire) })
	}

	/// CTRL-146: where row `row`'s per-episode sinks of ALL units go (raw little-endian f64, unit-seed order,
	/// 7 tracking floats [+ the mission record] per episode): beside the fixture files.
	fn sink_path(&self, row: &str) -> std::path::PathBuf
	{
		self.path.with_file_name(format!("sink_row{row}.f64"))
	}

	/// The same row with the TASK changed (position-loop ω_n, episode length) — the
	/// what-ifs of docs/ctrl_gap_after_block9.md §C. Default = the fixture's own values.
	fn score_tweaked(&self, use_est: bool, tw: Tweak, probe: Option<&mut RivalProbe>) -> Row
	{
		self.score_full(use_est, tw, probe, &None, None, None, None)
	}

	/// score_tweaked with the CTRL-101 reference + per-episode tracking sink.
	fn score_full(
		&self,
		use_est: bool,
		tw: Tweak,
		probe: Option<&mut RivalProbe>,
		track: &crate::stage1::TrackKwarg,
		sink: Option<&mut Vec<f64>>,
		fail: Option<&mut crate::track_fail::TrackFailAcc>,
		trace: Option<&mut crate::track_trace::TrackTrace>,
	) -> Row
	{
		crate::dagger_train::score_classical_baseline_core(
			tw.teacher.unwrap_or(4),
			self.v32("init_qs"),
			self.v32("init_omegas"),
			tw.steps.unwrap_or(self.s("steps") as usize),
			self.s("stable_deg"),
			self.b("dist_enabled"),
			self.a32("dist_tau_bias"),
			self.s("dist_gust_sigma") as f32,
			self.s("dist_gust_tau_c") as f32,
			self.a32("dist_motor_asym"),
			self.s("dist_gyro_sigma") as f32,
			self.s("dist_gyro_bias_walk") as f32,
			self.s("dist_accel_sigma") as f32,
			self.dist_seed,
			self.s("dist_dropout_prob") as f32,
			self.s("dist_dropout_len_steps") as u32,
			self.s("dist_obs_delay_steps") as u32,
			self.s("dist_torque_scale_jitter") as f32,
			self.s("af_arm_length") as f32,
			self.s("af_k_thrust") as f32,
			self.s("af_k_drag") as f32,
			self.a32("af_inertia"),
			self.s("af_gravity") as f32,
			self.s("af_dt") as f32,
			self.a64("af_pid_att"),
			self.a64("af_pid_rate"),
			self.s("af_pid_out_limit_n"),
			self.s("af_pid_hover_n"),
			self.s("af_pid_attitude_hz"),
			self.s("af_pid_lpf_hz"),
			use_est,
			self.s("est_kp"),
			self.s("est_ki"),
			self.b("translation"),
			self.s("s1_target_altitude") as f32,
			self.v32("s1_init_z"),
			self.v32("s1_init_vz"),
			self.v32("s1_mass"),
			self.v32("s1_collective_frac"),
			self.s("alt_pd_omega"),
			self.s("alt_pd_zeta"),
			self.s("alt_pd_max_delta"),
			self.v32("s2_init_x"),
			self.v32("s2_init_y"),
			tw.pos_omega_n.unwrap_or(self.s("pos_omega_n")),
			self.s("pos_zeta"),
			self.s("pos_max_tilt_rad"),
			self.f.get("teacher_pos_omega").map_or(0.0, |v| v[0]),   // CTRL-152 (ABI 97): the fixture's flown ω, absent ⇒ 0 (ABI 96)
			self.s("motor_lag_s") as f32,
			self.b("imu_specific_force"),
			self.s("rotor_drag") as f32,
			self.b("att_err_tilt_ref"),
			self.s("ctbr_outer_hold") as usize,
			tw.alt_integral.unwrap_or_else(|| self.alt_integral()), (0.0, 0.0), tw.stress.unwrap_or_else(|| self.stress_kw()), self.ep_lag_range(), self.jitter_kw(), self.pos_sensor().as_deref(),
			probe, false, None, track, self.track_att_ref(), sink, fail, trace, None,
		)
		.map(crate::dagger_train::rival_first8)
		.unwrap_or_else(|e| panic!("unit {}: {e}", self.seed))
	}
}

#[derive(Clone, Copy, Default)]
struct Tweak
{
	pos_omega_n: Option<f64>,
	steps: Option<usize>,
	/// Block 10 L3: the altitude integrator mode (0 off, 1 pi, 2 pole3; None = the fixture's
	/// own `alt_integral`, CTRL-103) and the teacher (None = MPCOF, Some(0) = the firmware PID
	/// cascade).
	alt_integral: Option<u8>,
	teacher: Option<u8>,
	/// CTRL-101: a stress override (the CTRL-88 tuned row's design lag); None = the fixture's.
	stress: Option<crate::stress_opts::StressKwargs>,
}

pub(crate) fn units() -> Vec<Unit>
{
	let u = units_from("WNN_INDI_PROBE_FIXTURE", false);
	assert_eq!(u.len(), 20, "the pre-registration names 20 val units, found {}", u.len());
	u
}

fn units_from(var: &str, allow_test: bool) -> Vec<Unit>
{
	let dir = std::env::var(var).unwrap_or_else(|_| panic!("set {var} to the fixture directory"));
	units_in(std::path::Path::new(&dir), allow_test)
}

fn units_in(dir: &std::path::Path, allow_test: bool) -> Vec<Unit>
{
	let mut paths: Vec<_> = std::fs::read_dir(dir)
		.unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
		.map(|e| e.unwrap().path())
		.filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("unit_")))
		.collect();
	paths.sort();
	paths.iter().map(|p| Unit::load(p, allow_test)).collect()
}

/// One arm on every unit: per-unit (row, report), units in parallel.
fn fly(units: &[Unit], use_est: bool, make: &(dyn Fn() -> RivalProbe + Sync)) -> Vec<(Row, RivalProbeReport)>
{
	fly_tweaked(units, use_est, Tweak::default(), make)
}

/// `fly` with the CTRL-110 track-fail sink: (per-unit (row, report), total [lost, episodes], and the CTRL-114
/// literature sums [n_succ, Σtilt, Σtilt_succ, Σpos_succ] totalled over the units — sums of per-episode means).
/// CTRL-119: a unit whose fixture asks for a trace writes row `row`'s trace beside it.
fn fly_track_fail(units: &[Unit], row: &str, use_est: bool, make: &(dyn Fn() -> RivalProbe + Sync)) -> (Vec<(Row, RivalProbeReport)>, [f64; 2], [f64; 4])
{
	use rayon::prelude::*;
	let per: Vec<((Row, RivalProbeReport), [f64; 2], [f64; 4])> = units
		.par_iter()
		.map(|u| {
			let mut p = make();
			let mut f = crate::track_fail::TrackFailAcc::new(crate::track_fail::TRACK_FAIL_M);
			let mut tr = u.new_trace();
			let r = u.score_full(use_est, Tweak::default(), Some(&mut p), &None, None, Some(&mut f), tr.as_mut());
			u.write_trace(row, tr);
			((r, p.report()), f.flat(), f.lit_flat())
		})
		.collect();
	let lost = per.iter().fold([0.0, 0.0], |acc, (_, f, _)| [acc[0] + f[0], acc[1] + f[1]]);
	let lit = per.iter().fold([0.0; 4], |acc, (_, _, l)| [acc[0] + l[0], acc[1] + l[1], acc[2] + l[2], acc[3] + l[3]]);
	(per.into_iter().map(|(r, _, _)| r).collect(), lost, lit)
}

fn fly_tweaked(units: &[Unit], use_est: bool, tw: Tweak, make: &(dyn Fn() -> RivalProbe + Sync)) -> Vec<(Row, RivalProbeReport)>
{
	use rayon::prelude::*;
	units
		.par_iter()
		.map(|u| {
			let mut p = make();
			let r = u.score_tweaked(use_est, tw, Some(&mut p));
			(r, p.report())
		})
		.collect()
}

fn print_position_table(title: &str, units: &[Unit], arms: &[Arm])
{
	println!("\n{title}");
	println!("| arm | stable % | err ° | steady ° | pos m | fails | pos at start m | fifth 1 | fifth 2 | fifth 3 | fifth 4 | fifth 5 (hold) | pos at end m | mean abs dx / dy / dz m | hold abs dx / dy / dz m | hold speed m/s |");
	println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
	for a in arms
	{
		let pu = &a.per_unit;
		let fails: usize = pu.iter().zip(units).map(|((r, _), u)| ((1.0 - r.0) * u.episodes() as f64).round() as usize).sum();
		let m = |f: &dyn Fn(&RivalProbeReport) -> f64| mean(pu.iter().map(|(_, p)| f(p)));
		println!(
			"| {} | {:.2} | {:.3} | {:.3} | {:.3} | {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} / {:.3} / {:.3} | {:.3} / {:.3} / {:.3} | {:.3} |",
			a.name,
			100.0 * mean(pu.iter().map(|(r, _)| r.0)),
			mean(pu.iter().map(|(r, _)| r.1)),
			mean(pu.iter().map(|(r, _)| r.2)),
			mean(pu.iter().map(|(r, _)| r.4)),
			fails,
			m(&|p| p.pos_first_last[0]),
			m(&|p| p.pos_fifths[0]),
			m(&|p| p.pos_fifths[1]),
			m(&|p| p.pos_fifths[2]),
			m(&|p| p.pos_fifths[3]),
			m(&|p| p.pos_fifths[4]),
			m(&|p| p.pos_first_last[1]),
			m(&|p| p.abs_xyz[0]),
			m(&|p| p.abs_xyz[1]),
			m(&|p| p.abs_xyz[2]),
			m(&|p| p.hold_abs_xyz[0]),
			m(&|p| p.hold_abs_xyz[1]),
			m(&|p| p.hold_abs_xyz[2]),
			m(&|p| p.hold_speed),
		);
	}
}

struct Arm
{
	name: String,
	per_unit: Vec<(Row, RivalProbeReport)>,
}

fn mean(v: impl Iterator<Item = f64>) -> f64
{
	let x: Vec<f64> = v.collect();
	x.iter().sum::<f64>() / x.len() as f64
}

fn print_table(title: &str, units: &[Unit], arms: &[Arm], control: usize)
{
	println!("\n{title}");
	println!("| arm | stable % | err ° | steady ° | pos m | fails /{} | Δ steady vs shipped ° | units better/worse | hold roll ° | hold pitch ° | hold yaw ° | fed bias r/p ° | after comp r/p ° |", units.iter().map(Unit::episodes).sum::<usize>());
	println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|");
	let ctl = &arms[control].per_unit;
	for a in arms
	{
		let pu = &a.per_unit;
		let fails: usize = pu.iter().zip(units).map(|((r, _), u)| ((1.0 - r.0) * u.episodes() as f64).round() as usize).sum();
		let d: Vec<f64> = pu.iter().zip(ctl).map(|((r, _), (c, _))| r.2 - c.2).collect();
		let (better, worse) = (d.iter().filter(|&&x| x < 0.0).count(), d.iter().filter(|&&x| x > 0.0).count());
		let deg = |f: &dyn Fn(&RivalProbeReport) -> f64| mean(pu.iter().map(|(_, p)| f(p))).to_degrees();
		println!(
			"| {} | {:.2} | {:.3} | {:.3} | {:.3} | {} | {:+.3} | {}/{} | {:.3} | {:.3} | {:.3} | {:.2} / {:.2} | {:.2} / {:.2} |",
			a.name,
			100.0 * mean(pu.iter().map(|(r, _)| r.0)),
			mean(pu.iter().map(|(r, _)| r.1)),
			mean(pu.iter().map(|(r, _)| r.2)),
			mean(pu.iter().map(|(r, _)| r.4)),
			fails,
			mean(d.iter().copied()),
			better,
			worse,
			deg(&|p| p.hold_abs[0]),
			deg(&|p| p.hold_abs[1]),
			deg(&|p| p.hold_abs[2]),
			deg(&|p| p.fed_bias_abs[0]),
			deg(&|p| p.fed_bias_abs[1]),
			deg(&|p| p.comp_resid_abs[0]),
			deg(&|p| p.comp_resid_abs[1]),
		);
	}
}

/// Gate before any reading (spec §10.1): on the first unit, (a) a measure-only probe is
/// the unprobed scorer bit for bit, (b) the unprobed est-fed row equals what the
/// INSTALLED wheel returned for the same arguments when the fixture was written.
fn self_check(units: &[Unit])
{
	let u = &units[0];
	let shipped = u.score(true, None);
	let mut p = RivalProbe::measure_only();
	assert_eq!(bits(shipped), bits(u.score(true, Some(&mut p))), "measure-only probe moved the score");
	let want = u.v("expect_est_row");
	let got = [shipped.0, shipped.1, shipped.2, shipped.4];
	for i in 0..4
	{
		assert!(
			(got[i] - want[i]).abs() <= 1e-9 * want[i].abs().max(1.0),
			"unit {}: this build {got:?} vs the installed wheel {want:?} — the fixture does not reproduce the shipped rival row",
			u.seed
		);
	}
	println!("[self-check] unit {} est-fed shipped row reproduces the installed wheel: stable {:.4} err {:.4}° steady {:.4}° pos {:.4} m", u.seed, got[0], got[1], got[2], got[3]);
}

/// Spec §10.2 + §10.3 in one pass (the shipped est-fed row is flown once and shared).
#[test]
#[ignore = "val-unit sweep: needs WNN_INDI_PROBE_FIXTURE; minutes of CPU"]
fn val_sweep()
{
	let units = units();
	self_check(&units);
	const GAINS: [f64; 7] = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5];
	assert_eq!(GAINS[2], crate::ctbr_mpcof::CTBR_MPC_L_GAIN, "the control arm must be the shipped gain");
	for (feed, use_est) in [("est-fed", true), ("oracle-fed", false)]
	{
		let arms: Vec<Arm> = GAINS
			.iter()
			.map(|&l| Arm {
				name: format!("l = {l} (τ = {:.0} ms){}", 1.0 / l, if l == GAINS[2] { " SHIPPED" } else { "" }),
				per_unit: fly(&units, use_est, &move || RivalProbe::measure_only().with_observer_gain(l)),
			})
			.collect();
		print_table(&format!("STAGE −1 — observer speed, MPCOF>rate(h10), {feed}, VAL (20 units × 100 episodes)"), &units, &arms, 2);
		if use_est
		{
			let arms = vec![
				Arm { name: "MPCOF>rate(h10) est-fed SHIPPED".into(), per_unit: fly(&units, true, &RivalProbe::measure_only) },
				Arm { name: "MPCOF>rate(h10) est-fed + bias compensation".into(), per_unit: fly(&units, true, &|| RivalProbe::measure_only().with_bias_comp()) },
				Arm { name: "MPCOF>rate(h10) oracle-fed (bound, not a rival)".into(), per_unit: fly(&units, false, &RivalProbe::measure_only) },
				// POST HOC (added after the pre-registered arms were read; spec §11.3).
				Arm { name: "POST HOC: est-fed + bias compensation + l = 0.05".into(), per_unit: fly(&units, true, &|| RivalProbe::measure_only().with_bias_comp().with_observer_gain(0.05)) },
			];
			print_table("F1 — bias-compensated MPCOF, VAL (20 units × 100 episodes)", &units, &arms, 0);
		}
	}
}

/// Spec §12 (N2, Luiz 14/11/2026): the ONE look at the 35 test units for the
/// bias-compensated MPCOF rival. Three arms, fixed; arm 1 must reproduce the published
/// row before anything else is read. Guarded by its own fixture variable so the val
/// sweep can never pick test units up.
#[test]
#[ignore = "REPORT-ONLY one-shot on the 35 test units (spec §12): needs WNN_INDI_TEST_CONFIRM_FIXTURE"]
fn test_confirmation_bias_compensated_mpcof()
{
	let units = units_from("WNN_INDI_TEST_CONFIRM_FIXTURE", true);
	let seeds: Vec<u64> = units.iter().map(|u| u.seed).collect();
	assert_eq!(seeds, (99990101..=99990135).collect::<Vec<u64>>(), "exactly the 35 published test units");
	self_check(&units);
	let shipped = Arm { name: "MPCOF>rate(h10) est-fed SHIPPED".into(), per_unit: fly(&units, true, &RivalProbe::measure_only) };
	let (err, steady, pos) = (
		mean(shipped.per_unit.iter().map(|(r, _)| r.1)),
		mean(shipped.per_unit.iter().map(|(r, _)| r.2)),
		mean(shipped.per_unit.iter().map(|(r, _)| r.4)),
	);
	let stable = mean(shipped.per_unit.iter().map(|(r, _)| r.0));
	// docs/ctrl48_fixed_scorer_table.md: 100.0 / 1.35 / 0.68 / 0.341 (0 fails).
	assert!(
		stable == 1.0 && (err - 1.35).abs() < 0.005 && (steady - 0.68).abs() < 0.005 && (pos - 0.341).abs() < 0.0005,
		"the shipped row does not reproduce the published rival: {stable} / {err:.4} / {steady:.4} / {pos:.4} — STOP"
	);
	let arms = vec![
		shipped,
		Arm { name: "MPCOF>rate(h10) est-fed + bias compensation".into(), per_unit: fly(&units, true, &|| RivalProbe::measure_only().with_bias_comp()) },
		Arm { name: "MPCOF>rate(h10) oracle-fed (bound, not a rival)".into(), per_unit: fly(&units, false, &RivalProbe::measure_only) },
	];
	print_table("N2 — bias-compensated MPCOF, TEST (35 units × 100 episodes), one shot", &units, &arms, 0);
}

/// docs/ctrl48_stress_test_plan.md, Result gap (Luiz 15/11/2026): the equal-information
/// MPCOF comparator (est-fed + bias compensation) on the SAME 300 test units × 100
/// episodes the stress test scored — REPORT-ONLY, one shot, nothing tuned. The fixture is
/// scripts/ctrl_indi_val_fixture.py --units test on a stress-test log (its --test-seeds
/// = 99990101..99990400). Arm 1 (no bias compensation) must reproduce the stress test's
/// MPCOF row (5/30000 fails, err 1.396°, steady 0.697°, pos 0.340 m) before anything else
/// is read.
#[test]
#[ignore = "REPORT-ONLY one-shot on the 300 stress-test units: needs WNN_STRESS_MPCOF_FIXTURE"]
fn stress_units_bias_compensated_mpcof()
{
	let units = units_from("WNN_STRESS_MPCOF_FIXTURE", true);
	let seeds: Vec<u64> = units.iter().map(|u| u.seed).collect();
	assert_eq!(seeds, (99990101..=99990400).collect::<Vec<u64>>(), "exactly the 300 stress-test units");
	assert!(units.iter().all(|u| u.episodes() == 100), "100 episodes per unit");
	self_check(&units);
	let shipped = Arm { name: "MPCOF>rate(h10) est-fed, no bias comp (stress-test row)".into(), per_unit: fly(&units, true, &RivalProbe::measure_only) };
	let fails = |a: &Arm| -> usize { a.per_unit.iter().zip(&units).map(|((r, _), u)| ((1.0 - r.0) * u.episodes() as f64).round() as usize).sum() };
	let m = |a: &Arm, f: &dyn Fn(&Row) -> f64| mean(a.per_unit.iter().map(|(r, _)| f(r)));
	let (f0, err, steady, pos) = (fails(&shipped), m(&shipped, &|r| r.1), m(&shipped, &|r| r.2), m(&shipped, &|r| r.4));
	println!("[sanity] no-bias-comp row: {f0}/30000 fails, err {err:.4}, steady {steady:.4}, pos {pos:.4} (stress test: 5/30000, 1.396, 0.697, 0.340)");
	// The stress-test means average per-unit rows PRINTED at 0.01° / 0.001 m, so the
	// aggregate gate allows that rounding; the per-unit rows ([unit] lines) are checked
	// against the stress logs at their printed precision outside the test.
	for ((r, _), u) in shipped.per_unit.iter().zip(&units)
	{
		println!("[unit] {} {:.1} {:.2} {:.2} {:.3}", u.seed, 100.0 * r.0, r.1, r.2, r.4);
	}
	assert!(
		f0 == 5 && (err - 1.396).abs() < 0.003 && (steady - 0.697).abs() < 0.003 && (pos - 0.340).abs() < 0.001,
		"the no-bias-comp row does not reproduce the stress test — the units or episodes differ: STOP"
	);
	let arms = vec![shipped, Arm { name: "MPCOF>rate(h10) est-fed + bias compensation (COMPARATOR)".into(), per_unit: fly(&units, true, &|| RivalProbe::measure_only().with_bias_comp()) }];
	print_table("Stress gap — equal-information MPCOF on the 300 stress-test TEST units × 100 episodes, one shot", &units, &arms, 0);
	print_position_table("Stress gap — position (hold = the last fifth, t >= 0.8·steps)", &units, &arms);
	for a in &arms
	{
		println!("[result] {}: fails {}/{} stable {:.4} err {:.4} steady {:.4} pos {:.4} pos_hold {:.4} dz_hold {:.4}",
			a.name, fails(a), units.len() * 100, 100.0 * m(a, &|r| r.0), m(a, &|r| r.1), m(a, &|r| r.2), m(a, &|r| r.4),
			mean(a.per_unit.iter().map(|(_, p)| p.pos_fifths[4])), mean(a.per_unit.iter().map(|(_, p)| p.hold_abs_xyz[2])));
	}
}

/// docs/ctrl48_block10_2x2_prereg.md, "L3 reference rows" (Luiz 15/11/2026): the three
/// MPCOF reference rows re-scored ONCE with the altitude integrator (pole3) on the 35
/// standard TEST units — REPORT-ONLY context for the L3 arms, nothing tuned. Gate: with
/// the integrator off, all three rows reproduce the published ones before pole3 is read.
#[test]
#[ignore = "REPORT-ONLY one-shot on the 35 test units: needs WNN_L3_REF_FIXTURE"]
fn test_units_reference_rows_alt_integral_pole3()
{
	let units = units_from("WNN_L3_REF_FIXTURE", true);
	let seeds: Vec<u64> = units.iter().map(|u| u.seed).collect();
	assert_eq!(seeds, (99990101..=99990135).collect::<Vec<u64>>(), "exactly the 35 published test units");
	self_check(&units);
	let comp = || RivalProbe::measure_only().with_bias_comp();
	let rows: [(&str, bool, &(dyn Fn() -> RivalProbe + Sync), [f64; 4]); 3] = [
		("MPCOF>rate(h10) oracle-fed", false, &RivalProbe::measure_only, [1.0, 0.690, 0.163, 0.357]),
		("MPCOF>rate(h10) est + bias comp (COMPARATOR)", true, &comp, [1.0, 0.691, 0.165, 0.357]),
		("MPCOF>rate(h10) est-fed, no bias comp", true, &RivalProbe::measure_only, [1.0, 1.352, 0.684, 0.341]),
	];
	let fails = |a: &Arm| -> usize { a.per_unit.iter().zip(&units).map(|((r, _), u)| ((1.0 - r.0) * u.episodes() as f64).round() as usize).sum() };
	let m = |a: &Arm, f: &dyn Fn(&Row) -> f64| mean(a.per_unit.iter().map(|(r, _)| f(r)));
	let mut arms = Vec::new();
	for (mode, label) in [(0u8, "off"), (2u8, "pole3")]
	{
		for (name, use_est, make, published) in rows.iter()
		{
			let a = Arm { name: format!("{name}, alt-integral {label}"), per_unit: fly_tweaked(&units, *use_est, Tweak { alt_integral: Some(mode), ..Tweak::default() }, *make) };
			let got = [m(&a, &|r| r.0), m(&a, &|r| r.1), m(&a, &|r| r.2), m(&a, &|r| r.4)];
			if mode == 0
			{
				// docs/ctrl_rival_row_ruling.md rows C / B / A, published at 0.001° / 0.001 m.
				assert!(
					got[0] == published[0] && fails(&a) == 0 && (got[1] - published[1]).abs() < 0.0005 && (got[2] - published[2]).abs() < 0.0005 && (got[3] - published[3]).abs() < 0.0005,
					"{name}, off: {got:?} does not reproduce the published row {published:?} — STOP"
				);
			}
			println!("[result] {}: stable {:.2} err {:.3} steady {:.3} pos {:.3} pos_hold {:.3} dz_hold {:.3} fails {}/{}",
				a.name, 100.0 * got[0], got[1], got[2], got[3],
				mean(a.per_unit.iter().map(|(_, p)| p.pos_fifths[4])), mean(a.per_unit.iter().map(|(_, p)| p.hold_abs_xyz[2])),
				fails(&a), units.len() * 100);
			arms.push(a);
		}
	}
	print_position_table("L3 reference rows — MPCOF, TEST (35 units × 100 episodes), alt-integral off vs pole3, one shot", &units, &arms);
}

/// CTRL-69 (Luiz 22/11/2026): rows A / B / C of docs/ctrl_rival_row_ruling.md §0 RE-SCORED
/// on the installed lineage (ABI 61/62: every on-board attitude estimate is the f32
/// MahonyF32). REPORT-ONLY, the same 35 TEST units × 100 episodes, nothing tuned. There is
/// deliberately NO published-value gate: the estimator changed, so the est-fed rows are
/// expected to move. The gate is self_check (this build == the installed wheel's est-fed
/// row on unit 1). The ABI-60 rows are printed beside for the old-vs-new table.
#[test]
#[ignore = "REPORT-ONLY re-score on the 35 test units (ABI-61 f32 lineage): needs WNN_RIVAL_RESCORE_FIXTURE"]
fn test_units_rival_rows_rescore_f32_lineage()
{
	let units = units_from("WNN_RIVAL_RESCORE_FIXTURE", true);
	let seeds: Vec<u64> = units.iter().map(|u| u.seed).collect();
	assert_eq!(seeds, (99990101..=99990135).collect::<Vec<u64>>(), "exactly the 35 published test units");
	assert!(units.iter().all(|u| u.episodes() == 100), "100 episodes per unit");
	self_check(&units);
	let comp = || RivalProbe::measure_only().with_bias_comp();
	// (row, name, est-fed, probe, ABI-60 published: stable, err, steady, pos)
	let rows: [(&str, &str, bool, &(dyn Fn() -> RivalProbe + Sync), [f64; 4]); 3] = [
		("A", "MPCOF>rate(h10) est-fed, no bias comp", true, &RivalProbe::measure_only, [1.0, 1.352, 0.684, 0.341]),
		("B", "MPCOF>rate(h10) est-fed + bias comp (eq-info COMPARATOR)", true, &comp, [1.0, 0.691, 0.165, 0.357]),
		("C", "MPCOF>rate(h10) oracle-fed (bound, label law)", false, &RivalProbe::measure_only, [1.0, 0.690, 0.163, 0.357]),
	];
	let fails = |a: &Arm| -> usize { a.per_unit.iter().zip(&units).map(|((r, _), u)| ((1.0 - r.0) * u.episodes() as f64).round() as usize).sum() };
	let m = |a: &Arm, f: &dyn Fn(&Row) -> f64| mean(a.per_unit.iter().map(|(r, _)| f(r)));
	let mut arms = Vec::new();
	for (row, name, use_est, make, old) in rows.iter()
	{
		let (per_unit, lost, lit) = fly_track_fail(&units, row, *use_est, *make);
		let a = Arm { name: format!("{row} {name}"), per_unit };
		// CTRL-110: track-fail = the uniform TEST verdict (track_fail.rs) — printed AFTER `fails a/b` so the
		// rowb.py regex (stable .. fails) is unchanged; rowb_long.py reads it with its own pattern.
		println!("[rescore] row {row} NEW(f32): stable {:.2} err {:.3} steady {:.3} pos {:.3} fails {}/{} track-fail {}/{} pos_hold {:.3} | OLD(ABI 60): stable {:.2} err {:.3} steady {:.3} pos {:.3} | {name}",
			100.0 * m(&a, &|r| r.0), m(&a, &|r| r.1), m(&a, &|r| r.2), m(&a, &|r| r.4), fails(&a), units.len() * 100,
			lost[0] as usize, lost[1] as usize,
			mean(a.per_unit.iter().map(|(_, p)| p.pos_fifths[4])), 100.0 * old[0], old[1], old[2], old[3]);
		// CTRL-114: the literature block on its own line (rowb_long.py RX_LIT); succ means are pooled over the
		// non-track-failed episodes, tilt over every episode (deg). n_succ 0 prints nan.
		let [ns, ta, ts, ps] = lit;
		println!("[rescore-lit] row {row} n_succ {} tilt {:.6} tilt_succ {:.6} pos_succ {:.6}",
			ns as usize, (ta / lost[1]).to_degrees(), (ts / ns).to_degrees(), ps / ns);
		arms.push(a);
	}
	// CTRL-139 (Luiz 08/12/2026): row B88 = row B with the CTRL-88 TUNED knobs (T_d design lag on every unit, q_att /
	// q_rate, observer gain l; ctrl88_test_once's tuned path) — the all-in TUNED comparator, now with the CTRL-110 /
	// CTRL-114 columns. OLD = the CTRL-88 TEST row (logs/controller/ctrl88/test_once.log); rowb.py gates on it.
	let (td, qa, qr, l) = tuned_knobs(&units);   // CTRL-152: a fixture's tuned_knobs (F2), else CTRL-88's
	let tuned_units = ctrl88_units_at(&units, td);
	let tuned = move || ctrl88_probe('B', qa, qr, l, true);
	let (per_unit, lost, lit) = fly_track_fail(&tuned_units, "B88", true, &tuned);
	let a = Arm { name: "B88 MPCOF>rate(h10) est-fed + bias comp, CTRL-88 TUNED (eq-info COMPARATOR)".to_string(), per_unit };
	println!("[rescore] row B88 NEW(f32): stable {:.2} err {:.3} steady {:.3} pos {:.3} fails {}/{} track-fail {}/{} pos_hold {:.3} | OLD(CTRL-88 TEST): stable 100.00 err 0.432 steady 0.313 pos 0.349 | {}",
		100.0 * m(&a, &|r| r.0), m(&a, &|r| r.1), m(&a, &|r| r.2), m(&a, &|r| r.4), fails(&a), units.len() * 100,
		lost[0] as usize, lost[1] as usize, mean(a.per_unit.iter().map(|(_, p)| p.pos_fifths[4])), a.name);
	let [ns, ta, ts, ps] = lit;
	println!("[rescore-lit] row B88 n_succ {} tilt {:.6} tilt_succ {:.6} pos_succ {:.6}",
		ns as usize, (ta / lost[1]).to_degrees(), (ts / ns).to_degrees(), ps / ns);
	arms.push(a);
	print_table("CTRL-69 — MPCOF rows A/B/C (+ B88 tuned, CTRL-139) re-scored on the f32 (ABI 61/62) lineage, TEST (35 units × 100 episodes)", &units, &arms, 0);
}

/// CTRL-101 Phase A (ABI 78): the MPCOF rows on the figure-8 TEST reference the fixture carries
/// (`track_fig8`, logs/controller/ctrl101/track.py), REPORT-ONLY, the 35 TEST units × 100
/// episodes: row A (est-fed), row B (est-fed + bias comp) and row B88 (B with the CTRL-88 TUNED
/// knobs: T_d 0.25 design lag, q_att 100, q_rate 0.125, l 0.02) — every row flies the
/// Amendment-1 law (k_d = the airframe rotor-drag constant, lead τ). Prints per row the §6.1
/// aggregation of the per-episode sink.
#[test]
#[ignore = "REPORT-ONLY tracking read on the 35 test units: needs WNN_RIVAL_TRACK_FIXTURE"]
fn test_units_rival_rows_track()
{
	let units = units_from("WNN_RIVAL_TRACK_FIXTURE", true);
	assert_eq!(units.iter().map(|u| u.seed).collect::<Vec<u64>>(), (99990101..=99990135).collect::<Vec<u64>>());
	assert!(units.iter().all(|u| u.track().is_some()), "every unit must carry track_fig8 or track_shape");
	let (td_tuned, qa, qr, l) = tuned_knobs(&units);   // CTRL-152: a fixture's tuned_knobs (F2), else CTRL-88's
	let tuned = || RivalProbe::measure_only().with_mpc_weights(qa, qr, 1.0).with_observer_gain(l).with_bias_comp();
	let b = || RivalProbe::measure_only().with_bias_comp();
	let rows: [(&str, &(dyn Fn() -> RivalProbe + Sync), bool); 3] = [("A", &RivalProbe::measure_only, false), ("B", &b, false), ("B88", &tuned, true)];
	for (row, make, ctrl88) in rows
	{
		// CTRL-140 (Luiz 08/12): each unit's err° / steady° (the G5 tracking-law reference, the score_classical_baseline
		// row the Python rival scorer averages over units) ride along with the position sink.
		// OURS trk-stbl % (Luiz 11/12, CTRL-114): + each unit's NOT-stable count = (1 − the row's stable rate) × the unit's
		// episodes (the scorer's own ep_stable at the fixture's stable_deg, which track.py writes as bar(T): diverged OR
		// mean attitude err > bar), summed below — the Python rows' trk_fail.
		let per: Vec<(Vec<f64>, f64, f64, usize)> = {
			use rayon::prelude::*;
			units
				.par_iter()
				.map(|u| {
					let mut p = make();
					let mut s = Vec::new();
					let mut tw = Tweak::default();
					if ctrl88
					{
						tw.stress = Some(crate::stress_opts::StressKwargs { model_motor_lag_s: Some(td_tuned as f32), ..u.stress_kw() });
					}
					let mut tr = u.new_trace();
					let r = u.score_full(true, tw, Some(&mut p), &u.track(), Some(&mut s), None, tr.as_mut());
					u.write_trace(row, tr);
					let n = u.episodes(); // CTRL-146: not s.len() / 7 — a mission sink is wider
					let trk_fail = ((1.0 - r.0) * n as f64).round() as usize;
					(s, r.1, r.2, trk_fail)
				})
				.collect()
		};
		let sinks: Vec<&Vec<f64>> = per.iter().map(|(s, ..)| s).collect();
		let err = mean(per.iter().map(|(_, e, ..)| *e));
		let steady = mean(per.iter().map(|(_, _, d, _)| *d));
		let trk_fail: usize = per.iter().map(|(.., f)| *f).sum();
		// CTRL-146: an episode's sink is 7 tracking floats [+ the mission record]; the raw sinks go beside the fixture.
		let width = sinks[0].len() / units[0].episodes();
		let bytes: Vec<u8> = sinks.iter().flat_map(|s| s.iter()).flat_map(|x| x.to_le_bytes()).collect();
		std::fs::write(units[0].sink_path(row), bytes).expect("row sink file");
		let eps: Vec<crate::ref_table::TrackEpisode> = sinks.iter().flat_map(|s| s.chunks(width).map(|c| track_episode_of(&c[..crate::ref_table::TRACK_SINK]))).collect();
		let c = crate::ctrl101_track_probe::CellSummary::of(&eps);
		println!(
			"[track] row {row}: succ {:.1} RMSE3 {:.4} RMSExy {:.4} RMSExy_pooled {:.4} MEDxy {:.4} max {:.4} fails {}/{} err {:.6} steady {:.6} trk_fail {} MEDxyz {:.4}",
			c.success_pct(), c.rmse3, c.rmse_xy, c.rmse_xy_pooled, c.med_xy, c.max_e3, c.crashes(), c.episodes, err, steady, trk_fail, c.med3
		);
	}
}

/// CTRL-205 (docs/ctrl205_model_mismatch_prereg.md): row B88 (the TUNED eq-info MPCOF, THE comparator) alone, on every
/// fixture directory under WNN_CTRL205_FIXTURES (one per cell and task, any number of episodes per unit), hold or
/// figure-8. REPORT-ONLY. One line per directory: each unit's flights that left the reference by more than 1 m.
#[test]
#[ignore = "REPORT-ONLY mismatch read on the 35 test units: needs WNN_CTRL205_FIXTURES"]
fn test_units_b88_mismatch_rows()
{
	use rayon::prelude::*;
	let root = std::env::var("WNN_CTRL205_FIXTURES").expect("set WNN_CTRL205_FIXTURES to the fixture root");
	let mut dirs: Vec<_> = std::fs::read_dir(&root).expect("fixture root").map(|e| e.unwrap().path()).filter(|p| p.is_dir()).collect();
	dirs.sort();
	for dir in dirs
	{
		let units = units_in(&dir, true);
		assert_eq!(units.iter().map(|u| u.seed).collect::<Vec<u64>>(), (99990101..=99990135).collect::<Vec<u64>>());
		let (td, qa, qr, l) = tuned_knobs(&units);
		let units = ctrl88_units_at(&units, td);
		let per: Vec<(usize, f64, f64)> = units
			.par_iter()
			.map(|u| {
				let mut p = ctrl88_probe('B', qa, qr, l, true);
				let mut fail = crate::track_fail::TrackFailAcc::new(crate::track_fail::TRACK_FAIL_M);
				let r = u.score_full(true, Tweak::default(), Some(&mut p), &u.track(), None, Some(&mut fail), None);
				let f = fail.flat();
				assert_eq!(f[1] as usize, u.episodes(), "every flight is counted");
				(f[0] as usize, r.1, r.4)
			})
			.collect();
		let lost: Vec<String> = per.iter().map(|x| x.0.to_string()).collect();
		println!("[ctrl205] {} episodes {} err {:.6} pos {:.6} lost {}", dir.file_name().unwrap().to_string_lossy(), units[0].episodes(),
			mean(per.iter().map(|x| x.1)), mean(per.iter().map(|x| x.2)), lost.join(","));
	}
}

/// CTRL-152 (F2): the B88 row's knobs (T_d, q_att, q_rate, l) — the fixture's `tuned_knobs` line when every unit
/// carries the same one (a retune written by Python), else the CTRL-88 TUNED constants (every older fixture,
/// bit-identical).
fn tuned_knobs(units: &[Unit]) -> (f64, f64, f64, f64)
{
	let k = units[0].f.get("tuned_knobs").cloned();
	assert!(units.iter().all(|u| u.f.get("tuned_knobs").cloned() == k), "tuned_knobs must be the same on every unit");
	match k
	{
		None => crate::ctrl101_track_probe::CTRL88_TUNED,
		Some(v) =>
		{
			assert_eq!(v.len(), 4, "tuned_knobs: expected td q_att q_rate l");
			(v[0], v[1], v[2], v[3])
		}
	}
}

/// A flat TRACK_SINK-float sink row back into the record CellSummary aggregates.
fn track_episode_of(s: &[f64]) -> crate::ref_table::TrackEpisode
{
	crate::ref_table::TrackEpisode {
		crashed: s[4] != 0.0,
		crash_step: (s[5] >= 0.0).then_some(s[5] as usize),
		sum_e3_sq: s[0] as f32,
		sum_exy_sq: s[1] as f32,
		sum_exy: s[2] as f32,
		max_e3: s[3] as f32,
		n_w: s[6] as usize,
		sum_e3: s[7] as f32,
	}
}

/// The cascade student's output law as flown in block 8/9 ("both": --ctbr-delta-law
/// --delta-leak 0.7 --delta-max 0.6, ranges 0.25 / 4.2 / 4.2 / 2, γ 1 / 2 / 2 / 2).
fn both_alphabet(levels: u32) -> StudentAlphabet
{
	StudentAlphabet { leak: 0.7, delta_max: 0.6, range: [0.25, 4.2, 4.2, 2.0], gamma: [1.0, 2.0, 2.0, 2.0], levels }
}

/// docs/ctrl_gap_after_block9.md §B.2 (quantisation) and §C (position) — VAL units only.
#[test]
#[ignore = "val-unit sweep: needs WNN_INDI_PROBE_FIXTURE; minutes of CPU"]
fn val_gap_and_position()
{
	let units = units();
	self_check(&units);
	let comp = || RivalProbe::measure_only().with_bias_comp();
	// §B.2 — the label law through the student's alphabet and 100 Hz hold.
	let mut arms = vec![
		Arm { name: "label law, est + bias comp (student-observable attitude)".into(), per_unit: fly(&units, true, &comp) },
	];
	for levels in [128u32, 64, 32, 16]
	{
		arms.push(Arm {
			name: format!("  + student alphabet, {levels} cells/bank"),
			per_unit: fly(&units, true, &move || RivalProbe::measure_only().with_bias_comp().with_student_alphabet(both_alphabet(levels))),
		});
	}
	arms.push(Arm { name: "label law, oracle-fed".into(), per_unit: fly(&units, false, &RivalProbe::measure_only) });
	arms.push(Arm {
		name: "  + student alphabet, 64 cells/bank".into(),
		per_unit: fly(&units, false, &|| RivalProbe::measure_only().with_student_alphabet(both_alphabet(64))),
	});
	print_table("B.2 — label law through the student's output alphabet, MPCOF>rate(h10), VAL (20 units × 100 episodes)", &units, &arms, 0);

	// §C — position budget on the shipped task, then the task what-ifs.
	let mut pos = vec![
		Arm { name: "est-fed SHIPPED".into(), per_unit: fly(&units, true, &RivalProbe::measure_only) },
		Arm { name: "est-fed + bias comp".into(), per_unit: fly(&units, true, &comp) },
		Arm { name: "oracle-fed".into(), per_unit: fly(&units, false, &RivalProbe::measure_only) },
	];
	for wn in [1.5f64, 2.0, 3.0]
	{
		pos.push(Arm {
			name: format!("TASK CHANGE ω_n = {wn} rad/s, est + bias comp"),
			per_unit: fly_tweaked(&units, true, Tweak { pos_omega_n: Some(wn), ..Tweak::default() }, &comp),
		});
	}
	for steps in [4000usize, 8000]
	{
		pos.push(Arm {
			name: format!("TASK CHANGE {} s episodes, est + bias comp", steps / 1000),
			per_unit: fly_tweaked(&units, true, Tweak { steps: Some(steps), ..Tweak::default() }, &comp),
		});
	}
	print_position_table("C — position budget, MPCOF>rate(h10), VAL (20 units × 100 episodes); fifths are consecutive fifths of the episode", &units, &pos);
}

/// docs/ctrl48_block10_levers_spec.md — L3 pre-check, VAL units only: the label law
/// (MPCOF>rate, est + bias compensation and oracle-fed) and the firmware PID cascade
/// rival, altitude integrator off / pi / pole3.
#[test]
#[ignore = "val-unit sweep: needs WNN_INDI_PROBE_FIXTURE; minutes of CPU"]
fn val_alt_integral()
{
	let units = units();
	self_check(&units);
	let comp = || RivalProbe::measure_only().with_bias_comp();
	let mut arms = Vec::new();
	for (who, teacher, use_est, make) in [
		("MPCOF>rate(h10) est + bias comp", None, true, &comp as &(dyn Fn() -> RivalProbe + Sync)),
		("MPCOF>rate(h10) oracle-fed", None, false, &RivalProbe::measure_only),
		("PID>rate(h10) est-fed", Some(0u8), true, &RivalProbe::measure_only),
	]
	{
		for (mode, name) in [(0u8, "off"), (1, "pi"), (2, "pole3")]
		{
			arms.push(Arm {
				name: format!("{who}, alt-integral {name}"),
				per_unit: fly_tweaked(&units, use_est, Tweak { alt_integral: Some(mode), teacher, ..Tweak::default() }, make),
			});
		}
	}
	print_position_table("L3 — altitude integrator, VAL (20 units × 100 episodes); fifths are consecutive fifths of the episode", &units, &arms);
}

/// ABI 53 per-axis split: |v| of Log(q_ref⁻¹ q) reproduces the scorer's own err and steady
/// (geodesic angle, f32 acos vs f64 atan2 ⇒ only rounding apart), the axes are consistent
/// with the norm (each ≤ it, their root-sum-square ≥ it per sample ⇒ sum of means ≥ norm),
/// and an oracle-fed row has zero fed-heading drift while an est-fed one does not.
#[test]
fn axis_split_decomposes_the_scorer()
{
	for teacher in [0u8, 4]
	{
		for use_est in [false, true]
		{
			let mut p = RivalProbe::measure_only();
			let row = small(teacher, use_est, Some(&mut p)).unwrap();
			let a = p.report().axes;
			let (err, steady) = (row.1.to_radians(), row.2.to_radians());
			// The scorer's 2·acos(|q·t|) is f32: near dot ≈ 1 one ulp (6e-8) moves the angle by
			// 2·6e-8/sin(θ/2) ≈ 3e-5 rad at θ ≈ 0.5° — the scorer's own resolution, not a split error.
			assert!((a.err_norm - err).abs() < 1e-4, "t{teacher} est{use_est}: |v| {} vs err {}", a.err_norm, err);
			assert!((a.hold_norm - steady).abs() < 1e-4, "t{teacher} est{use_est}: hold |v| {} vs steady {}", a.hold_norm, steady);
			for i in 0..3
			{
				assert!(a.err_abs[i] <= a.err_norm + 1e-12 && a.hold_abs[i] <= a.hold_norm + 1e-12, "{a:?}");
				assert!(a.hold_signed[i].abs() <= a.hold_abs[i] + 1e-12, "{a:?}");
			}
			assert!(a.err_abs.iter().sum::<f64>() + 1e-12 >= a.err_norm, "{a:?}");
			assert!(a.episodes_all > 0 && a.episodes_hold > 0 && a.episodes_hold <= a.episodes_all, "{a:?}");
			if use_est
			{
				assert!(a.hold_fed_yaw_abs > 0.0, "est-fed: the Mahony heading must drift: {a:?}");
			}
			else
			{
				assert_eq!(a.hold_fed_yaw_abs, 0.0, "oracle-fed: the fed heading IS the truth");
			}
		}
	}
}

/// rotvec_rel on known rotations: a pure yaw about body z, a roll about a tilted reference,
/// and the w<0 double cover.
#[test]
fn rotvec_rel_known_rotations()
{
	use crate::axis_split::rotvec_rel;
	let half = |a: f64| ((a * 0.5).cos() as f32, (a * 0.5).sin() as f32);
	let (c, s) = half(0.3);
	let yaw = [c, 0.0, 0.0, s];
	let v = rotvec_rel([1.0, 0.0, 0.0, 0.0], yaw);
	assert!((v[0]).abs() < 1e-7 && (v[1]).abs() < 1e-7 && (v[2] - 0.3).abs() < 1e-6, "{v:?}");
	let neg = yaw.map(|x| -x);
	let w = rotvec_rel([1.0, 0.0, 0.0, 0.0], neg);
	assert!((w[2] - 0.3).abs() < 1e-6, "double cover: {w:?}");
	// reference rolled 0.2, body rolled 0.25 ⇒ +0.05 about body x.
	let (c1, s1) = half(0.2);
	let (c2, s2) = half(0.25);
	let r = rotvec_rel([c1, s1, 0.0, 0.0], [c2, s2, 0.0, 0.0]);
	assert!((r[0] - 0.05).abs() < 1e-6 && r[1].abs() < 1e-7 && r[2].abs() < 1e-7, "{r:?}");
}

// ---------------------------------------------------------------------------------
// CTRL-88 (docs/ctrl88_mpcof_tuning_prereg.md, FROZEN 01/12/2026): tune the MPCOF
// rival on VAL, report once on TEST. Knobs: design lag T_d (fixture key
// model_motor_lag_s), the planner's q_att / q_rate (RivalProbe::with_mpc_weights,
// r fixed at 1), the observer gain l (RivalProbe::with_observer_gain).
// ---------------------------------------------------------------------------------

/// The shipped point of the CTRL-88 grid: (T_d, q_att, q_rate, l).
const CTRL88_SHIPPED: (f64, f64, f64, f64) = (0.20, 100.0, 0.5, 0.02);
const CTRL88_TD: [f64; 5] = [0.05, 0.10, 0.15, 0.20, 0.25];
const CTRL88_QATT: [f64; 4] = [50.0, 100.0, 200.0, 400.0];
const CTRL88_QRATE: [f64; 4] = [0.125, 0.25, 0.5, 1.0];
const CTRL88_L: [f64; 2] = [0.02, 0.05];

/// Override at the shipped weights (and the shipped weights + shipped gain, the grid's
/// shipped point) is the shipped scorer bit for bit — rows B (est + bias comp) and C
/// (oracle); other weights move the row; non-cascade teachers and bad weights are refused.
#[test]
fn ctrl88_mpc_weights_override_at_shipped_is_the_shipped_scorer()
{
	let w = crate::ctbr_mpcof::CTBR_MPC_WEIGHTS;
	assert_eq!((w.q_att, w.q_rate, w.r), (CTRL88_SHIPPED.1, CTRL88_SHIPPED.2, 1.0), "grid shipped point != the const");
	assert_eq!(crate::ctbr_mpcof::CTBR_MPC_L_GAIN, CTRL88_SHIPPED.3);
	// Row B: est-fed + bias comp.
	let mut b0 = RivalProbe::measure_only().with_bias_comp();
	let shipped_b = small(4, true, Some(&mut b0)).unwrap();
	let mut b1 = RivalProbe::measure_only().with_bias_comp().with_mpc_weights(w.q_att, w.q_rate, w.r);
	assert_eq!(bits(shipped_b), bits(small(4, true, Some(&mut b1)).unwrap()), "row B: shipped weights moved the score");
	let mut b2 = RivalProbe::measure_only().with_bias_comp().with_mpc_weights(w.q_att, w.q_rate, w.r).with_observer_gain(CTRL88_SHIPPED.3);
	assert_eq!(bits(shipped_b), bits(small(4, true, Some(&mut b2)).unwrap()), "row B: the grid's shipped point moved the score");
	// Row C: oracle-fed, and row A: est-fed, unprobed vs override.
	for use_est in [false, true]
	{
		let shipped = small(4, use_est, None).unwrap();
		let mut p = RivalProbe::measure_only().with_mpc_weights(w.q_att, w.q_rate, w.r);
		assert_eq!(bits(shipped), bits(small(4, use_est, Some(&mut p)).unwrap()), "est {use_est}: shipped weights moved the score");
		let mut q = RivalProbe::measure_only().with_mpc_weights(200.0, 0.25, 1.0);
		assert_ne!(bits(shipped), bits(small(4, use_est, Some(&mut q)).unwrap()), "est {use_est}: other weights changed nothing");
	}
	// r is redundant: scaling every weight by the same factor leaves the minimiser — and so
	// the flight — unchanged up to the QP's floating-point path (checked to 1e-9 °).
	let mut s = RivalProbe::measure_only().with_mpc_weights(2.0 * w.q_att, 2.0 * w.q_rate, 2.0 * w.r);
	let scaled = small(4, true, Some(&mut s)).unwrap();
	let base = small(4, true, None).unwrap();
	assert!((scaled.1 - base.1).abs() < 1e-6 && (scaled.2 - base.2).abs() < 1e-6, "scaled weights moved err/steady: {scaled:?} vs {base:?}");
	let mut pid = RivalProbe::measure_only().with_mpc_weights(200.0, 0.5, 1.0);
	assert!(small(0, true, Some(&mut pid)).is_err(), "PID has no MPC planner: must be refused");
	let mut bad = RivalProbe::measure_only().with_mpc_weights(100.0, 0.0, 1.0);
	assert!(small(4, true, Some(&mut bad)).is_err(), "q_rate 0 must be refused");
}

impl Unit
{
	/// A copy of this unit with one fixture key set (CTRL-88: the design lag).
	fn with_value(&self, key: &str, v: f64) -> Unit
	{
		let mut f = self.f.clone();
		f.insert(key.to_string(), vec![v]);
		Unit { seed: self.seed, dist_seed: self.dist_seed, f, path: self.path.clone() }
	}
}

/// The probe of one CTRL-88 row at one configuration. `shipped_explicit` = false flies
/// the shipped point with NO override (the plain row), the identity the grid gates on.
fn ctrl88_probe(row: char, qa: f64, qr: f64, l: f64, overrides: bool) -> RivalProbe
{
	let p = if row == 'B' { RivalProbe::measure_only().with_bias_comp() } else { RivalProbe::measure_only() };
	if overrides { p.with_mpc_weights(qa, qr, 1.0).with_observer_gain(l) } else { p }
}

/// Every unit's design lag set to `td` (the knob replaces the cell's D1 design value).
fn ctrl88_units_at(units: &[Unit], td: f64) -> Vec<Unit>
{
	units.iter().map(|u| u.with_value("model_motor_lag_s", td)).collect()
}

/// Fly one row on every unit; per-unit (stable, err°, steady°, pos m, fails, hold r/p/y °).
fn ctrl88_fly(units: &[Unit], row: char, qa: f64, qr: f64, l: f64, overrides: bool) -> Vec<[f64; 8]>
{
	let use_est = row != 'C';
	fly(units, use_est, &move || ctrl88_probe(row, qa, qr, l, overrides))
		.iter()
		.zip(units)
		.map(|((r, p), u)| {
			let fails = ((1.0 - r.0) * u.episodes() as f64).round();
			let h = p.axes.hold_abs.map(f64::to_degrees);
			[r.0, r.1, r.2, r.4, fails, h[0], h[1], h[2]]
		})
		.collect()
}

fn ctrl88_json(tag: &str, row: char, k: (f64, f64, f64, f64), units: &[Unit], per: &[[f64; 8]]) -> String
{
	let col = |i: usize| per.iter().map(|x| format!("{:.17e}", x[i])).collect::<Vec<_>>().join(",");
	let seeds = units.iter().map(|u| u.seed.to_string()).collect::<Vec<_>>().join(",");
	format!(
		"[{tag}] {{\"row\":\"{row}\",\"td\":{},\"q_att\":{},\"q_rate\":{},\"l\":{},\"units\":[{seeds}],\"stable\":[{}],\"err\":[{}],\"steady\":[{}],\"pos\":[{}],\"fails\":[{}],\"hold_roll\":[{}],\"hold_pitch\":[{}],\"hold_yaw\":[{}]}}",
		k.0, k.1, k.2, k.3, col(0), col(1), col(2), col(3), col(4), col(5), col(6), col(7)
	)
}

/// The fixture's own design lag must be the shipped T_d (cell `all`, D1 = 0.20).
fn ctrl88_assert_shipped_design(units: &[Unit])
{
	for u in units
	{
		let td = u.f.get("model_motor_lag_s").unwrap_or_else(|| panic!("unit {}: fixture has no model_motor_lag_s (not cell `all`?)", u.seed));
		assert_eq!(td[0], CTRL88_SHIPPED.0, "unit {}: fixture design lag {} != shipped {}", u.seed, td[0], CTRL88_SHIPPED.0);
	}
}

/// Gate: the shipped point flown THROUGH the overrides (T_d rewritten to 0.20, weights and
/// gain passed explicitly) equals the plain row, bit for bit, on every unit.
fn ctrl88_gate_shipped(units: &[Unit])
{
	let (td, qa, qr, l) = CTRL88_SHIPPED;
	let u2 = ctrl88_units_at(units, td);
	for row in ['A', 'B', 'C']
	{
		let plain = ctrl88_fly(units, row, qa, qr, l, false);
		let over = ctrl88_fly(&u2, row, qa, qr, l, true);
		for (a, b) in plain.iter().zip(&over)
		{
			assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits), "row {row}: the override at the shipped point is not the plain row");
		}
	}
	println!("[ctrl88-gate] shipped point via the overrides == the plain rows A/B/C, bit for bit, on {} units", units.len());
}

/// CTRL-88 PART 1, VAL (prereg §1.2-1.3): the 160-configuration grid on the 20 VAL units
/// 1761778187..1761778206, rows A / B / C per configuration (B selects, in grid88.py;
/// A and C are diagnostics). One `[ctrl88-val]` JSON line per (configuration, row).
#[test]
#[ignore = "CTRL-88 VAL grid: needs WNN_CTRL88_VAL_FIXTURE (logs/controller/ctrl88/fix88.py val); minutes of CPU"]
fn ctrl88_val_grid()
{
	let units = units_from("WNN_CTRL88_VAL_FIXTURE", false);
	val_grid(&units, "ctrl88-val");
}

/// CTRL-152 F2 (docs/ctrl152_stiff_teacher_prereg.md §6): the CTRL-88 grid, unchanged, on a fixture of the SAME 20 VAL
/// units whose rival flies the stiff teacher's position loop (teacher_pos_omega = 2), is selected on its own law
/// (pos_omega_n = 2: the G5 reference the arm's option B selects on) and carries the altitude integral pi
/// (alt_integral = 1: the comparator's law). `[ctrl152-val]` lines; experiments/controller/ctrl152/grid152.py selects.
#[test]
#[ignore = "CTRL-152 F2 VAL grid: needs WNN_CTRL152_VAL_FIXTURE (grid152.py only); hours of CPU"]
fn ctrl152_val_grid()
{
	let units = units_from("WNN_CTRL152_VAL_FIXTURE", false);
	for u in &units
	{
		assert_eq!((u.s("teacher_pos_omega"), u.s("pos_omega_n"), u.s("alt_integral")), (2.0, 2.0, 1.0), "unit {}: not the F2 fixture", u.seed);
	}
	val_grid(&units, "ctrl152-val");
}

/// The CTRL-88 160-configuration grid on the pre-registered 20 VAL units: the shipped-design and override-identity
/// gates, then rows B / C / A per configuration, one `[<tag>]` JSON-shaped line each.
fn val_grid(units: &[Unit], tag: &str)
{
	let seeds: Vec<u64> = units.iter().map(|u| u.seed).collect();
	assert_eq!(seeds, (1761778187..=1761778206).collect::<Vec<u64>>(), "exactly the 20 pre-registered CTRL-88 VAL units");
	assert!(units.iter().all(|u| u.episodes() == 100), "100 episodes per unit");
	self_check(units);
	ctrl88_assert_shipped_design(units);
	ctrl88_gate_shipped(units);
	let mut n = 0;
	for td in CTRL88_TD
	{
		let ut = ctrl88_units_at(units, td);
		for qa in CTRL88_QATT
		{
			for qr in CTRL88_QRATE
			{
				for l in CTRL88_L
				{
					for row in ['B', 'C', 'A']
					{
						let per = ctrl88_fly(&ut, row, qa, qr, l, true);
						println!("{}", ctrl88_json(tag, row, (td, qa, qr, l), &ut, &per));
					}
					n += 1;
				}
			}
		}
	}
	assert_eq!(n, 160);
	println!("[{tag}] DONE {n} configurations x rows B/C/A on {} VAL units", units.len());
}

/// CTRL-88 PART 1, TEST (prereg §1.5), ONCE per cell: untuned and tuned rows A / B / C on
/// the 35 TEST units. The tuned knobs come ONLY from WNN_CTRL88_KNOBS="td q_att q_rate l",
/// which logs/controller/ctrl88/test88.py reads from the COMMITTED frozen.json.
#[test]
#[ignore = "CTRL-88 TEST, once: needs WNN_CTRL88_TEST_FIXTURE + WNN_CTRL88_KNOBS (test88.py only)"]
fn ctrl88_test_once()
{
	let units = units_from("WNN_CTRL88_TEST_FIXTURE", true);
	let seeds: Vec<u64> = units.iter().map(|u| u.seed).collect();
	assert_eq!(seeds, (99990101..=99990135).collect::<Vec<u64>>(), "exactly the 35 published test units");
	assert!(units.iter().all(|u| u.episodes() == 100), "100 episodes per unit");
	self_check(&units);
	let k: Vec<f64> = std::env::var("WNN_CTRL88_KNOBS")
		.expect("set WNN_CTRL88_KNOBS (test88.py)")
		.split_whitespace()
		.map(|x| x.parse().expect("WNN_CTRL88_KNOBS: bad number"))
		.collect();
	assert_eq!(k.len(), 4, "WNN_CTRL88_KNOBS = td q_att q_rate l");
	let (td, qa, qr, l) = (k[0], k[1], k[2], k[3]);
	let ut = ctrl88_units_at(&units, td);
	for row in ['A', 'B', 'C']
	{
		let (_, qa0, qr0, l0) = CTRL88_SHIPPED;
		let un = ctrl88_fly(&units, row, qa0, qr0, l0, false);
		println!("{}", ctrl88_json("ctrl88-test-untuned", row, CTRL88_SHIPPED, &units, &un));
		let tu = ctrl88_fly(&ut, row, qa, qr, l, true);
		println!("{}", ctrl88_json("ctrl88-test-tuned", row, (td, qa, qr, l), &ut, &tu));
	}
	println!("[ctrl88-test] DONE");
}
