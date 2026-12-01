//! CTRL-101 (docs/ctrl101_trajectory_tracking_design.md §8.2, Stage-0 slice): the TT-0
//! tracking law's physics, the hold pin, the teacher smoke, and the `#[ignore]` Stage-0
//! teacher / rival probe (§9). The reference generator's own tests live in ref_traj.rs.
//!
//! Run the probe (release, prints the table and the gate verdicts):
//!   PYO3_PYTHON=.../wnn/venv/bin/python RAYON_NUM_THREADS=8 nice -n 10 \
//!     cargo test --release -p ram_controller --lib --no-default-features \
//!     ctrl101_tests::ctrl101_stage0_probe -- --ignored --nocapture --test-threads 1

use crate::controller::{quat_to_euler_f64, AttitudeSim};
use crate::ctrl101_track_probe::{fly_cell, fly_episode, CellSummary, TrackCfg, TrackRow};
use crate::position_loop::PositionLoop;
use crate::ref_traj::Fig8;

const G: f64 = 9.81;

fn track_loop(max_tilt_deg: f64) -> PositionLoop
{
	PositionLoop::from_plant(G, 1.0, 1.0, max_tilt_deg.to_radians()).unwrap()
}

/// ZYX (roll, pitch, yaw 0) → quaternion [w, x, y, z].
fn quat_rp(roll: f64, pitch: f64) -> [f32; 4]
{
	let (sr, cr) = (0.5 * roll).sin_cos();
	let (sp, cp) = (0.5 * pitch).sin_cos();
	[(cr * cp) as f32, (sr * cp) as f32, (cr * sp) as f32, (-sr * sp) as f32]
}

/// Lag-free, drag-free translating sim (the stage-2 sim test's plant) held at a fixed
/// attitude by uniform pwm (uniform ⇒ zero torque); returns (v_world xy, z, vz) after
/// `steps` ms.
fn fly_fixed(roll: f64, pitch: f64, pwm: f32, steps: usize) -> ([f32; 2], f32, f32)
{
	let (mass, k) = (0.0393f32, 0.2f32);
	let mut sim = AttitudeSim::new(0.001, 0.0707, k, 0.0057, [1.66e-5, 1.66e-5, 2.93e-5], G as f32);
	sim.set_translation_core(mass).unwrap();
	sim.reset(Some(quat_rp(roll, pitch)), Some([0.0; 3]));
	for _ in 0..steps
	{
		sim.step([pwm; 4]);
	}
	(sim.velocity_xy_rs(), sim.altitude_rs(), sim.vertical_velocity_rs())
}

fn sim_hover_pwm() -> f64
{
	(0.0393f64 * G / (4.0 * 0.2)).sqrt()
}

/// Signs per axis: +a_x → +pitch, +a_y → −roll (and the error / velocity-error terms
/// push the same way); on the reference at rest ⇒ level, n = g, no feed-forward.
#[test]
fn track_signs_per_axis()
{
	let p = track_loop(40.0);
	let z = [0.0; 2];
	let lvl = p.tilt_ref_track(z, z, z, 0.0);
	assert_eq!((lvl.roll, lvl.pitch, lvl.n), (0.0, 0.0, G));
	assert_eq!(p.collective_ff(0.69, lvl.n), 0.0, "level hover needs no feed-forward");
	assert!(p.tilt_ref_track(z, z, [1.0, 0.0], 0.0).pitch > 0.0, "+a_x must pitch +");
	assert!(p.tilt_ref_track(z, z, [-1.0, 0.0], 0.0).pitch < 0.0, "−a_x must pitch −");
	assert!(p.tilt_ref_track(z, z, [0.0, 1.0], 0.0).roll < 0.0, "+a_y must roll −");
	assert!(p.tilt_ref_track(z, z, [0.0, -1.0], 0.0).roll > 0.0, "−a_y must roll +");
	assert!(p.tilt_ref_track([0.3, 0.0], z, z, 0.0).pitch > 0.0, "+e_x must pitch +");
	assert!(p.tilt_ref_track(z, [0.0, 0.3], z, 0.0).roll < 0.0, "+ev_y must roll −");
	let tilted = p.tilt_ref_track(z, z, [2.0, -1.5], 0.0);
	assert!(tilted.n > G && p.collective_ff(0.69, tilted.n) > 0.0, "a tilt needs MORE thrust: {tilted:?}");
}

/// Unclamped, n is |a_des + g·ẑ| and the map is the exact flatness inverse; at small
/// accelerations it reduces to the hold law's linearisation (a_des/g).
#[test]
fn track_map_is_exact_and_linearises_to_the_hold_law()
{
	let p = track_loop(80.0);
	for a in [[3.1, -4.4], [-6.0, 2.5], [0.4, 6.45]]
	{
		let t = p.tilt_ref_track([0.0; 2], [0.0; 2], a, 0.0);
		let n = (a[0] * a[0] + a[1] * a[1] + G * G).sqrt();
		assert!((t.n / n - 1.0).abs() < 1e-12, "{a:?}: n {} vs |a+gz| {n}", t.n);
		// Body z in WORLD times n reproduces the commanded acceleration (+ gravity).
		let bz = [t.roll.cos() * t.pitch.sin(), -t.roll.sin(), t.roll.cos() * t.pitch.cos()];
		let got = [t.n * bz[0], t.n * bz[1], t.n * bz[2] - G];
		for (k, want) in [a[0], a[1], 0.0].iter().enumerate()
		{
			assert!((got[k] - want).abs() < 1e-9, "{a:?}: axis {k} {got:?}");
		}
	}
	let (e, v) = (0.002, -0.001);
	let lin = track_loop(30.0).tilt_ref(e, v, -e, -v);
	let ex = track_loop(30.0).tilt_ref_track([e, -e], [-v, v], [0.0; 2], 0.0);
	assert!((lin.0 - ex.roll).abs() < 1e-9 && (lin.1 - ex.pitch).abs() < 1e-9, "{lin:?} vs {ex:?}");
}

/// THE realise test at 35° (pattern of position_loop::tilt_realizes_the_requested_
/// acceleration, now through the SIM with the exact map + the collective feed-forward):
/// the commanded tilt and thrust produce a_des horizontally and hold the vertical.
#[test]
fn track_tilt_realizes_the_requested_acceleration_at_35_deg()
{
	let p = track_loop(40.0);
	let mag = G * 35f64.to_radians().tan();
	let dirs = [[1.0, 0.0], [0.0, 1.0], [-0.6, 0.8]];
	for d in dirs
	{
		let a = [mag * d[0], mag * d[1]];
		let t = p.tilt_ref_track([0.0; 2], [0.0; 2], a, 0.0);
		let tilt = (t.roll.cos() * t.pitch.cos()).acos().to_degrees();
		assert!((tilt - 35.0).abs() < 1e-9, "{d:?}: total tilt {tilt}°");
		let (r, pi, _) = quat_to_euler_f64(quat_rp(t.roll, t.pitch));
		assert!((r - t.roll).abs() < 1e-6 && (pi - t.pitch).abs() < 1e-6, "quaternion convention");
		let pwm = (sim_hover_pwm() + p.collective_ff(sim_hover_pwm(), t.n)) as f32;
		let steps = 300;
		let secs = steps as f64 * 1e-3;
		let (v, _z, vz) = fly_fixed(t.roll, t.pitch, pwm, steps);
		for k in 0..2
		{
			let want = a[k] * secs;
			assert!((v[k] as f64 - want).abs() < 0.01 * mag * secs, "{d:?} axis {k}: v {} vs a·t {want}", v[k]);
		}
		assert!((vz as f64).abs() < 0.01 * mag * secs, "{d:?}: the feed-forward must hold the vertical, vz {vz}");
	}
}

/// The collective feed-forward holds altitude at a constant 30° bank; without it the
/// vehicle sinks at g(1 − cos 30°) (the test has teeth).
#[test]
fn collective_ff_holds_altitude_at_constant_30_deg_bank()
{
	let p = track_loop(40.0);
	let roll = 30f64.to_radians();
	let n = G / roll.cos();
	let ff = p.collective_ff(sim_hover_pwm(), n);
	let (_, z_ff, vz_ff) = fly_fixed(roll, 0.0, (sim_hover_pwm() + ff) as f32, 1000);
	assert!(z_ff.abs() < 0.005 && vz_ff.abs() < 0.01, "with ff: z {z_ff} m, vz {vz_ff} m/s after 1 s");
	let (_, z0, _) = fly_fixed(roll, 0.0, sim_hover_pwm() as f32, 1000);
	let sink = 0.5 * G * (1.0 - roll.cos());
	assert!((z0 as f64 + sink).abs() < 0.05 * sink, "without ff the sink is g(1−cos)t²/2 = {sink}: got z {z0}");
}

/// The tracking law clamps each angle at the loop's limit (D5 40°) instead of flipping.
#[test]
fn track_saturates_at_the_tilt_limit()
{
	let p = track_loop(40.0);
	let t = p.tilt_ref_track([50.0, -50.0], [0.0; 2], [0.0; 2], 0.0);
	let lim = 40f64.to_radians();
	assert!((t.pitch - lim).abs() < 1e-12 && (t.roll - lim).abs() < 1e-12, "{t:?}");
	assert!((t.n - G / (lim.cos() * lim.cos())).abs() < 1e-9, "clamped ⇒ n holds the vertical: {t:?}");
}

/// HOLD PIN: `tilt_ref` (the position-hold law every existing host flies) is the pre-
/// CTRL-101 arithmetic bit for bit — the same operations in the same order.
#[test]
fn hold_tilt_ref_is_unchanged()
{
	for (wn, zeta, lim) in [(1.0, 1.0, 0.5236), (1.3, 0.7, 0.35), (0.8, 1.2, 1.0)]
	{
		let p = PositionLoop::from_plant(G, wn, zeta, lim).unwrap();
		let old = |e: f64, v: f64| (wn * wn * e - 2.0 * zeta * wn * v) / G;
		for e in [-2.0, -0.31, -0.0, 0.0, 0.017, 0.4, 3.0]
		{
			for v in [-1.5, -0.02, 0.0, 0.33, 2.0]
			{
				let (r, pi) = p.tilt_ref(e, v, -e * 0.7, v * 1.3);
				assert_eq!(pi.to_bits(), old(e, v).clamp(-lim, lim).to_bits());
				assert_eq!(r.to_bits(), (-old(-e * 0.7, v * 1.3)).clamp(-lim, lim).to_bits());
			}
		}
		assert_eq!(p.shape(), (G, wn, zeta, lim));
	}
}

/// One teacher episode at T = 15 (1 s ramp + 4 laps): (crashed, RMSE 3-D).
fn teacher_t15(cfg: TrackCfg) -> (bool, f64, usize)
{
	let traj = Fig8::test(15.0, cfg.ramp_s).unwrap();
	let out = fly_episode(TrackRow::Teacher, &traj, &cfg, 0).unwrap();
	(out.crashed, out.rmse3(), out.n_w)
}

/// §8.2 SMOKE ("the TT-0 teacher tracks the nominal T = 15 figure under 5 cm RMSE") —
/// a DESIGN FINDING, pinned: TT-0 exactly as §3 writes it does NOT, because the nominal
/// CF2.1 plant has rotor drag k_d = 0.78 1/s (−k_d·v_body) and the law has no term for it.
/// At the T = 15 peak speed (0.59 m/s) the drag is 0.46 m/s², larger than the peak a_ref
/// (0.37 m/s²), and the ωn = 1 loop turns it into ~0.18 m of lag. The same law on a
/// drag-free plant, or with the privileged feed-forward k_d·v_ref added, is under 5 cm.
#[test]
fn teacher_t15_smoke_fails_as_designed_and_passes_with_drag_ff()
{
	let nominal = TrackCfg::STAGE0;
	let (c0, r0, n_w) = teacher_t15(nominal);
	assert!(!c0, "teacher crashed at T = 15");
	assert_eq!(n_w, 60_000, "window = 4 laps at 1 kHz");
	assert!(r0 > 0.10, "TT-0 as designed now tracks T = 15 at {r0:.4} m — the finding changed, update the report");
	let (c1, r1, _) = teacher_t15(TrackCfg { rotor_drag: 0.0, ..nominal });
	assert!(!c1 && r1 < 0.05, "drag-free plant: RMSE {r1:.4} m");
	let (c2, r2, _) = teacher_t15(TrackCfg { drag_ff: nominal.rotor_drag as f64, ..nominal });
	assert!(!c2 && r2 < 0.05, "TT-0 + privileged k_d·v_ref: RMSE {r2:.4} m");
}

const STAGE0_T: [f64; 3] = [15.0, 5.5, 3.5];
const STAGE0_EPISODES: usize = 100;
/// Eschmann Table III, geometric controller, RMSE e at the fast figure (§3 G0c).
const GEOMETRIC_T35_RMSE: f64 = 0.36;

fn print_row(label: &str, t: f64, s: &CellSummary)
{
	println!(
		"[ctrl101-s0] {label:<34} | T {t:>4} | succ {:>5.1}% | RMSExy {:>7.4} | RMSE3 {:>7.4} | RMSExy pooled {:>7.4} | max {:>7.4} | max worst {:>7.4} | crash {} ({}/{})",
		s.success_pct(),
		s.rmse_xy,
		s.rmse3,
		s.rmse_xy_pooled,
		s.max_e3,
		s.max_e3_worst,
		if s.crashes() > 0 { "YES" } else { "no" },
		s.crashes(),
		s.episodes
	);
}

fn print_gates(teacher: &[(f64, CellSummary)])
{
	let at = |t: f64| teacher.iter().find(|(p, _)| *p == t).map(|(_, s)| *s).unwrap();
	let g0a = [15.0, 5.5].iter().all(|t| at(*t).successes == at(*t).episodes);
	println!("[ctrl101-s0] G0a teacher 100% success at T = 15 and 5.5: {}", if g0a { "PASS" } else { "FAIL" });
	println!("[ctrl101-s0] G0b teacher RMSE <= PID row at every T: PENDING (PID firmware position port = Phase B, D10)");
	let r = at(3.5).rmse3;
	let verdict = if r > GEOMETRIC_T35_RMSE { "ABOVE -> TT-1 must be built" } else { "AT/BELOW -> TT-0 stays the teacher" };
	println!("[ctrl101-s0] G0c teacher T = 3.5 RMSE3 {r:.4} m vs geometric {GEOMETRIC_T35_RMSE} m: {verdict} (RMSExy {:.4})", at(3.5).rmse_xy);
	let smoke = at(15.0).rmse3;
	println!("[ctrl101-s0] SMOKE teacher T = 15 RMSE3 {smoke:.4} m < 0.05 m: {}", if smoke < 0.05 { "PASS" } else { "FAIL" });
}

/// The lead grid of the diagnostic round (s).
const DIAG_LEADS: [f64; 4] = [0.05, 0.10, 0.15, 0.20];

/// DIAGNOSTIC rows (not §3, not a gate input): the teacher with drag ff and / or a
/// single-time lead, row B with drag ff; then the (drag, τ) that minimises the teacher's
/// RMSE3 at each T over every teacher variant flown (incl. the plain TT-0, τ = 0).
fn print_diagnostics(cfg: &TrackCfg)
{
	let k = cfg.rotor_drag as f64;
	let mut variants = vec![(0.0, 0.0), (k, 0.0)];
	variants.extend(DIAG_LEADS.iter().map(|l| (k, *l)));
	variants.extend(DIAG_LEADS.iter().map(|l| (0.0, *l)));
	let mut best: Vec<(f64, f64, f64, f64)> = STAGE0_T.iter().map(|t| (*t, f64::MAX, 0.0, 0.0)).collect();
	for (drag, lead) in variants
	{
		let c = TrackCfg { drag_ff: drag, lead_s: lead, ..*cfg };
		for b in best.iter_mut()
		{
			let s = CellSummary::of(&fly_cell(TrackRow::Teacher, b.0, &c, STAGE0_EPISODES).unwrap());
			if (drag, lead) != (0.0, 0.0)
			{
				print_row(&format!("DIAG teacher ff k={drag:.2} lead={lead:.2}"), b.0, &s);
			}
			if s.successes == s.episodes && s.rmse3 < b.1
			{
				*b = (b.0, s.rmse3, drag, lead);
			}
		}
	}
	let c = TrackCfg { drag_ff: k, ..*cfg };
	for t in STAGE0_T
	{
		let s = CellSummary::of(&fly_cell(TrackRow::RowB, t, &c, STAGE0_EPISODES).unwrap());
		print_row(&format!("DIAG row B ff k={k:.2}"), t, &s);
	}
	for (t, r, drag, lead) in best
	{
		println!("[ctrl101-s0] DIAG best teacher (drag ff, lead) at T {t}: k={drag:.2} lead={lead:.2} s -> RMSE3 {r:.4} m (100% success only)");
	}
}

/// CTRL-101 STAGE 0 (§9): TT-0 teacher, row B, row A, LQI on nominal figure-8 tracking at
/// T ∈ {15, 5.5, 3.5}, 100 episodes each; the PID slot is printed as pending. Deterministic.
#[test]
#[ignore = "CTRL-101 Stage-0 probe: ~10^8 plant steps; run with --release (see the module doc)"]
fn ctrl101_stage0_probe()
{
	let cfg = TrackCfg::STAGE0;
	println!("[ctrl101-s0] nominal CF2.1, mocap, tilt clamp {}°, crash > {} m, {} eps/T, window (t_r, t_r + {}T]", cfg.max_tilt_deg, cfg.crash_m, STAGE0_EPISODES, cfg.laps);
	let mut teacher = Vec::new();
	for row in TrackRow::ALL
	{
		for t in STAGE0_T
		{
			let s = CellSummary::of(&fly_cell(row, t, &cfg, STAGE0_EPISODES).unwrap());
			print_row(row.label(), t, &s);
			if row == TrackRow::Teacher
			{
				teacher.push((t, s));
			}
		}
	}
	print_diagnostics(&cfg);
	for t in STAGE0_T
	{
		println!("[ctrl101-s0] {:<34} | T {t:>4} | PENDING — firmware position controller port (Phase B, D10)", "PID (firmware position port)");
	}
	print_gates(&teacher);
}


