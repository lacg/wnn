//! CTRL-173 (ABI 115): the quad E5 residual hybrid has a CPU scorer path (residual_baseline.rs) and it flies the
//! kernel's composition bit for bit — the single-loop PID (pid_step) and the firmware cascade (pidfw_step, at the
//! real 500 Hz decimation and a 10× hold probe), at action repeat 1 and with a held (action repeat 10) student.
//! Trajectories (TrajTrace vs FC_TRAJ) AND the 20-metric rows are compared bit for bit.
use crate::ctrl173_strict_fp_tests::{report, Fixture};
use crate::abi38_pins::{ARM, DT, G, INERTIA, KD, KT};
use crate::controller::WnnController;
use crate::metal_controller::{e5_residual_cfg, ControllerRolloutEvaluator};
use crate::residual_baseline::ResidualBaseline;
use crate::traj_trace::TrajTrace;

const STEPS: usize = 2000;
const SCALE: f32 = 1.0;
const CLAMP: f32 = 0.4;
const PID: [f32; 10] = [1.2, 0.05, 0.30, 0.5, 0.6, 0.02, 0.20, 0.5, 0.5, 0.4];
// The sourced cf21bl firmware gains (metal_controller tests' bl_pidfw_*): [roll, pitch, yaw] x [kp, ki, kd, i_limit].
const FW_ATT: [f64; 12] = [6.0, 3.0, 0.0, 0.34906585, 6.0, 3.0, 0.0, 0.34906585, 6.0, 1.0, 0.35, 6.28318531];
const FW_RATE: [f64; 12] = [0.0349711022, 0.0699422043, 0.000437138777, 0.581194641, 0.0349711022, 0.0699422043, 0.000437138777, 0.581194641, 0.0209826613, 0.00292008703, 0.0, 2.90946386];
const FW_OUT: f64 = 0.0999984741;

/// One E5 baseline spelled as score_controllers_* arguments (attitude_hz 0 = the single-loop PID).
#[derive(Clone, Copy)]
struct E5
{
	name: &'static str,
	attitude_hz: f64,
	lpf_hz: f64,
}

const BASELINES: [E5; 3] = [
	E5 { name: "pid", attitude_hz: 0.0, lpf_hz: 0.0 },
	E5 { name: "firmware 500 Hz", attitude_hz: 500.0, lpf_hz: 30.0 },
	E5 { name: "firmware 100 Hz", attitude_hz: 100.0, lpf_hz: 30.0 },
];

fn hover_n() -> f64
{
	// k_thrust · hover_pwm² per motor at the abi38 plant's level hover (the cascade's own anchor).
	(KT as f64) * 0.5f64.powi(2)
}

fn cpu(c: &WnnController, f: &Fixture, b: E5) -> (Vec<Vec<f32>>, Vec<f64>)
{
	let rb = ResidualBaseline::e5(PID, DT, KT, FW_ATT, FW_RATE, FW_OUT, hover_n(), b.attitude_hz, b.lpf_hz);
	let mut cc = c.clone();
	let levels = cc.levels_per_motor();
	let mut tr = TrajTrace::default();
	let d = &f.d;
	let row = crate::cpu_score::rollout_one_sf(
		&mut cc, &f.q0, &f.w0, f.eps, f.steps, DT, ARM, KT, KD, INERTIA, G, f.lag, [0.0; 3],
		true, d.tau_bias, d.gust_sigma, d.gust_tau_c, d.motor_asym, d.gyro_sigma, d.gyro_bias_walk, d.accel_sigma, d.seed,
		d.dropout_prob, d.dropout_len_steps, d.obs_delay_steps, d.torque_scale_jitter,
		levels, 4, None, None, Some(&rb), SCALE, CLAMP, None, Some(&f.s1), None, None, None, None, None, None, None, Some(&mut tr),
	);
	(tr.episodes, row.to_vec())
}

fn gpu(c: &WnnController, f: &Fixture, b: E5) -> Option<(Vec<Vec<f32>>, Vec<f64>)>
{
	if std::env::var("WNN_SKIP_GPU_TESTS").is_ok()
	{
		return None;
	}
	let ev = ControllerRolloutEvaluator::new().ok()?;
	*ev.test_traj_traces.borrow_mut() = Some(Vec::new());
	let res = e5_residual_cfg(SCALE, CLAMP, PID, DT, KT, FW_ATT, FW_RATE, FW_OUT, hover_n(), b.attitude_hz, b.lpf_hz);
	let rows = ev
		.score(&[c], &f.q0, &f.w0, f.eps, f.steps, (DT, ARM, KT, INERTIA, G), KD, f.lag, [0.0; 3], Some(f.d), Some(res), None, None, Some(&f.s1))
		.expect("gpu score");
	let mut v = ev.test_traj_traces.borrow_mut().take().expect("armed");
	v.sort_by_key(|(g, e, _)| (*g, *e));
	Some((v.into_iter().map(|(_, _, t)| t).collect(), rows[0].clone()))
}

fn assert_e5_identical(name: &str, c: &WnnController, f: &Fixture)
{
	for b in BASELINES
	{
		let what = format!("{name} · {}", b.name);
		let (cpu_tr, cpu_row) = cpu(c, f, b);
		let Some((gpu_tr, gpu_row)) = gpu(c, f, b)
		else
		{
			return;
		};
		assert!(cpu_tr.iter().all(|e| !e.is_empty()), "{what}: an empty CPU episode");
		assert_eq!(report(&what, &cpu_tr, &gpu_tr), 0, "{what}: CPU and Metal E5 trajectories differ");
		let bits = |r: &[f64]| r.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
		assert_eq!(bits(&cpu_row), bits(&gpu_row), "{what}: CPU row {cpu_row:?} vs Metal row {gpu_row:?}");
		eprintln!("[ctrl173 e5] {what}: trajectories and the {}-metric rows bit-identical (stable {:.2})", cpu_row.len(), cpu_row[2]);
	}
}

/// The E5 residual on the CTRL-54 direct-PWM students (action repeat 1 AND 10: the hold re-emits the composed
/// command), 48 episodes of L4C-like weather on the stage-2 plant.
#[test]
fn cpu_fallback_matches_gpu_ctrl173_e5_residual_ctrl54_students()
{
	use crate::ctrl54_e2e_parity_tests as c54;
	let (q0, w0) = c54::initial_conditions();
	let f = Fixture { q0, w0, eps: c54::N_EPS, steps: STEPS, lag: c54::LAG, s1: c54::stage2_wide(), d: c54::weather() };
	for case in &c54::CASES
	{
		let name = format!("ctrl54 sn{} ar{} est{}", case.sn, case.action_repeat, case.estimator);
		assert_e5_identical(&name, &c54::trained(case), &f);
	}
}

/// Flag off: residual_enabled = false builds no baseline (the shipped call), and the E5 constructor picks the
/// firmware cascade exactly when its gains are supplied.
#[test]
fn ctrl173_e5_baseline_selection()
{
	assert!(matches!(ResidualBaseline::e5(PID, DT, KT, FW_ATT, FW_RATE, FW_OUT, hover_n(), 0.0, 0.0), ResidualBaseline::Pid(_)));
	assert!(matches!(ResidualBaseline::e5(PID, DT, KT, FW_ATT, FW_RATE, FW_OUT, hover_n(), 500.0, 30.0), ResidualBaseline::Firmware(_)));
	assert!(e5_residual_cfg(SCALE, CLAMP, PID, DT, KT, FW_ATT, FW_RATE, FW_OUT, hover_n(), 0.0, 0.0).cascade.is_none());
	assert!(e5_residual_cfg(SCALE, CLAMP, PID, DT, KT, FW_ATT, FW_RATE, FW_OUT, hover_n(), 500.0, 30.0).cascade.is_some());
}
