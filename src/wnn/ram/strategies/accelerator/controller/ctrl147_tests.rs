//! CTRL-147 (ABI 91): the teacher-free groundwork and arm R (reward_writes.rs), pure Rust.
//!
//!   (a) WRITE RULE and (c) TOY BANDIT: moved with the rule to ram_core::learn::tests (WNN-15 a1);
//!   (b) ZERO ADVANTAGE ⇒ UNCHANGED MEMORY: BINARY at ε = 0 flies identical twins (A ≡ 0);
//!   (d) ORDER / THREAD INVARIANCE: one iteration at 1 and 4 threads commits identical cells and
//!       identical statistics (the tally is an integer sum);
//!   (e) EXPLORATION DECODE: BINARY at ε = 0 is the greedy read bit for bit (same flight); QUAD's coin
//!       decode is unbiased for the greedy decode;
//!   (f) THE TEACHER GUARD: the whole teacher-free pipeline (iteration, greedy evaluation, self-flown
//!       calibration, student-driven recorder, the CPU scorer's SimpleFlight return) builds ZERO teachers;
//!       the DAgger trainer handed the teacher-free config panics loudly;
//!   (g) LEARNING SIGNAL (plumbing): iterations on a QUAD student change cells and keep every statistic
//!       finite (no claim about performance — the smoke and the VAL gate read that).

use crate::heading_term::HeadingTerm;
use crate::controller::WnnController;
use crate::ctrl101_phase_a_tests::{track_cfg, SPEC_MIX, TRACK_ROWS};
use crate::dagger_train::RewardGatedConfigPacked;
use crate::reward_writes::*;
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

const STEPS: usize = 600;

/// The abi38 pin student's layout (sn = 0, 8 levels/bank, 10 bits) in `mode` with the antagonist
/// decode, CTBR and the tracking rows — the substrate arm R flies (QUAD_WEIGHTED or BINARY).
pub(crate) fn rw_student(mode: u8, seed: u64) -> WnnController
{
	rw_student_levels(mode, seed, 8)
}

/// rw_student with `levels` output neurons per bank (CTRL-170: a finer bank, so a small δ reaches
/// cells; levels = 8 is rw_student exactly — the same draws in the same order).
pub(crate) fn rw_student_levels(mode: u8, seed: u64, levels: usize) -> WnnController
{
	let (bpf, window, obpn) = (3usize, 2usize, 10usize);
	let nf = 9 + 2 + 2 + 2 + 3 + 4;
	let frame_bits = nf * bpf;
	let mut rng = SmallRng::seed_from_u64(seed);
	let thresholds: Vec<f32> = (0..frame_bits).map(|_| rng.gen_range(-0.4f32..0.4)).collect();
	let oconn: Vec<i64> = (0..4 * levels * obpn).map(|_| rng.gen_range(0..frame_bits) as i64).collect();
	let mut c = WnnController::new_core(
		4, levels, bpf, window, 0, 0, obpn, thresholds, Vec::new(), oconn,
		true, 0.1, 0.95, 1.0,
		false, false, true, true, false, false, true, true,
		0.99, 1.0, crate::abi38_pins::DT, false, 10,
		mode, Some(ram_core::bank_decode::DECODE_ANTAGONIST), None, 0.05, false, 0.30,
		true, true, true, true, true, false, 1,
	)
	.expect("rw student must construct");
	c.enable_ctbr(crate::abi38_tests::spec()).expect("ctbr");
	c.enable_track_obs(true, true, TRACK_ROWS.to_vec()).expect("track rows");
	c
}

pub(crate) fn rw_cfg() -> RewardGatedConfigPacked
{
	let mut c = track_cfg(&SPEC_MIX);
	c.steps_per_episode = STEPS;
	c
}

fn params(iteration: u64, eps: f32, threads: usize) -> RwParams
{
	RwParams { iteration, seed: 0x147, n_ics: 3, eps, gamma: 0.99, kappa: 4, w_scale: 4.0, w_max: 8, write_cap: 1.0, steps: STEPS, tilt_rad: 10f64.to_radians(), threads }
}

fn cells(c: &WnnController) -> Vec<(usize, u64, u8)>
{
	let mut v = c.export_cells().1;
	v.sort_unstable();
	v
}

/// (b) ε = 0 on BINARY: the twins fly identically, every advantage is 0, the memory is unchanged.
#[test]
fn ctrl147_zero_advantage_leaves_memory_unchanged()
{
	let c = crate::ctrl101_phase_a_tests::track_student(0x147b, true);
	let before = cells(&c);
	let st = reward_write_iteration_core(&c, &rw_cfg(), &params(0, 0.0, 1)).expect("iteration");
	assert_eq!(st.adv_sd, 0.0, "identical twins must have zero advantage");
	assert_eq!((st.keys, st.committed, st.changed), (0, 0, 0));
	assert_eq!(cells(&c), before, "a zero advantage changed the memory");
	assert!(st.mean_decisions > 0.0, "vacuous: no decision flown");
}

/// (d) One iteration at 1 and at 4 threads: identical committed cells and statistics.
#[test]
fn ctrl147_iteration_is_thread_and_order_invariant()
{
	for mode in [QUAD_WEIGHTED, BINARY]
	{
		let (a, b) = (rw_student(mode, 0x147d), rw_student(mode, 0x147d));
		let sa = reward_write_iteration_core(&a, &rw_cfg(), &params(3, 0.25, 1)).unwrap();
		let sb = reward_write_iteration_core(&b, &rw_cfg(), &params(3, 0.25, 4)).unwrap();
		assert!(sa.changed > 0, "mode {mode}: vacuous — nothing committed");
		assert_eq!(cells(&a), cells(&b), "mode {mode}: the thread count moved the committed cells");
		assert_eq!(
			(sa.mean_return.to_bits(), sa.adv_sd.to_bits(), sa.keys, sa.committed, sa.changed),
			(sb.mean_return.to_bits(), sb.adv_sd.to_bits(), sb.keys, sb.committed, sb.changed)
		);
	}
}

/// (e) BINARY ε = 0: the exploration decode IS the greedy read (same flight, bit for bit), on a
/// trained memory; QUAD: the coin decode's mean is the greedy decode (no cell clamped at ε = 0).
#[test]
fn ctrl147_explore_decode_matches_greedy()
{
	let c = crate::ctrl101_track_trace_tests::trained_student();
	assert!(!c.export_cells().1.is_empty());
	let cfg = crate::reward_writes::teacher_free_regime(&c, &rw_cfg(), STEPS).unwrap();
	let flight = StudentFlight { cfg: &cfg, tilt_rad: 0.1, steps: STEPS, stop_at_loss: false, heading: HeadingTerm::OFF, rate: None, near: None, lean: None };
	let (mut g, mut x) = (c.clone(), c.clone());
	x.set_explore(Some(ExploreDecode::new(0.0, 99))).unwrap();
	let og = flight.fly(&mut g, 5, FlightSink::None);
	let ox = flight.fly(&mut x, 5, FlightSink::None);
	assert_eq!((og.ret.to_bits(), og.decisions, og.lost), (ox.ret.to_bits(), ox.decisions, ox.lost));
	assert!(og.decisions > 10);
	// QUAD: E[coin decode] = 0.5 + (Σ_E w − Σ_I w)/levels
	let mut rng = SmallRng::seed_from_u64(4);
	let cells: Vec<u8> = (0..8).map(|_| rng.gen_range(0..4u8)).collect();
	let greedy = crate::cell_mode::decode_motor_cells(&cells, QUAD_WEIGHTED, ram_core::bank_decode::DECODE_ANTAGONIST);
	let n = 40_000u32;
	let x = ExploreDecode::new(0.0, 7);
	let mean = (0..n).map(|s| x.bank_decode(&cells, 0, s, QUAD_WEIGHTED) as f64).sum::<f64>() / n as f64;
	assert!((mean - greedy as f64).abs() < 0.01, "coin decode mean {mean} vs greedy {greedy}");
	assert!(ExploreDecode::new(0.6, 0).validate(QUAD_WEIGHTED, ram_core::bank_decode::DECODE_ANTAGONIST).is_err());
	assert!(ExploreDecode::new(0.1, 0).validate(QUAD_WEIGHTED, ram_core::bank_decode::DECODE_CUMULATIVE).is_err());
	assert!(ExploreDecode::new(0.1, 0).validate(ram_core::neuron_memory::TERNARY, ram_core::bank_decode::DECODE_ANTAGONIST).is_err());
}

/// (f) The teacher guard end to end: every teacher-free entry point, on THIS thread, builds zero
/// teachers; the DAgger trainer on the teacher-free config panics.
#[test]
fn ctrl147_teacher_free_pipeline_builds_no_teacher()
{
	let cfg = rw_cfg();
	let c = rw_student(QUAD_WEIGHTED, 0x147f);
	let empty = rw_student(QUAD_WEIGHTED, 0x1470);
	let before = crate::teacher_guard::builds();
	let st = reward_write_iteration_core(&c, &cfg, &params(0, 0.25, 1)).unwrap();
	let ev = greedy_eval_core(&c, &cfg, 2, 11, STEPS, 0.1, 1).unwrap();
	let feats = self_flown_features_core(&empty, &cfg, 2, 12).unwrap();
	let uni = student_addresses_core(&c, &cfg, 2, 13, STEPS, true, 1).unwrap();
	let (q0, w0) = crate::abi38_pins::ics();
	let mut sf = crate::sf_reward::SfSum::new(crate::sf_reward::SF_RESET_THRES_M);
	let s1 = crate::ctrl101_phase_a_tests::episodes(None);
	let mut cc = c.clone();
	let levels = cc.levels_per_motor();
	use crate::abi38_pins::{ARM, ASYM, DT, EPS, G, INERTIA, KD, KT};
	crate::cpu_score::rollout_one_sf(
		&mut cc, &q0, &w0, EPS, STEPS, DT, ARM, KT, KD, INERTIA, G, crate::ctrl86_flag_off_pins::LAG, [0.0; 3],
		true, [0.0; 3], 0.0, 0.1, ASYM, 0.0107, 0.0, 0.0, 777,
		0.0, 0, 0, 0.2, levels, 4, None, None, None, 1.0, 0.4, None, Some(&s1), None, None, None, None, None, Some(&mut sf), None,
		None,
	);
	assert_eq!(crate::teacher_guard::builds(), before, "a teacher-free path built a teacher");
	// non-vacuous: every path flew
	assert!(st.mean_decisions > 0.0 && ev.iter().all(|o| o.decisions > 0));
	assert_eq!(feats.len(), empty.num_features());
	assert!(feats.iter().all(|col| col.len() == 2 * STEPS), "the calibration flight is the whole episode");
	assert!(!uni.is_empty() && uni.iter().all(|r| r.2 > 0));
	assert_eq!(sf.flat()[2], EPS as f64);
	// the self-flown sampler refuses a trained student (D2: the UNTRAINED WNN's own flights)
	assert!(self_flown_features_core(&c, &cfg, 1, 1).is_err());
	// the DAgger trainer reached with the teacher-free config panics, never trains on PID
	let free = crate::teacher_guard::teacher_free(&cfg);
	let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
		let mut d = rw_student(BINARY, 3);
		crate::dagger_train::dagger_train_inplace_with(&mut d, &free, [0.0; 3], 1, false)
	}));
	let msg = r.err().and_then(|e| e.downcast_ref::<String>().cloned()).unwrap_or_default();
	assert!(msg.contains("--teacher none"), "the DAgger trainer did not refuse the teacher-free config loudly: {msg:?}");
}

/// (g) Plumbing: a few QUAD iterations commit cells and keep every statistic finite; the greedy
/// curve stays finite. NOT a learning claim (the smoke and the VAL gate read that).
#[test]
fn ctrl147_iterations_write_and_stay_finite()
{
	let c = rw_student(QUAD_WEIGHTED, 0x147a);
	let mut changed = 0;
	for it in 0..3u64
	{
		let st = reward_write_iteration_core(&c, &rw_cfg(), &params(it, 0.25, 2)).unwrap();
		assert!(st.mean_return.is_finite() && st.adv_sd.is_finite() && (0.0..=1.0).contains(&st.lost_frac));
		changed += st.changed;
	}
	assert!(changed > 0, "three iterations changed nothing");
	let ev = greedy_eval_core(&c, &rw_cfg(), 3, 1, STEPS, 0.1, 2).unwrap();
	assert!(ev.iter().all(|o| o.ret.is_finite() && o.ret >= 0.0));
	// refusals: sn > 0, an MLP head, no translation
	let mut no_tr = rw_cfg();
	no_tr.translation = false;
	assert!(reward_write_iteration_core(&c, &no_tr, &params(0, 0.25, 1)).is_err());
	assert!(reward_write_iteration_core(&crate::abi38_tests::ctbr_student(2, 10, 1), &rw_cfg(), &params(0, 0.25, 1)).is_err());
}

/// D8 on the controller: 1 vs 4 threads under a binding cap commit identical cells (the cap's
/// ranking itself is pinned in ram_core::learn::tests).
#[test]
fn ctrl147_write_cap_binds_deterministically_both_modes()
{
	for mode in [QUAD_WEIGHTED, BINARY]
	{
		let (a, b) = (rw_student(mode, 0x14d8), rw_student(mode, 0x14d8));
		let p = |th| RwParams { write_cap: 0.01, ..params(3, 0.25, th) };
		let sa = reward_write_iteration_core(&a, &rw_cfg(), &p(1)).unwrap();
		let sb = reward_write_iteration_core(&b, &rw_cfg(), &p(4)).unwrap();
		assert!(sa.capped > 0 && sa.changed == sa.cap && sa.cap == sa.keys / 100, "mode {mode}: the cap did not bind: {sa:?}");
		assert_eq!(cells(&a), cells(&b), "mode {mode}: threads moved the capped commit");
		assert_eq!((sa.changed, sa.capped), (sb.changed, sb.capped));
	}
}
