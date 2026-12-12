//! CTRL-147 (ABI 91): the teacher-free groundwork and arm R (reward_writes.rs), pure Rust.
//!
//!   (a) WRITE RULE, both modes: the tally's sign (A > 0 → toward the fired bit, A < 0 → toward its
//!       negation), the integer weight, the hysteresis κ, QUAD's one-step nudge vs BINARY's overwrite;
//!   (b) ZERO ADVANTAGE ⇒ UNCHANGED MEMORY: BINARY at ε = 0 flies identical twins (A ≡ 0);
//!   (c) TOY BANDIT (1 neuron, 1 address, reward iff it fires) converges to TRUE in QUAD and BINARY;
//!   (d) ORDER / THREAD INVARIANCE: one iteration at 1 and 4 threads commits identical cells and
//!       identical statistics (the tally is an integer sum);
//!   (e) EXPLORATION DECODE: BINARY at ε = 0 is the greedy read bit for bit (same flight); QUAD's coin
//!       decode is unbiased for the greedy decode;
//!   (f) THE TEACHER GUARD: the whole teacher-free pipeline (iteration, greedy evaluation, self-flown
//!       calibration, student-driven recorder, the CPU scorer's SimpleFlight return) builds ZERO teachers;
//!       the DAgger trainer handed the teacher-free config panics loudly;
//!   (g) LEARNING SIGNAL (plumbing): iterations on a QUAD student change cells and keep every statistic
//!       finite (no claim about performance — the smoke and the VAL gate read that).

use crate::controller::WnnController;
use crate::ctrl101_phase_a_tests::{track_cfg, SPEC_MIX, TRACK_ROWS};
use crate::dagger_train::RewardGatedConfigPacked;
use crate::reward_writes::*;
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rustc_hash::FxHashMap;

const STEPS: usize = 600;

/// The abi38 pin student's layout (sn = 0, 8 levels/bank, 10 bits) in `mode` with the antagonist
/// decode, CTBR and the tracking rows — the substrate arm R flies (QUAD_WEIGHTED or BINARY).
pub(crate) fn rw_student(mode: u8, seed: u64) -> WnnController
{
	let (levels, bpf, window, obpn) = (8usize, 3usize, 2usize, 10usize);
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
		mode, Some(crate::cell_mode::DECODE_ANTAGONIST), None, 0.05, false, 0.30,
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

/// (a) The write rule, both modes.
#[test]
fn ctrl147_write_rule_both_modes()
{
	// hysteresis: |net| < κ commits nothing
	assert_eq!(committed_cell(2, 7, 8, QUAD_WEIGHTED), None);
	assert_eq!(committed_cell(0, -7, 8, BINARY), None);
	// QUAD: ONE lattice step toward sign(net), saturating
	assert_eq!(committed_cell(2, 8, 8, QUAD_WEIGHTED), Some(3));
	assert_eq!(committed_cell(3, 100, 8, QUAD_WEIGHTED), Some(3));
	assert_eq!(committed_cell(2, -8, 8, QUAD_WEIGHTED), Some(1));
	assert_eq!(committed_cell(1, -9, 8, QUAD_WEIGHTED), Some(0));
	assert_eq!(committed_cell(0, -9, 8, QUAD_WEIGHTED), Some(0));
	// BINARY: the 1-bit OVERWRITE to sign(net)
	assert_eq!(committed_cell(0, 8, 8, BINARY), Some(ram_core::neuron_memory::TRUE_U8));
	assert_eq!(committed_cell(ram_core::neuron_memory::TRUE_U8, -8, 8, BINARY), Some(ram_core::neuron_memory::FALSE_U8));
	// weights: round(w_scale·|A|), clamped to w_max
	assert_eq!(vote_weight(0.1, 4.0, 8), 0);
	assert_eq!(vote_weight(-1.0, 4.0, 8), 4);
	assert_eq!(vote_weight(9.0, 4.0, 8), 8);
	// the tally's sign: A > 0 reinforces the fired bit, A < 0 its negation
	let p = params(0, 0.25, 1);
	let tr = Trace { addrs: vec![7, 9, 7, 9], fired: vec![true, false, true, false], rewards: vec![0.0, 0.0] };
	let mut t: FxHashMap<(u32, u64), i64> = FxHashMap::default();
	tally_trace(&mut t, &tr, &[1.0, -1.0], 1.0, &p, 2);
	// decision 0 (A = +1): n0@7 fired → +4, n1@9 not fired → −4; decision 1 (A = −1): n0@7 fired → −4,
	// n1@9 not fired → +4. Net 0 on both: opposite evidence cancels exactly.
	assert_eq!(t[&(0, 7)], 0);
	assert_eq!(t[&(1, 9)], 0);
	let mut t2: FxHashMap<(u32, u64), i64> = FxHashMap::default();
	tally_trace(&mut t2, &tr, &[2.0, 2.0], 1.0, &p, 2);
	assert_eq!((t2[&(0, 7)], t2[&(1, 9)]), (16, -16), "A > 0 twice: toward fired (+8 +8) / not fired (−8 −8)");
	// returns and twin advantages
	let g = discounted_returns(&[1.0, 1.0, 1.0], 0.5);
	assert_eq!(g, vec![1.75, 1.5, 1.0]);
	let (a, b) = twin_advantages(&[3.0, 2.0, 1.0], &[1.0]);
	assert_eq!((a, b), (vec![2.0, 2.0, 1.0], vec![-2.0]));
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

/// (c) The toy bandit: 1 neuron, 1 address, reward 1 iff it fires. Twins, the batch-SD
/// normalisation, the tally and the commit rule of the trainer; both modes converge to TRUE.
#[test]
fn ctrl147_toy_bandit_converges_to_true()
{
	for (mode, start, want) in [(QUAD_WEIGHTED, ram_core::neuron_memory::EMPTY_U8, 3u8), (BINARY, ram_core::neuron_memory::FALSE_U8, ram_core::neuron_memory::TRUE_U8)]
	{
		let p = RwParams { kappa: 8, ..params(0, 0.25, 1) };
		let mut cell = start;
		let mut hit = None;
		for it in 0..200u32
		{
			let fire = |k: u64| ExploreDecode { eps: 0.25, seed: 0xB4D17 ^ k }.fired(cell, mode, it, 0);
			let (fa, fb) = (fire(1), fire(2));
			let (ra, rb) = (fa as u8 as f32, fb as u8 as f32);
			let (aa, ab) = twin_advantages(&discounted_returns(&[ra], 0.99), &discounted_returns(&[rb], 0.99));
			let all = [aa[0], ab[0]];
			let sd = ((all[0] * all[0] + all[1] * all[1]) / 2.0 - ((all[0] + all[1]) / 2.0).powi(2)).sqrt();
			if !(sd > 0.0)
			{
				continue;
			}
			let mut t: FxHashMap<(u32, u64), i64> = FxHashMap::default();
			tally_trace(&mut t, &Trace { addrs: vec![0], fired: vec![fa], rewards: vec![ra] }, &aa, sd, &p, 1);
			tally_trace(&mut t, &Trace { addrs: vec![0], fired: vec![fb], rewards: vec![rb] }, &ab, sd, &p, 1);
			if let Some(v) = committed_cell(cell, t[&(0, 0)], p.kappa, mode)
			{
				cell = v;
			}
			if cell == want && hit.is_none()
			{
				hit = Some(it);
			}
		}
		assert_eq!(cell, want, "mode {mode}: the bandit did not converge to TRUE (cell {cell})");
		assert!(hit.is_some_and(|h| h < 100), "mode {mode}: converged too late ({hit:?})");
	}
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
	let flight = StudentFlight { cfg: &cfg, tilt_rad: 0.1, steps: STEPS, stop_at_loss: false };
	let (mut g, mut x) = (c.clone(), c.clone());
	x.set_explore(Some(ExploreDecode { eps: 0.0, seed: 99 })).unwrap();
	let og = flight.fly(&mut g, 5, FlightSink::None);
	let ox = flight.fly(&mut x, 5, FlightSink::None);
	assert_eq!((og.ret.to_bits(), og.decisions, og.lost), (ox.ret.to_bits(), ox.decisions, ox.lost));
	assert!(og.decisions > 10);
	// QUAD: E[coin decode] = 0.5 + (Σ_E w − Σ_I w)/levels
	let mut rng = SmallRng::seed_from_u64(4);
	let cells: Vec<u8> = (0..8).map(|_| rng.gen_range(0..4u8)).collect();
	let greedy = crate::cell_mode::decode_motor_cells(&cells, QUAD_WEIGHTED, crate::cell_mode::DECODE_ANTAGONIST);
	let n = 40_000u32;
	let x = ExploreDecode { eps: 0.0, seed: 7 };
	let mean = (0..n).map(|s| x.bank_decode(&cells, 0, s, QUAD_WEIGHTED) as f64).sum::<f64>() / n as f64;
	assert!((mean - greedy as f64).abs() < 0.01, "coin decode mean {mean} vs greedy {greedy}");
	assert!(ExploreDecode { eps: 0.6, seed: 0 }.validate(QUAD_WEIGHTED, crate::cell_mode::DECODE_ANTAGONIST).is_err());
	assert!(ExploreDecode { eps: 0.1, seed: 0 }.validate(QUAD_WEIGHTED, crate::cell_mode::DECODE_CUMULATIVE).is_err());
	assert!(ExploreDecode { eps: 0.1, seed: 0 }.validate(ram_core::neuron_memory::TERNARY, crate::cell_mode::DECODE_ANTAGONIST).is_err());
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
		0.0, 0, 0, 0.2, levels, 4, None, None, None, 1.0, 0.4, None, Some(&s1), None, None, None, None, None, Some(&mut sf),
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

/// D8: the write cap — binds / does not bind, deterministic ranking, both modes; and 1 vs 4 threads
/// under a binding cap commit identical cells.
#[test]
fn ctrl147_write_cap_binds_deterministically_both_modes()
{
	for (mode, cur) in [(QUAD_WEIGHTED, ram_core::neuron_memory::EMPTY_U8), (BINARY, ram_core::neuron_memory::FALSE_U8)]
	{
		let mut t: FxHashMap<(u32, u64), i64> = FxHashMap::default();
		// 6 cells over κ = 8 (nets 20, -20, 30, 9, 9, 8 — every one a change from `cur` except BINARY's negatives),
		// 194 visited below κ: 200 visited ⇒ the 1 % cap is 2.
		for (k, net) in [((3, 1), 20i64), ((1, 2), -20), ((2, 5), 30), ((0, 9), 9), ((0, 4), 9), ((5, 5), 8)]
		{
			t.insert(k, net);
		}
		for i in 0..194u64
		{
			t.insert((7, 1000 + i), (i % 7) as i64 - 3);
		}
		assert_eq!(write_cap_cells(t.len(), 0.01), 2);
		let read = |_: u32, _: u64| cur;
		let (all, committed, withheld0) = commit_plan(&t, read, 8, mode, usize::MAX);
		assert_eq!(committed, 6);
		assert_eq!(withheld0, 0, "an unbinding cap withheld a change");
		let (plan, _, withheld) = commit_plan(&t, read, 8, mode, 2);
		assert_eq!(plan.len(), 2);
		assert_eq!(withheld, all.len() - 2);
		// largest |net| first, ties by (neuron, address): 30 @ (2,5), then 20 @ (1,2) before 20 @ (3,1)
		let keys: Vec<(u32, u64)> = plan.iter().map(|p| (p.0, p.1)).collect();
		let want = if mode == BINARY { vec![(2, 5), (3, 1)] } else { vec![(2, 5), (1, 2)] }; // BINARY: −20 on FALSE is no change
		assert_eq!(keys, want, "mode {mode}");
		// insertion order cannot move the plan
		let mut t2: FxHashMap<(u32, u64), i64> = FxHashMap::default();
		let mut items: Vec<_> = t.iter().map(|(k, v)| (*k, *v)).collect();
		items.reverse();
		t2.extend(items);
		assert_eq!(commit_plan(&t2, read, 8, mode, 2).0, plan);
	}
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
