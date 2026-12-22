//! CTRL-110 (ABI 84): the SimpleFlight MLP rival on the CPU hosts.
//!
//!   * TRAIN = DEPLOY: a rollout records, per physical step, exactly the extras the head's
//!     forward assembled (preview / velocity / attitude / previous setpoint / anchor), and the
//!     DAgger records are the live head input (replayed features + recorded extras), bit for bit;
//!   * the preview block is the reference table's future rows minus the MEASURED position, its
//!     training table carries the 0.5 s tail, velocity / anchor are the fed observation verbatim,
//!     and R's third row is the estimator's body "up";
//!   * the SF DAgger loop (ELU + LayerNorm, 3 x hidden, the `seg` rollout ids) is deterministic and
//!     its records' rollout ids are consecutive per rollout;
//!   * the CPU scorer flies an SF head on a tracking table, deterministically, and the Metal scorer
//!     (ABI 116, mlp_head_ext.metal) returns the same bits;
//!   * a preview head that is never fed panics instead of reading zeros;
//!   * flag-off: a features-only ReLU head installed through the CTRL-110 path is the ABI-83 head.

use crate::abi38_pins::DT;
use crate::abi38_tests::ctbr_student;
use crate::controller::WnnController;
use crate::ctrl101_phase_a_tests::{episodes, track_cfg, SPEC_MIX, SPEC_RAMP_FIG8};
use crate::ctrl86_flag_off_pins::{cpu_rows_on, gpu_score_lag, LAG};
use crate::dagger_train::{rollout_and_label_inner, AirframeRs, RewardGatedConfigPacked};
use crate::mlp_dagger::{dagger_train_mlp_with, record_trajectory, MlpRecords};
use crate::mlp_head::{param_count_ln, MlpAct, MlpHead};
use crate::mlp_obs::MlpObsSpec;
use crate::ref_table::{RefTable, ScorerRef};
use crate::ref_traj::{Fig8, RefTraj};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

/// `c` flying an SF head: Metal must equal the CPU bit for bit in the CTRL-175 cross-simulator twin too.
pub(crate) fn with_sf_head(mut c: WnnController, obs: &str, hidden: &[usize], seed: u64) -> WnnController
{
	c.enable_att_estimator(2.0, 0.1).expect("estimator");
	let h = sf_head(&c, obs, hidden, seed);
	c.set_mlp_head_core(h).expect("sf head");
	c
}

/// A random head of kind ELU + LayerNorm on observation `obs` (outputs centred on `bias_out`).
fn sf_head(c: &WnnController, obs: &str, hidden: &[usize], seed: u64) -> MlpHead
{
	let obs = MlpObsSpec::parse(obs).unwrap();
	let in_dim = obs.dim(c.num_features(), c.num_motors());
	let n = param_count_ln(in_dim, hidden, 4, true);
	let mut rng = SmallRng::seed_from_u64(seed);
	let w = 0.3 / (in_dim as f32).sqrt();
	let mut params: Vec<f32> = (0..n).map(|_| rng.gen_range(-w..w)).collect();
	for b in params[n - 4..].iter_mut()
	{
		*b = c.neutral_pub();
	}
	let shift = vec![0.0f32; in_dim];
	let scale = vec![1.0f32; in_dim];
	MlpHead::new_full(in_dim, hidden.to_vec(), 4, MlpAct::Elu, true, obs, shift, scale, params).expect("sf head")
}

/// The cascade student with the Mahony estimator (the `rot` block reads it) and an SF head.
pub(crate) fn sf_student(obs: &str, seed: u64) -> WnnController
{
	let mut c = ctbr_student(0, 10, 0x1100 + seed);
	c.enable_att_estimator(2.0, 0.1).expect("estimator");
	let h = sf_head(&c, obs, &[16, 16, 16], seed);
	c.set_mlp_head_core(h).expect("sf student");
	c
}

/// The extras of a recorded step: (preview 30, vel 3, rot 9, uprev 4, anchor 1) for `sf`.
fn split_sf(x: &[f32]) -> (&[f32], &[f32], &[f32], &[f32], f32)
{
	(&x[0..30], &x[30..33], &x[33..42], &x[42..46], x[46])
}

#[test]
fn ctrl110_rollout_records_the_sf_observation()
{
	let mut cfg = track_cfg(&SPEC_RAMP_FIG8);
	cfg.steps_per_episode = 1500;
	cfg.track.as_mut().unwrap().set_tail_s(0.5, cfg.dt).unwrap();
	let af = AirframeRs::from_cfg(&cfg);
	let (mut teacher, mut sim) = (af.teacher(cfg.teacher), af.sim());
	let mut c = sf_student("sf", 1);
	c.set_observer_motor_lag_core(sim.motor_lag());
	let mut rng = SmallRng::seed_from_u64(110);
	let tr = rollout_and_label_inner(&mut c, &mut teacher, &mut sim, &cfg, 0.05, &mut rng, [0.0; 3], None);
	let n = tr.steps;
	assert!(n >= 500, "rollout too short: {n}");
	assert_eq!(tr.mlp_extra.len(), n * 47, "one 47-float extras row per physical step");
	let (tab, k_end) = sim.reference().expect("tracking armed");
	assert_eq!(tab.len(), cfg.steps_per_episode + 1 + 150 + 500, "the training table carries the 0.5 s preview tail");
	let k0 = k_end - n; // the table row of rollout step 0
	let mut moved = 0.0f32;
	for t in 0..n
	{
		let (pv, vel, rot, _uprev, anchor) = split_sf(&tr.mlp_extra[t * 47..(t + 1) * 47]);
		let h = tr.horiz_obs[t];
		let v = tr.vert_obs[t];
		assert_eq!([vel[0], vel[1], vel[2]].map(f32::to_bits), [h[2], h[3], v[2]].map(f32::to_bits), "step {t}: vel is the fed measurement");
		assert_eq!(anchor.to_bits(), v[0].to_bits(), "step {t}: anchor is the fed collective");
		let p_now = tab.p_ref(k0 + t);
		let p_meas = [p_now[0] - h[0], p_now[1] - h[1]];
		for j in 1..=10
		{
			let r = tab.p_ref(k0 + t + 50 * j);
			let (dx, dy) = (pv[3 * (j - 1)], pv[3 * (j - 1) + 1]);
			assert!((dx - (r[0] - p_meas[0])).abs() < 2e-6 && (dy - (r[1] - p_meas[1])).abs() < 2e-6, "step {t} point {j}: ({dx}, {dy})");
			assert_eq!(pv[3 * (j - 1) + 2].to_bits(), pv[2].to_bits(), "Δz is one value for every point");
		}
		moved = moved.max((pv[27] - pv[0]).abs());
		let up = tr.att_up[t];
		let nu = (up[0] * up[0] + up[1] * up[1] + up[2] * up[2]).sqrt();
		for i in 0..3
		{
			assert!((rot[6 + i] - up[i] / nu).abs() < 1e-4, "step {t}: R row 3 {:?} vs the estimator's up {up:?}", &rot[6..9]);
		}
	}
	assert!(moved > 0.05, "vacuous: the preview's far point never differs from its near point ({moved})");
}

/// A deterministic stand-in for the fitter: the per-bank mean target, as an ELU + LayerNorm
/// head on the same observation (zero hidden weights, γ = 1, β = 0).
fn mean_fit_sf(agg: &mut MlpRecords, rec: &MlpRecords, obs: &MlpObsSpec, in_dim: usize) -> Result<Option<MlpHead>, String>
{
	agg.feats.extend_from_slice(&rec.feats);
	agg.targets.extend_from_slice(&rec.targets);
	agg.seg.extend_from_slice(&rec.seg);
	agg.n += rec.n;
	let hidden = [8usize, 8, 8];
	let n = param_count_ln(in_dim, &hidden, 4, true);
	let mut params = vec![0.0f32; n];
	// γ = 1 for every LayerNorm (stored right after each hidden layer's biases).
	let mut base = 0usize;
	let mut w_in = in_dim;
	for &h in &hidden
	{
		base += w_in * h + h;
		for g in params[base..base + h].iter_mut()
		{
			*g = 1.0;
		}
		base += 2 * h;
		w_in = h;
	}
	for m in 0..4
	{
		let s: f64 = (0..agg.n).map(|r| agg.targets[r * 4 + m] as f64).sum();
		params[n - 4 + m] = (s / agg.n.max(1) as f64) as f32;
	}
	MlpHead::new_full(in_dim, hidden.to_vec(), 4, MlpAct::Elu, true, obs.clone(), vec![0.0; in_dim], vec![1.0; in_dim], params).map(Some)
}

fn sf_smoke_cfg() -> RewardGatedConfigPacked
{
	let mut cfg = track_cfg(&SPEC_MIX);
	cfg.num_rounds = 2;
	cfg.episodes_per_round = 3;
	cfg.eval_episodes = 2;
	cfg.steps_per_episode = 800;
	cfg
}

fn run_sf_smoke(seed: u64, obs: &str) -> (crate::dagger_train::TrainStats, MlpRecords, Vec<u32>)
{
	let cfg = sf_smoke_cfg();
	let mut c = sf_student(obs, 2);
	let spec = c.mlp_head_ref().unwrap().obs().clone();
	let in_dim = spec.dim(c.num_features(), c.num_motors());
	let mut agg = MlpRecords::default();
	let st = dagger_train_mlp_with(&mut c, &cfg, [0.0; 3], seed, &mut |rec, _round| {
		assert_eq!(rec.feats.len(), rec.n * in_dim, "head-input records misaligned");
		assert_eq!(rec.targets.len(), rec.n * 4);
		assert_eq!(rec.seg.len(), rec.n);
		mean_fit_sf(&mut agg, rec, &spec, in_dim)
	})
	.expect("sf dagger");
	let h = c.mlp_head_ref().expect("head kept");
	assert_eq!((h.kind(), h.obs().spelling()), ("elu+ln".to_string(), spec.spelling()), "the kept head keeps its kind and observation");
	(st, agg, h.params().iter().map(|v| v.to_bits()).collect())
}

#[test]
fn ctrl110_sf_dagger_records_seg_and_determinism()
{
	let (st, agg, p) = run_sf_smoke(110, "sf");
	assert!(agg.n > 0 && agg.feats.iter().all(|v| v.is_finite()));
	assert!(agg.targets.iter().all(|t| (0.0..=1.0).contains(t)));
	// seg: non-decreasing (rollouts in order), every rollout's records contiguous.
	assert!(agg.seg.windows(2).all(|w| w[0] <= w[1]), "rollout ids out of order");
	let rollouts = {
		let mut s = agg.seg.clone();
		s.dedup();
		s.len()
	};
	let trained: usize = st.iter_n_trained.iter().sum();
	assert_eq!(rollouts, trained, "one seg id per recorded rollout");
	let (st2, agg2, p2) = run_sf_smoke(110, "sf");
	assert_eq!(st.iter_fitness.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), st2.iter_fitness.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
	assert_eq!(agg.feats.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), agg2.feats.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
	assert_eq!((agg.seg.clone(), p.clone()), (agg2.seg, p2));
	let (_, agg3, _) = run_sf_smoke(111, "sf");
	assert!(agg.feats != agg3.feats, "the seed does not reach the episodes");
}

/// sf28 = the WNN features + the preview: the record's feature part is the LIVE feature vector
/// (captured during the rollout) and its preview part the recorded extras — the record is the
/// exact vector the deploy forward assembled.
#[test]
fn ctrl110_records_equal_the_live_head_input()
{
	let mut cfg = track_cfg(&SPEC_RAMP_FIG8);
	cfg.steps_per_episode = 900;
	cfg.track.as_mut().unwrap().set_tail_s(0.5, cfg.dt).unwrap();
	let af = AirframeRs::from_cfg(&cfg);
	let (mut teacher, mut sim) = (af.teacher(cfg.teacher), af.sim());
	let mut c = sf_student("sf28", 3);
	c.set_observer_motor_lag_core(sim.motor_lag());
	let mut rng = SmallRng::seed_from_u64(28);
	let mut cap = crate::imitation_probe::ImitCapture::feature_sampler();
	let tr = rollout_and_label_inner(&mut c, &mut teacher, &mut sim, &cfg, 0.05, &mut rng, [0.0; 3], Some(&mut cap));
	let nf = c.num_features();
	assert_eq!(tr.mlp_extra.len(), tr.steps * 30);
	let mut rec = MlpRecords::default();
	record_trajectory(&mut c, &tr, &cfg, 7, &mut rec);
	assert!(rec.n > 10);
	let ar = 10usize; // ctbr_student's action repeat: decisions at t = 0, 10, 20, ...
	for d in 0..rec.n
	{
		let t = d * ar;
		let x = &rec.feats[d * (nf + 30)..(d + 1) * (nf + 30)];
		assert_eq!(
			x[..nf].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
			cap.feats[t].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
			"record {d}: the replayed features are not the live ones"
		);
		assert_eq!(
			x[nf..].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
			tr.mlp_extra[t * 30..(t + 1) * 30].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
			"record {d}: the preview is not the rollout's"
		);
	}
	assert!(rec.seg.iter().all(|&s| s == 7));
}

/// The CPU scorer flies an SF head on a TAILED shared table (deterministically, and differently
/// from a features-only head); the Metal scorer returns the same row.
#[test]
fn ctrl110_sf_scores_the_same_on_cpu_and_gpu()
{
	let steps = 1200usize;
	let flat = RefTable::build_tail(&RefTraj::Fig8(Fig8::test(5.5, 0.3).unwrap()), steps, DT as f64, 150, 500).flat();
	let s1 = episodes(Some(ScorerRef::from_kwargs(&flat, false, crate::abi38_pins::EPS, steps, 150, 0, 1.0).unwrap()));
	let c = sf_student("sf", 4);
	let a = cpu_rows_on(&c, &s1, steps);
	let b = cpu_rows_on(&c.clone(), &s1, steps);
	assert!(a.iter().all(|v| v.is_finite()));
	assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits), "the SF head does not score deterministically");
	let pure = cpu_rows_on(&sf_student("sfpure", 4), &s1, steps);
	assert_ne!(a.map(f64::to_bits), pure.map(f64::to_bits), "vacuous: uprev / anchor change nothing");
	if let Some(r) = gpu_score_lag(&c, &s1, steps, LAG)
	{
		let g = r.expect("the Metal scorer flies a CTRL-110 head since ABI 116 (CTRL-175)");
		assert_eq!(g[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "SF head: Metal != CPU");
	}
}

#[test]
#[should_panic(expected = "the reference preview was not fed")]
fn ctrl110_unfed_preview_panics()
{
	let mut c = ctbr_student(0, 10, 0x1105);
	let h = sf_head(&c, "preview:2:0.05:world,vel", &[8], 5);
	c.set_mlp_head_core(h).unwrap();
	c.reset(0.0);
	let _ = c.step([0.0; 3], [0.0, 0.0, 9.81], [0.0; 3]);
}

#[test]
fn ctrl110_install_refusals_and_flag_off()
{
	// rot without the estimator
	let mut c = ctbr_student(0, 10, 9);
	let h = sf_head(&c, "vel,rot", &[8], 1);
	assert!(c.set_mlp_head_core(h).unwrap_err().contains("obs_att_estimator"));
	// a width that is not the observation's
	let mut c = ctbr_student(0, 10, 9);
	c.enable_att_estimator(2.0, 0.1).unwrap();
	let h = sf_head(&c, "vel", &[8], 1);
	let bad = MlpHead::new_full(h.in_dim() + 1, vec![8], 4, MlpAct::Elu, true, MlpObsSpec::parse("vel").unwrap(), vec![0.0; 4], vec![1.0; 4], vec![0.0; param_count_ln(4, &[8], 4, true)]).unwrap();
	assert!(c.set_mlp_head_core(bad).unwrap_err().contains("observation"));
	// flag-off: the ABI-83 head through new_full(features, no LN, ReLU) == MlpHead::new.
	let s1 = episodes(None);
	let base = crate::ctrl84_mlp_tests::mlp_student(&[16, 16], 41);
	let h = base.mlp_head_ref().unwrap().clone();
	let same = MlpHead::new_full(h.in_dim(), h.hidden().to_vec(), 4, MlpAct::Relu, false, MlpObsSpec::default(), h.shift().to_vec(), h.scale().to_vec(), h.params().to_vec()).unwrap();
	let mut other = base.clone();
	other.set_mlp_head_core(same).unwrap();
	assert_eq!(cpu_rows_on(&base, &s1, 400).map(f64::to_bits), cpu_rows_on(&other, &s1, 400).map(f64::to_bits));
	assert!(other.mlp_extra_last().is_none(), "a features-only head records no extras");
}

/// The PPO action override: the controller flies the given banks at the next decision (clamped),
/// then the forward again.
#[test]
fn ctrl110_action_override_is_one_shot_and_clamped()
{
	let mut c = crate::ctrl84_mlp_tests::mlp_student(&[8], 42);
	c.reset(0.0);
	assert!(c.set_mlp_action_override(&[0.5, 0.5, 0.5]).is_err(), "wrong width");
	c.set_mlp_action_override(&[1.7, -0.2, 0.25, 0.75]).unwrap();
	let _ = c.step([0.0; 3], [0.0, 0.0, 9.81], [0.0; 3]);
	assert_eq!(c.mlp_last_outputs().unwrap(), vec![1.0, 0.0, 0.25, 0.75]);
	for _ in 0..10
	{
		let _ = c.step([0.0; 3], [0.0, 0.0, 9.81], [0.0; 3]);
	}
	assert_ne!(c.mlp_last_outputs().unwrap(), vec![1.0, 0.0, 0.25, 0.75], "the override is one-shot");
	let mut plain = ctbr_student(0, 10, 1);
	assert!(plain.set_mlp_action_override(&[0.5; 4]).is_err(), "no head");
}
