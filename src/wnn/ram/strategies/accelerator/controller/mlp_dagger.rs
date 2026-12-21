//! CTRL-84 (ABI 71): DAgger with an MLP student — the WNN's trainer loop with ONE stage swapped.
//!
//! `dagger_train_inplace_with` (dagger_train.rs) runs, per round: roll out
//! `episodes_per_round` episodes with the STUDENT flying (teacher labels every visited state),
//! gate them, write the survivors into the RAM tables, closed-loop eval, best-checkpoint. This
//! loop is the same, stage for stage, with the SAME helpers (same RNG stream, same episode ICs,
//! teacher bank, tilt curriculum, gate, eval, checkpoint rule). Only the write differs: the
//! gated trajectories are REPLAYED through the same window preparation the WNN's walk consumes
//! (`bptt_prepare_checked` over `traj_windows`) and emitted as records
//! (pre-thermometer feature vector, per-bank raw-decode target) — the target is exactly the
//! value whose thermometer the WNN writes (`output_target_at`). The records go to a FIT callback
//! (Python: PyTorch on the AGGREGATED dataset — DAgger's data aggregation), which returns the new
//! head; the next round's rollouts fly it through `WnnController::step` (the Rust forward).
//!
//! sn=0 only (the MLP replaces the memoryless output layer; set_mlp_head_core refuses sn>0), so
//! the WNN loop's state-split / GPU-walk branches have no counterpart here.
//!
//! CTRL-110 (ABI 84): a record's input is the HEAD's input (mlp_obs.rs), not always the feature
//! vector: the replayed features where the spec has `feat`, the rollout-recorded extras
//! (TrajectoryRs::mlp_extra, the values the deploy forward read at that step) everywhere else.
//! Every record also carries its ROLLOUT id (`seg`, unique within a fold) so the fitter's
//! action-change penalty (SimpleFlight's ‖u_t − u_{t−1}‖, Chen et al. 2025 §IV-C) pairs only
//! consecutive decisions of one rollout. A head that reads a preview trains on tables with the
//! preview tail (TrackSpec::set_tail_s), so its last 0.5 s never sees a frozen reference.

use crate::controller::WnnController;
use crate::dagger_train::{
	episode_passes_gate_rs, eval_closed_loop_rs, rollout_and_label_rs, sim_default, traj_windows,
	validate_train_regime, AirframeRs, RewardGatedConfigPacked, TeacherBank, TrainStats, TrajectoryRs,
};
use crate::mlp_head::{parse_kind, MlpHead};
use pyo3::prelude::*;
use numpy::{IntoPyArray, PyReadonlyArray1};
use rand::rngs::SmallRng;
use rand::SeedableRng;

/// One round's NEW records: `feats` [n * in_dim] (the HEAD input), `targets` [n * out_dim],
/// `seg` [n] the rollout each record came from (records of one rollout are consecutive decisions,
/// in order).
#[derive(Default)]
pub(crate) struct MlpRecords
{
	pub(crate) feats: Vec<f32>,
	pub(crate) targets: Vec<f32>,
	pub(crate) seg: Vec<u32>,
	pub(crate) n: usize,
}

/// Replay one trajectory exactly as train_on_trajectory_rs feeds the walk, recording
/// (head input, targets) per decision record instead of writing cells. `seg` tags the records.
pub(crate) fn record_trajectory(controller: &mut WnnController, traj: &TrajectoryRs, cfg: &RewardGatedConfigPacked, seg: u32, out: &mut MlpRecords)
{
	let extra_dim = controller.mlp_head_ref().map_or(0, |h| h.obs().extra_dim(controller.num_motors()));
	if extra_dim > 0
	{
		assert_eq!(
			traj.mlp_extra.len(),
			traj.steps * extra_dim,
			"CTRL-110: the rollout recorded {} extras for {} steps × {extra_dim} (the head changed mid-round?)",
			traj.mlp_extra.len(),
			traj.steps
		);
	}
	let nf = controller.num_features();
	let mut start = 0usize;
	let mut input = Vec::new();
	for w in traj_windows(traj, cfg)
	{
		let wlen = w.g.len();
		let plan = controller.bptt_prepare_checked(
			&w.g,
			&w.a,
			&w.tg,
			&w.pp,
			w.first,
			w.ig.as_deref(),
			traj.init_yaw,
			w.sp.as_deref(),
			w.lb.as_deref(),
			w.ro.as_ref(),
		);
		if let Some(p) = plan
		{
			for d in 0..p.n_rec
			{
				let t = start + p.rec_step[d];
				let ex = &traj.mlp_extra[(t * extra_dim).min(traj.mlp_extra.len())..((t + 1) * extra_dim).min(traj.mlp_extra.len())];
				controller.mlp_input_into(&p.feats[d * nf..(d + 1) * nf], ex, &mut input);
				out.feats.extend_from_slice(&input);
			}
			controller.mlp_targets_into(&p, &w.pp, w.lb.as_deref(), &mut out.targets);
			out.seg.extend(std::iter::repeat_n(seg, p.n_rec));
			out.n += p.n_rec;
		}
		start += wlen;
	}
}

/// The loop. `fit(records, round)` returns the new head (None = keep the current one).
pub(crate) fn dagger_train_mlp_with(
	controller: &mut WnnController,
	cfg: &RewardGatedConfigPacked,
	target: [f32; 3],
	seed: u64,
	fit: &mut dyn FnMut(&MlpRecords, usize) -> Result<Option<MlpHead>, String>,
) -> Result<TrainStats, String>
{
	validate_train_regime(controller, cfg)?;
	let Some(head) = controller.mlp_head_ref()
	else
	{
		return Err("dagger_train_mlp: the controller has no MLP head (install the initial head first)".into());
	};
	// CTRL-110: a preview head trains on tables carrying its horizon (otherwise the last
	// points of every 2 s episode would read the frozen final row).
	let mut cfg_tail = cfg.clone();
	if let (Some(p), Some(t)) = (head.obs().preview(), cfg_tail.track.as_mut())
	{
		t.set_tail_s(p.points() as f64 * p.stride_s(), cfg.dt)?;
	}
	let cfg = &cfg_tail;
	let mut rng = SmallRng::seed_from_u64(seed);
	let af = AirframeRs::from_cfg(cfg);
	let mut teachers = TeacherBank::new(af);
	let mut sim = sim_default(cfg);
	controller.set_observer_actuator_core(sim.actuator());
	let mut stats = TrainStats::default();
	let mut history_scores: Vec<f64> = Vec::new();
	let mut best_fit = f64::NEG_INFINITY;
	let mut best_head: Option<MlpHead> = None;
	for it in 0..cfg.num_rounds
	{
		let tilt_rad = cfg.round_tilt_rad(it);
		let mut trajs: Vec<TrajectoryRs> = Vec::with_capacity(cfg.episodes_per_round);
		for ep in 0..cfg.episodes_per_round
		{
			let teacher = teachers.get_mut(cfg.teacher_id_for(it, ep));
			trajs.push(rollout_and_label_rs(controller, teacher, &mut sim, cfg, tilt_rad, &mut rng, target));
		}
		let round_scores: Vec<f64> = trajs.iter().map(|t| t.cumulative_reward).collect();
		let mean_ep_reward = round_scores.iter().sum::<f64>() / round_scores.len().max(1) as f64;
		let mut rec = MlpRecords::default();
		let mut n_trained = 0usize;
		for (ep, traj) in trajs.iter().enumerate()
		{
			// ABI 73 (v73 merge): the CTRL-92 drop-infeasible rule skips these episodes exactly as the
			// WNN's trainers do (false whenever teacher_drop_infeasible is off ⇒ unchanged).
			if !traj.teacher_infeasible && episode_passes_gate_rs(traj.cumulative_reward, &round_scores, &history_scores, cfg)
			{
				// CTRL-110: rollout id = round · episodes + episode (unique within the fold).
				record_trajectory(controller, traj, cfg, (it * cfg.episodes_per_round + ep) as u32, &mut rec);
				n_trained += 1;
				stats.train_steps += traj.steps;
			}
		}
		if let Some(h) = fit(&rec, it)?
		{
			controller.set_mlp_head_core(h)?;
		}
		history_scores.extend_from_slice(&round_scores);
		let (n_motors, lvls) = (controller.num_motors(), controller.levels_per_motor());
		let (fit_v, mean_err_rad, stable_rate, mean_jerk, mean_mono) =
			eval_closed_loop_rs(controller, &mut sim, cfg, &mut rng, target, cfg.full_tilt_deg.to_radians(), n_motors, lvls);
		stats.iter_fitness.push(fit_v);
		stats.iter_mean_err_deg.push(mean_err_rad.to_degrees());
		stats.iter_stable_rate.push(stable_rate);
		stats.iter_tilt_deg.push(tilt_rad.to_degrees());
		stats.iter_n_trained.push(n_trained);
		// MLP: "cells written" carries the round's NEW records (documented on the PyO3 entry).
		stats.iter_cells_written.push(rec.n);
		stats.iter_mean_episode_reward.push(mean_ep_reward);
		stats.iter_motor_jerk_mean.push(mean_jerk);
		stats.iter_mono_violations.push(mean_mono);
		if cfg.keep_best_checkpoint && fit_v > best_fit
		{
			best_fit = fit_v;
			best_head = controller.mlp_head_ref().cloned();
		}
	}
	if let Some(h) = best_head
	{
		controller.set_mlp_head_core(h)?;
	}
	Ok(stats)
}

fn array_f32(a: &PyReadonlyArray1<'_, f32>, what: &str) -> Result<Vec<f32>, String>
{
	a.as_slice().map(|s| s.to_vec()).map_err(|e| format!("dagger_train_mlp: {what} is not a contiguous float32 array: {e}"))
}

/// CTRL-84 (ABI 71): DAgger-train the controller's MLP head in place (one fold; call once per
/// fold seed, as dagger_train_batch_inplace does for the WNN). The controller must carry the
/// INITIAL head (WnnController.set_mlp_head). After each round's gated rollouts are recorded,
/// `fit_callback(feats, targets, n, in_dim, out_dim, round, seg)` is called with the round's NEW
/// records as flat numpy arrays (feats float32 [n * in_dim] = the HEAD input, targets float32
/// [n * out_dim] — the per-bank raw-decode targets in [0, 1] — and, CTRL-110 / ABI 84, seg
/// uint32 [n] = each record's rollout id, unique within the fold, records of one rollout
/// consecutive and in decision order); it returns None (keep the head) or (hidden: list[int],
/// kind: str ("relu" | "elu", optional "+ln"), shift, scale, params: float32 arrays) — the new
/// head (same observation spec as the installed one), which the next round flies — or, CTRL-168 /
/// ABI 108, a DWC wire tuple ("dwc", ...; dwc_pyapi.rs), installed as a DWC head. Returns
/// TrainStats with iter_cells_written = the round's record count (no cells are written).
#[pyfunction]
#[pyo3(signature = (controller, cfg, fit_callback, target_rpy = [0.0, 0.0, 0.0], seed = 0))]
pub fn dagger_train_mlp(
	py: Python<'_>,
	controller: &mut WnnController,
	cfg: RewardGatedConfigPacked,
	fit_callback: PyObject,
	target_rpy: [f32; 3],
	seed: u64,
) -> PyResult<TrainStats>
{
	let Some(obs) = controller.mlp_head_ref().map(|h| h.obs().clone())
	else
	{
		return Err(pyo3::exceptions::PyValueError::new_err("dagger_train_mlp: the controller has no MLP head (install the initial head first)"));
	};
	let in_dim = obs.dim(controller.num_features(), controller.num_motors());
	let out_dim = controller.num_motors();
	let mut py_err: Option<PyErr> = None;
	let mut fit = |rec: &MlpRecords, round: usize| -> Result<Option<MlpHead>, String> {
		let args = (
			rec.feats.clone().into_pyarray(py),
			rec.targets.clone().into_pyarray(py),
			rec.n,
			in_dim,
			out_dim,
			round,
			rec.seg.clone().into_pyarray(py),
		);
		let r = match fit_callback.call1(py, args)
		{
			Ok(r) => r,
			Err(e) =>
			{
				let msg = format!("dagger_train_mlp: fit_callback raised: {e}");
				py_err = Some(e);
				return Err(msg);
			}
		};
		if r.is_none(py)
		{
			return Ok(None);
		}
		let r = r.bind(py);
		// CTRL-168 (ABI 108): a DWC fitter returns the DWC wire tuple (dwc_pyapi.rs).
		if crate::dwc_pyapi::is_dwc_tuple(r)
		{
			return crate::dwc_pyapi::head_from_tuple(r, out_dim).map(|net| Some(MlpHead::new_dwc(obs.clone(), net)));
		}
		let (hidden, kind, shift, scale, params): (Vec<usize>, String, PyReadonlyArray1<'_, f32>, PyReadonlyArray1<'_, f32>, PyReadonlyArray1<'_, f32>) =
			r.extract().map_err(|e| format!("dagger_train_mlp: fit_callback must return None or (hidden, kind, shift, scale, params as float32 arrays): {e}"))?;
		let (act, ln) = parse_kind(&kind)?;
		MlpHead::new_full(
			in_dim,
			hidden,
			out_dim,
			act,
			ln,
			obs.clone(),
			array_f32(&shift, "shift")?,
			array_f32(&scale, "scale")?,
			array_f32(&params, "params")?,
		)
		.map(Some)
	};
	let res = dagger_train_mlp_with(controller, &cfg, target_rpy, seed, &mut fit);
	match (res, py_err)
	{
		(Ok(s), _) => Ok(s),
		(Err(_), Some(e)) => Err(e),
		(Err(m), None) => Err(pyo3::exceptions::PyValueError::new_err(m)),
	}
}
