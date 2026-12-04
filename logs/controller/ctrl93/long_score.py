"""CTRL-93 long-flight probe: score ONE (controller x cell x horizon) on the 35 TEST units. REPORT-ONLY.

  long_score.py <controller> <cell> <seconds> <out.npz>
    controller: l2bnm_s1..s3 | mpcofA | pid | lqi      (row B = rowb_long.py, the cargo probe)
                | mlpa_sN / mlpb_sN (CTRL-84: the VAL-selected MLP head flown on the paired l2bnm sN run's
                  plant / episodes / spec via ControllerEvaluator.score_mlp — the SAME Rust call + gates)
    cell      : nom | all  (ctrl83/cells.py; `all` = Amendment 5, T/W >= 1.44 floor + pool resampling)
    seconds   : episode length; steps = seconds / dt (dt = 1 ms)

The ONLY change vs ctrl83/score_cell.py is EpisodeConfig.steps_per_episode on the SCORED config. The WNN's
thermometer thresholds are fitted on the NOMINAL 2 s config (ec0, untouched), exactly as the stress cells do.
Episodes per unit = the run's TEST count (100), so the floored cell uses cells.floor_args unchanged and the
row-B probe (asserts 100/unit) flies the identical episodes.

Per unit stored: [unit, stable, err deg, steady deg, fails, diverged, episodes_hold, err_yaw deg, pos m, track_fail]
(pos = column 8, added 28/11 for the all-in standard table; caches written before it have 8 columns).
CTRL-110 (04/12): column 9 = TRACK-FAIL episodes — the sim diverged, or the TRUE 3-D distance from the reference (the
hold setpoint here) exceeded 1 m at any step (controller/track_fail.rs, the D7 rule; the scorers' opt-in fail_out,
measurement only). The SAME verdict for every row (WNN, MLP, PPO, rivals; row B via the cargo probe). Caches written
before it have 9 columns.
CTRL-114 (04/12, docs/ctrl114_failure_definitions_vs_literature.md §3.1, Luiz: two column blocks): columns 10-15 =
[n_succ, tilt deg, tilt_succ deg, pos_succ m, err_roll deg, err_pitch deg] — the LITERATURE block from the scorers' opt-in
lit_out (score_cell.LIT_COLS / lit_unit; controller/track_fail.rs): n_succ = episodes NOT track-failed; tilt = roll/pitch-only
err (thrust-axis angle, heading-invariant) over every episode on err's steps; tilt_succ / pos_succ = over the n_succ episodes
(NaN when none); err_roll / err_pitch = the axis split's whole-episode roll / pitch means, DEGREES for every row. Measurement
only: columns 0-9 are unchanged. Caches written before it have 10 columns.
  WNN    diverged = exact (episode-tail sink sentinel: a diverged episode = SENT); episodes_hold from axis_out.
  rival  diverged = n/a here (the classical scorer has no per-episode output); episodes_hold from axes=True,
         so a run of length H/0.8 gives "diverged before H" = episodes_all - episodes_hold (report.py).
Gates (exit 2): WNN G1 (the evaluator's metrics == the one call's row) every unit; G2 plant identity WNN vs rival on unit 1;
G5 floor (both sides accept the same count) on unit 1; steps reached both calls.
"""
import dataclasses as dc, json, math, os, sys, time
# This checkout's ctrl83 (score_cell / cells), not a fixed path: a branch's scorer must import its own gates.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ctrl83"))
import numpy as np
import score_cell as S     # sets WNN_CONTROLLER_GPU_EVAL=0 at import
import cells as C
M = S.M                    # ctrl84/mlp_ids.py (score_cell imports it from its sibling ctrl84/)

SENT = 1.0e6              # diverged-episode sentinel (deg) in the WNN episode-tail sink
RIVAL = {r[0]: r for r in C.RIVALS}


class OneCall(S.Capture):
	"""score_cell's Capture, but the ONE scorer call also carries the per-episode sink + axis split (both
	measurement-only, pinned in Rust: the 20 metrics are unchanged). The evaluator gets the standard 20-metric
	row; the full row and the axis split are kept. Halves the WNN cost vs score + re-issue."""
	def __call__(self, *aa, **kk):
		if self.floor is not None:
			aa, kk = self._select(aa, kk)
		self.calls.append((aa, kk))
		self.ax, self.fl, self.lit = [], [], []
		self.rows = self.real(*aa, **{**kk, "axis_out": self.ax, "episode_errs": True, "tail_diverged_err_deg": SENT,
		                              "fail_out": self.fl, "lit_out": self.lit})
		return [list(r[:S.N_MET]) for r in self.rows]


class FailCall(S.LitCapture):
	"""score_cell's LitCapture for the RIVAL scorer: the CTRL-110 track-fail + CTRL-114 literature sinks on the flown call
	(measurement only: the 10-value row is unchanged, pinned in cargo ctrl110_track_fail_tests / ctrl114_lit_tests). The
	recorded call is the plain one."""


def long_ec(ec0, cell, seconds):
	ec = C.with_pos_sensor(C.apply(cell, ec0))  # CTRL-100: the sensor comes ONLY from ALLIN_POS_SENSOR (unset = the truth)
	steps = int(round(seconds / float(ec.dt)))
	return dc.replace(ec, steps_per_episode=steps), steps


def axes_get(ax, name):
	from wnn.control.classical_baseline import AXIS_FIELDS
	return float(ax[AXIS_FIELDS.index(name)])


def score_wnn(controller, cell, seconds, mlp=None):
	"""mlp (CTRL-84): an MlpPayload; `controller` is then the paired WNN id whose run supplies argv / plant /
	episodes / spec / thresholds, and the scored controller is that head (ev.score_mlp), not the winner."""
	import wnn.control._accel as A
	from wnn.control.phased_ga import _test_thresholds, _rg_config, _ctl_load
	from wnn.control.evaluator import ControllerEvaluator
	from wnn.seeds import resolve_seed_set
	tag, txt, a, ec0 = S.load_run(controller)
	seeds = resolve_seed_set(base=a.base_seed, run_index=0, train=a.train_seed, test=a.test_seed, val=a.val_seed)
	pay = _ctl_load(f"/Users/lacg/wnn/logs/controller/ctrl48/{tag}_winner.yaml.gz")
	spec, genome = pay["spec"], pay["best_genome"]
	thr = _test_thresholds(a, ec0, spec, S.UNITS[0], seeds.train, use_score=True)   # NOMINAL 2 s fit
	ec, steps = long_ec(ec0, cell, seconds)
	if mlp is not None:   # CTRL-110: a preview head's tables carry its preview tail
		from wnn.control.mlp_payload import with_preview_tail
		ec = with_preview_tail(ec, mlp)
	real = A.score_controllers_cpu
	U = []
	for unit in S.UNITS:
		cap = OneCall("score_controllers_cpu", cell, "wnn")
		try:
			ev = ControllerEvaluator(spec, num_eval_episodes=S.pool_episodes(a, cell), seed=unit, episode_config=ec,
			                         thresholds=thr, rg_config=_rg_config(a, ec, unit), max_train_workers=1,
			                         num_eval_folds=a.num_eval_folds, max_eval_workers_gpu=False)
			m = ev.score_genomes([genome])[0] if mlp is None else ev.score_mlp([mlp])[0]
		finally:
			A.score_controllers_cpu = real
		aa, kk = cap.calls[0]
		wkw = S.bound(real, aa, kk)
		if int(wkw["steps"]) != steps:
			S.die(f"{tag} u{unit}: WNN call steps {wkw['steps']} != {steps}")
		if len(cap.calls) != 1:
			S.die(f"{tag} u{unit}: {len(cap.calls)} scorer calls, expected 1")
		ax, row = list(cap.ax), cap.rows[0]
		if len(cap.fl) != 2 or int(cap.fl[1]) != a.test_episodes:
			S.die(f"{tag} u{unit}: track-fail sink {cap.fl} (expected [lost, {a.test_episodes}])")
		ne = int(row[S.N_MET]); ep = np.array(row[S.N_MET + 1:S.N_MET + 1 + ne])
		if ne != a.test_episodes:
			S.die(f"{tag} u{unit}: flew {ne} episodes, expected {a.test_episodes}")
		if abs(math.degrees(row[1]) - m.mean_attitude_error_deg) > 1e-9 or abs(math.degrees(row[5]) - m.mean_steady_error_deg) > 1e-9:
			S.die(f"{tag} u{unit}: G1 re-issued row != scored metrics")
		if unit == S.UNITS[0]:
			_, rcall, rreal, rkept = rival_call(a, ec, unit, RIVAL["mpcofA"], cell)
			S.plant_identity(wkw, S.bound(rreal, *rcall), unit)
			if cap.kept and rkept != cap.kept[0]:
				S.die(f"u{unit}: G5 the WNN and rival floors accepted {cap.kept[0]} vs {rkept}")
		st = float(row[2])
		lit = S.lit_unit(cap.fl, cap.lit, a.test_episodes, f"{tag} u{unit}")
		U.append([unit, st, math.degrees(row[1]), math.degrees(row[5]), round((1 - st) * ne), int((ep >= SENT).sum()),
		          axes_get(ax, "episodes_hold"), math.degrees(axes_get(ax, "err_yaw")), m.mean_position_error_m, lit[0]]
		         + lit[1:] + [math.degrees(axes_get(ax, "err_roll")), math.degrees(axes_get(ax, "err_pitch"))])
	return tag, a, steps, np.array(U)


def rival_call(a, ec, unit, rv, cell, axes=False):
	from wnn.control import classical_baseline as CB
	_, tid, hold, est, label = rv
	hold = int(a.action_repeat) if hold is None else hold
	cap = FailCall("score_classical_baseline", cell, "rival")
	try:
		draw = CB.HoldoutDraw(seed=unit, episodes=S.pool_episodes(a, cell), steps=ec.steps_per_episode,
		                      eval_folds=a.num_eval_folds)
		r = CB.teacher_metrics(ec, draw, CB.TeacherFeed(use_estimator=est), tid, hold, label, axes=axes)
	finally:
		setattr(cap.A, cap.name, cap.real)
	if len(cap.calls) != 1 or len(cap.calls[0][0][1]) != 4 * a.test_episodes:
		S.die(f"rival {rv[0]} u{unit}: bad call count / episode count")
	if int(cap.calls[0][0][3]) != int(ec.steps_per_episode):
		S.die(f"rival {rv[0]} u{unit}: steps {cap.calls[0][0][3]} != {ec.steps_per_episode}")
	r = {**r, "lit": S.lit_unit(cap.fl, cap.lit, a.test_episodes, f"rival {rv[0]} u{unit}")}
	return r, cap.calls[0], cap.real, (cap.kept[0] if cap.kept else None)


def score_rival(controller, cell, seconds):
	tag, txt, a, ec0 = S.load_run("l2bnm_s1")
	ec, steps = long_ec(ec0, cell, seconds)
	U = []
	for unit in S.UNITS:
		r, _, _, _ = rival_call(a, ec, unit, RIVAL[controller], cell, axes=True)
		st, n = float(r["stable_rate"]), a.test_episodes
		ax = r["axes"]
		if int(ax["episodes_all"]) != n:
			S.die(f"{controller} u{unit}: axes episodes_all {ax['episodes_all']} != {n}")
		U.append([unit, st, r["mean_attitude_error_deg"], r["mean_steady_error_deg"], round((1 - st) * n), -1,
		          float(ax["episodes_hold"]), math.degrees(float(ax["err_yaw"])), r["mean_position_error_m"], r["lit"][0]]
		         + r["lit"][1:] + [math.degrees(float(ax["err_roll"])), math.degrees(float(ax["err_pitch"]))])
	return tag, a, steps, np.array(U)


def main():
	controller, cell, seconds, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
	if cell not in ("nom", "all"):
		sys.exit("cell must be nom | all")
	t0 = time.time()
	if M.is_mlp(controller):
		from wnn.control.mlp_payload import MlpPayload
		tag, a, steps, U = score_wnn(M.base_id(controller), cell, seconds,
		                             mlp=MlpPayload.load(M.payload_path(controller)))
	elif C.is_wnn(controller):
		tag, a, steps, U = score_wnn(controller, cell, seconds)
	else:
		tag, a, steps, U = score_rival(controller, cell, seconds)
	meta = dict(controller=controller, cell=cell, seconds=seconds, steps=steps, tag=tag, units=len(U),
	            episodes=int(a.test_episodes), abi=int(__import__("ram_controller").ABI_VERSION),
	            wall_s=round(time.time() - t0, 1), err_yaw_units="deg", err_roll_pitch_units="deg",
	            columns=["unit", "stable", "err", "steady", "fails", "diverged", "episodes_hold", "err_yaw", "pos",
	                     "track_fail", "n_succ", "tilt", "tilt_succ", "pos_succ", "err_roll", "err_pitch"],
	            mlp_payload=M.payload_path(controller) if M.is_mlp(controller) else None)
	tmp = out + ".tmp.npz"
	np.savez(tmp, units=U, meta=json.dumps(meta))
	os.replace(tmp, out)
	m = U.mean(0)
	lt = S.lit_summary(U, 9)
	print(f"[ctrl93] {controller:9s} {cell:4s} {seconds:6.1f}s stable {100*m[1]:.2f} err {m[2]:.3f} steady {m[3]:.3f} "
	      f"pos {m[8]:.4f} fails {int(U[:,4].sum())} track-fail {lt['track_fail']} tilt {lt['tilt']:.3f} "
	      f"pos_succ {lt['pos_succ'] if lt['pos_succ'] is None else round(lt['pos_succ'], 4)} "
	      f"div {int(U[:,5].sum()) if U[0,5] >= 0 else 'n/a'} hold-reached {int(U[:,6].sum())} "
	      f"| {meta['wall_s']}s", flush=True)


if __name__ == "__main__":
	main()
