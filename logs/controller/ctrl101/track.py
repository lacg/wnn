"""CTRL-101 Phase A: the figure-8 TRACKING read (docs/ctrl101_trajectory_tracking_design.md §6). REPORT-ONLY.

A sibling of ctrl83/allin.py: the same 35 TEST units (99990101-135) × 100 episodes, the same cells (`nom` /
`all`, ctrl83/cells.py — the all-in perturbations combine with tracking unchanged, §1.4), the same scorers
(never reimplemented). The only differences: the episodes fly the TEST reference (phase 0, d = +1, no
rotation, 1 s smoothstep ramp, then `laps` periods — steps = ramp + laps·T, track_test_steps) and every
scorer call carries `track` + `track_out` (the 7-float per-episode sink), aggregated by §6.1
(wnn.control.tracking.summarize_sink: success-conditioned means + the pooled RMSE).

  track.py score <controller> --T 5.5 [--cell all] [--laps 4]   score one controller (skips a cached result)
  track.py run [--T 15,5.5,3.5] [--cell all] [--controllers k1,k2]   every controller x T, resumable

controller = a cells.py id (WNN arm / sN, the T0 control = the hold-trained base re-scored here) | mpcofA | pid |
             lqi | mpcofB (row B: the cargo probe rival_probe_tests::test_units_rival_rows_track, rows A / B /
             B88 = CTRL-88 TUNED — the comparator) | an MLP id of ctrl84/mlp_ids.py (CTRL-108, e.g. mlptrc_sN: the
             VAL-selected head flown on its paired WNN's run — argv, plant, episodes, spec, thresholds, tracking-reference
             law and clamp — through the SAME scorer call, ControllerEvaluator.score_mlp; summary tag None, paired = the
             WNN tag).
Every row flies the Amendment-1 tracking law where it has a law (teacher / MPCOF rows / LQI: a_ref(t+0.15) +
k_d·v_ref(t+0.15), k_d = the airframe constant; the PID row here is the DERIVED-outer diagnostic — the firmware
position PID is Phase B). The D5 clamp is 40° for G5 and the rivals (Amendment 2: G5 and every tracking law use
the EXACT thrust-vector map). A WNN's own tilt-reference law keeps its genome's clamp unless
--track-tilt-clamp-deg D overrides it at test time (wnn.control.tracking.tilt_clamp_override): the T0 control (a
hold genome, 30°) is read with --track-tilt-clamp-deg 40 so every tracking row shares 40° except the firmware PID
(as-is, ±20°, Phase B). The override is recorded in the cache (student_tilt_clamp) and in its file name (__clampD).
Cache: data/<k>__track_<cell>[+pos-<spec>-<hash>][+ai-<mode>]_fig8_T<T>[__clampD].json (the sensor = ALLIN_POS_SENSOR). Gate: row A of the cargo probe == this script's mpcofA
(RMSE3 to 1e-4 m, fails equal) when that cache exists.

CTRL-103 (docs/ctrl103_tr_alt_integral_prereg.md): --alt-integral {pi,pole3} re-scores a RIVAL row (mpcofA / pid /
lqi) with the L3 altitude integrator in its altitude law (EpisodeConfig.alt_integral, report-only context rows,
'+ai-<mode>' in the cache name). Off (default) = the CTRL-101 behaviour, byte-identical cache names. A WNN row carries
its run's own setting (its argv); row B (mpcofB, the cargo probe) is refused until the probe fixture carries it.
"""
import argparse, dataclasses as dc, json, math, os, re, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ctrl83"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ctrl93"))
sys.path.insert(0, "/Users/lacg/wnn/scripts")

DATA = os.environ.get("TRACK_DATA", os.path.join(HERE, "data"))
RAMP_S, LEAD_S, CRASH_M, TILT_DEG = 1.0, 0.15, 1.0, 40.0
RIVAL_IDS = ("mpcofB", "mpcofA", "pid", "lqi")
# SMOKE ONLY: TRACK_UNITS=n scores the first n TEST units (the cache dir must then be a scratch TRACK_DATA).
SMOKE_UNITS = int(os.environ.get("TRACK_UNITS", "0") or 0)


def scored_units():
	import score_cell as S
	return S.UNITS[:SMOKE_UNITS] if SMOKE_UNITS else S.UNITS


def base(k, cell, t, clamp=None, ai="off"):
	"""Cache stem. The scoring position sensor (ALLIN_POS_SENSOR, cells.pos_sensor_tag: '+pos-mocap-<hash>', '' for
	the truth) is part of the name, as in ctrl83/allin.py: a mocap read and a truth read never share a cache."""
	import cells as C
	aitag = "" if ai == "off" else f"+ai-{ai}"
	return os.path.join(DATA, f"{k}__track_{cell}{C.pos_sensor_tag()}{aitag}_fig8_T{t:g}" + (f"__clamp{clamp:g}" if clamp is not None else ""))


def track_ec(ec0, cell, t, laps):
	"""The scored config: the cell's stressed plant, the TEST reference at period t, D5's 40° clamp."""
	import long_score as L
	from wnn.control._accel import track_test_steps
	from wnn.control.track_config import TrackConfig
	steps, _ = track_test_steps(float(t), float(laps), RAMP_S, float(ec0.dt))
	ec, _ = L.long_ec(ec0, cell, steps * float(ec0.dt))
	tr = TrackConfig(lead_s=LEAD_S, ramp_s=RAMP_S, crash_m=CRASH_M, max_tilt_deg=TILT_DEG, eval_period_s=float(t))
	return dc.replace(ec, steps_per_episode=steps, track=tr, pos_max_tilt_rad=tr.max_tilt_rad()), steps


class SinkCall:
	"""score_cell.Capture plus the per-episode tracking sink of the ONE scorer call."""
	def __init__(self, name, cell, role):
		import score_cell as S
		self.cap = S.Capture(name, cell, role)
		self.cap.A.__dict__[name] = self
		self.sink = []

	def __call__(self, *aa, **kk):
		if self.cap.floor is not None:
			aa, kk = self.cap._select(aa, kk)
		self.cap.calls.append((aa, kk))
		self.sink = []
		return self.cap.real(*aa, **{**kk, "track_out": self.sink})

	def restore(self):
		setattr(self.cap.A, self.cap.name, self.cap.real)


def score_wnn(k, cell, t, laps, clamp=None, mlp=None):
	"""mlp (CTRL-108): an MlpPayload; k is then the paired WNN id whose run supplies everything, and the scored
	controller is that head on the same spec (ev.score_mlp) — the WNN path otherwise unchanged."""
	import score_cell as S
	from wnn.control.phased_ga import _test_thresholds, _rg_config, _ctl_load
	from wnn.control.evaluator import ControllerEvaluator
	from wnn.seeds import resolve_seed_set
	tag, _, a, ec0 = S.load_run(k)
	seeds = resolve_seed_set(base=a.base_seed, run_index=0, train=a.train_seed, test=a.test_seed, val=a.val_seed)
	pay = _ctl_load(f"/Users/lacg/wnn/logs/controller/ctrl48/{tag}_winner.yaml.gz")
	spec, genome = pay["spec"], pay["best_genome"]
	thr = _test_thresholds(a, ec0, spec, S.UNITS[0], seeds.train, use_score=True)   # NOMINAL 2 s fit
	from wnn.control.tracking import tilt_clamp_override
	spec, prov = tilt_clamp_override(spec, clamp)   # Amendment 2: test-time only, the cells are untouched
	ec, steps = track_ec(ec0, cell, t, laps)
	if mlp is not None:   # CTRL-110: a preview head's tables carry its preview tail
		from wnn.control.mlp_payload import with_preview_tail
		ec = with_preview_tail(ec, mlp)
	units, metrics = [], []
	for unit in scored_units():
		call = SinkCall("score_controllers_cpu", cell, "wnn")
		try:
			ev = ControllerEvaluator(spec, num_eval_episodes=S.pool_episodes(a, cell), seed=unit, episode_config=ec,
			                         thresholds=thr, rg_config=_rg_config(a, ec, unit), max_train_workers=1,
			                         num_eval_folds=a.num_eval_folds, max_eval_workers_gpu=False)
			m = ev.score_genomes([genome])[0] if mlp is None else ev.score_mlp([mlp])[0]
		finally:
			call.restore()
		units.append(_unit_sink(call, unit, a.test_episodes, steps))
		metrics.append((m.mean_attitude_error_deg, m.mean_steady_error_deg))
	return tag, units, metrics, prov


def _unit_sink(call, unit, episodes, steps):
	if len(call.cap.calls) != 1:
		sys.exit(f"CTRL101 GATE FAIL: u{unit}: {len(call.cap.calls)} scorer calls, expected 1")
	if len(call.sink) != 7 * int(episodes):
		sys.exit(f"CTRL101 GATE FAIL: u{unit}: sink has {len(call.sink) // 7} episodes, expected {episodes}")
	return list(call.sink)


def score_rival(k, cell, t, laps, ai="off"):
	import score_cell as S, cells as C
	from wnn.control import classical_baseline as CB
	tag, _, a, ec0 = S.load_run("l2bnm_s1")
	ec, steps = track_ec(ec0, cell, t, laps)
	if ai != "off":
		ec = dc.replace(ec, alt_integral=ai)   # CTRL-103: the rival's altitude law carries the L3 integrator
	_, tid, hold, est, label = {r[0]: r for r in C.RIVALS}[k]
	hold = int(a.action_repeat) if hold is None else hold
	units, metrics = [], []
	for unit in scored_units():
		call = SinkCall("score_classical_baseline", cell, "rival")
		try:
			draw = CB.HoldoutDraw(seed=unit, episodes=S.pool_episodes(a, cell), steps=steps, eval_folds=a.num_eval_folds)
			r = CB.teacher_metrics(ec, draw, CB.TeacherFeed(use_estimator=est), tid, hold, label)
		finally:
			call.restore()
		units.append(_unit_sink(call, unit, a.test_episodes, steps))
		metrics.append((r["mean_attitude_error_deg"], r["mean_steady_error_deg"]))
	return None, units, metrics, None   # prov: rivals fly their own law (no clamp override)


def score_rowb(cell, t, laps, ai="off"):
	"""Row B (and A / B88) through the cargo probe on a fixture of THIS cell at period t."""
	import cells as C, rowb as R, ctrl_indi_val_fixture as F
	from score_cell import load_run
	from wnn.control._accel import score_classical_baseline
	_, _, a, ec0 = load_run("l2bnm_s1")
	ec, steps = track_ec(ec0, cell, t, laps)
	ec = dc.replace(ec, track=None)  # the fixture carries the reference as ONE line, built in Rust
	if ai != "off":
		ec = dc.replace(ec, alt_integral=ai)   # CTRL-103 Amendment 1: the fixture (ABI 80) carries the L3 mode
	fix = os.path.join(DATA, "fixtures", f"{cell}_fig8_T{t:g}" + ("" if ai == "off" else f"_ai-{ai}"))
	os.makedirs(fix, exist_ok=True)
	fl, n = C.floor_of(cell), int(a.test_episodes)
	for unit in (int(u) for u in a.test_seeds):
		if fl is None:
			f = F._with_defaults(F._fields(a, ec, unit), score_classical_baseline)
		else:
			a.test_episodes = C.FLOOR_POOL
			try:
				f = F._with_defaults(F._fields(a, ec, unit), score_classical_baseline)
			finally:
				a.test_episodes = n
			f, _ = C.floor_args(f, "rival", fl, n)
		lines = [F._line("unit_seed", unit)] + [F._line(kk, v) for kk, v in f.items()] + [F._line("track_fig8", [t, RAMP_S, LEAD_S, CRASH_M])]
		open(os.path.join(fix, f"unit_{unit}.txt"), "w").write("\n".join(lines) + "\n")
	env = {**os.environ, "PYO3_PYTHON": R.PY, "WNN_RIVAL_TRACK_FIXTURE": fix, "RAYON_NUM_THREADS": os.environ.get("RAYON_NUM_THREADS", "3")}
	cmd = ["nice", "-n", "15", "cargo", "test", "--release", "-p", "ram_controller", "--lib", "--no-default-features",
	       "rival_probe_tests::test_units_rival_rows_track", "--", "--ignored", "--nocapture", "--test-threads", "1"]
	p = subprocess.run(cmd, cwd=R.ACC, env=env, capture_output=True, text=True)
	rx = re.compile(r"\[track\] row (\w+): succ ([\d.]+) RMSE3 ([\d.na]+) RMSExy ([\d.na]+) RMSExy_pooled ([\d.na]+)(?: MEDxy ([\d.na]+))? max ([\d.na]+) fails (\d+)/(\d+)")
	rows = {m.group(1): dict(success_pct=float(m.group(2)), rmse3=float(m.group(3)), rmse_xy=float(m.group(4)),
	                         rmse_xy_pooled=float(m.group(5)), med_xy=float(m.group(6) or "nan"), max3=float(m.group(7)),
	                         fails=int(m.group(8)), episodes=int(m.group(9))) for m in rx.finditer(p.stdout)}
	if p.returncode != 0 or sorted(rows) != ["A", "B", "B88"]:
		sys.exit(f"CTRL101 GATE FAIL: row-B tracking probe failed (rc {p.returncode}):\n{(p.stdout + p.stderr)[-3000:]}")
	for r in rows.values():   # CTRL-110: the probe's `fails` IS the crashed count (CellSummary::crashes) = track-fail
		r["track_fail"], r["track_fail_pct"] = r["fails"], 100.0 * r["fails"] / max(r["episodes"], 1)
	return rows


def summary(k, tag, cell, t, units, metrics, laps):
	import numpy as np
	from wnn.control.tracking import summarize_sink
	pooled = [x for u in units for x in u]
	s = summarize_sink(pooled)
	errs, steadys = zip(*metrics)
	return dict(controller=k, tag=tag, experiment=f"track fig8 T={t:g}", cell=cell, period_s=t, laps=laps, units=len(units),
	            **s, err=float(np.mean(errs)), steady=float(np.mean(steadys)), abi=int(__import__("ram_controller").ABI_VERSION))


def score(k, cell, t, laps, clamp=None, ai="off"):
	import cells as C
	from score_cell import M   # ctrl84/mlp_ids.py (CTRL-108: the MLP baseline as a scorable kind here too)
	student = C.is_wnn(k) or M.is_mlp(k)   # flies the paired spec's own tilt-reference law (WNN, or an MLP head on it)
	if clamp is not None and not student:
		sys.exit(f"--track-tilt-clamp-deg is a WNN (student tilt law) override; {k} already flies the {TILT_DEG:g}° clamp")
	if ai != "off" and student:
		sys.exit(f"--alt-integral is a RIVAL re-score; the WNN {k} carries its run's own --alt-integral (argv)")
	out = base(k, cell, t, clamp, ai) + ".json"
	if os.path.exists(out):
		return
	t0 = time.time()
	if k == "mpcofB":
		rows = score_rowb(cell, t, laps, ai)
		s = dict(controller=k, tag=None, experiment=f"track fig8 T={t:g}", cell=cell, period_s=t, laps=laps, units=35,
		         **rows["B88"], rows=rows, gate=_gate_row_a(cell, t, rows["A"], ai), abi=int(__import__("ram_controller").ABI_VERSION))
		if ai != "off":
			s["alt_integral"] = ai
	elif M.is_mlp(k):
		from wnn.control.mlp_payload import MlpPayload
		tag, units, metrics, prov = score_wnn(M.base_id(k), cell, t, laps, clamp, mlp=MlpPayload.load(M.payload_path(k)))
		s = summary(k, None, cell, t, units, metrics, laps)
		s["paired"], s["mlp_payload"] = tag, M.payload_path(k)
		s["student_tilt_clamp"] = prov or "paired genome's own (the MLP head flies the paired spec's tilt-reference law)"
	else:
		tag, units, metrics, prov = score_wnn(k, cell, t, laps, clamp) if C.is_wnn(k) else score_rival(k, cell, t, laps, ai)
		s = summary(k, tag, cell, t, units, metrics, laps)
		s["student_tilt_clamp"] = prov or ("genome's own" if C.is_wnn(k) else f"{TILT_DEG:g}deg (rival law)")
		if ai != "off":
			s["alt_integral"] = ai
	s["wall_s"] = round(time.time() - t0, 1)
	json.dump(s, open(out + ".tmp", "w"), indent=1)
	os.replace(out + ".tmp", out)
	print(f"[track] {k + ('' if ai == 'off' else '+ai-' + ai):10s} {cell} T={t:g} succ {s['success_pct']:.1f} RMSE3 {s['rmse3']:.4f} RMSExy {s['rmse_xy']:.4f} "
	      f"max {s.get('max3', float('nan')):.4f} fails {s['fails']}/{s['episodes']} track-fail {s.get('track_fail', '?')}/{s['episodes']} "
	      f"| {s['wall_s']}s", flush=True)


def _gate_row_a(cell, t, a_row, ai="off"):
	p = base("mpcofA", cell, t, None, ai) + ".json"
	if not os.path.exists(p):
		return "row-A gate n/a (no mpcofA cache yet)"
	r = json.load(open(p))
	if int(r.get("units", 0)) != 35:
		return f"row-A gate n/a (mpcofA cache has {r.get('units')} units — a smoke cache)"
	if abs(r["rmse3"] - a_row["rmse3"]) > 1e-4 or r["fails"] != a_row["fails"]:
		sys.exit(f"CTRL101 GATE FAIL: probe row A {a_row} != track.py mpcofA {r['rmse3']:.4f} / {r['fails']}")
	return "row-A gate ok"


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("cmd", choices=("score", "run"))
	ap.add_argument("what", nargs="*")
	ap.add_argument("--T", default="15,5.5,3.5", help="figure period(s), s (TEST set: 15,5.5,3.5)")
	ap.add_argument("--cell", choices=("nom", "all"), default="all", help="all = THE read (D1); nom = the literature table")
	ap.add_argument("--laps", type=float, default=4.0)
	ap.add_argument("--controllers", default=",".join(RIVAL_IDS))
	ap.add_argument("--track-tilt-clamp-deg", type=float, default=None,
	                help="test-time override of a WNN's tilt-reference clamp (default: the genome's own); the T0 control "
	                     "is read with 40 so every tracking row shares the 40° clamp (Amendment 2)")
	ap.add_argument("--alt-integral", choices=("off", "pi", "pole3"), default="off",
	                help="CTRL-103: re-score a RIVAL row with the L3 altitude integrator (report-only; '+ai-<mode>' cache)")
	o = ap.parse_args()
	os.makedirs(DATA, exist_ok=True)
	periods = [float(x) for x in o.T.split(",")]
	ks = o.what if o.cmd == "score" else o.controllers.split(",")
	for k in ks:
		for t in periods:
			score(k, o.cell, t, o.laps, o.track_tilt_clamp_deg, o.alt_integral)


if __name__ == "__main__":
	main()
