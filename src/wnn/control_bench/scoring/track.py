"""CTRL-101 Phase A: the figure-8 TRACKING read (docs/ctrl101_trajectory_tracking_design.md §6). REPORT-ONLY.

A sibling of scoring/allin.py: the same 35 TEST units (99990101-135) × 100 episodes, the same cells (`nom` /
`all`, scoring/stress_cells.py — the all-in perturbations combine with tracking unchanged, §1.4), the same scorers
(never reimplemented). The only differences: the episodes fly the TEST reference (phase 0, d = +1, no
rotation, 1 s smoothstep ramp, then `laps` periods — steps = ramp + laps·T, track_test_steps) and every
scorer call carries `track` + `track_out` (the tracking.SINK-float per-episode sink), aggregated by §6.1
(wnn.control.tracking.summarize_sink: success-conditioned means + the pooled RMSE).

  python -m wnn.control_bench.scoring.track score <controller> --T 5.5 [--cell all] [--laps 4]   score one controller (skips a cached result)
  python -m wnn.control_bench.scoring.track run [--T 15,5.5,3.5] [--cell all] [--controllers k1,k2]   every controller x T, resumable

controller = a registry controller id (WNN arm / sN, the T0 control = the hold-trained base re-scored here) | mpcofA | pid |
             lqi | mpcofB (row B: the cargo probe rival_probe_tests::test_units_rival_rows_track, rows A / B /
             B88 = CTRL-88 TUNED — the comparator) | an MLP id of registry/mlp_ids.py (CTRL-108, e.g. mlptrc_sN: the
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
Cache: data/<k>__track_<cell>[+pos-<spec>-<hash>][+ai-<mode>]_fig8_T<T>[__clampD].yaml (the sensor = ALLIN_POS_SENSOR). Gate: row A of the cargo probe == this script's mpcofA
(RMSE3 to 1e-4 m, fails equal) when that cache exists.

CTRL-103 (docs/ctrl103_tr_alt_integral_prereg.md): --alt-integral {pi,pole3} re-scores a RIVAL row (mpcofA / pid /
lqi) with the L3 altitude integrator in its altitude law (EpisodeConfig.alt_integral, report-only context rows,
'+ai-<mode>' in the cache name). Off (default) = the CTRL-101 behaviour, byte-identical cache names. A WNN row carries
its run's own setting (its argv); row B (mpcofB, the cargo probe) is refused until the probe fixture carries it.

CTRL-117 (controller ABI 85): the G5 TRACKING attitude-error reference (err / steady here) — led = the law's tilt on
a_ref(t + 0.15) (every ABI <= 84 read), now = on a_ref(t). A WNN / MLP row flies its run's OWN --track-att-ref (argv;
the cache name is unchanged: the run id already carries it); --track-att-ref sets the RIVAL rows (mpcofA / pid / lqi,
'+att-now' in the cache name) so a `now` arm's err / steady are read against rivals on the same reference. CTRL-123
(05/12/2026): given for a WNN / MLP row whose run flew the OTHER reference it is a test-time YARDSTICK override (the
flight is unchanged — obs, law and crash are reference-free; only err / steady move), recorded as '+att-<ref>' in the
cache name and run_track_att_ref in the cache, so a led parent is read under now beside a now arm (and the now arm under
led). Row B (mpcofB) reads led (CTRL-140, 08/12: the probe now reports err / steady per row, gated on row A == mpcofA).

OURS trk-stbl % per T (frozen by Luiz 11/12/2026 ~16:20 EST, Plane CTRL-114): trk_fail = the episodes that diverged OR
whose whole-episode mean attitude error (the same `err` above: geodesic incl. heading vs the G5 tracking law) exceeds
bar(T) = 5° + c_pt(T), c_pt = the err a PERFECT tracker is charged on the led reference (cargo
ctrl117_perfect_tracker_structural_penalty): TRK_BAR_DEG = 5.25 / 8.63 / 17.14° at T = 15 / 5.5 / 3.5 s. Never the hold's
5° fields (allin stable / att-fail): the cache keys are trk_fail / trk_stable_pct / bar_deg. No Rust change:
  WNN / MLP  each episode's mean err from the scorer's ABI-59 export on the SAME call (capture.SinkCall; diverged = SENT)
  rivals     score_classical_baseline's own per-episode verdict with stable_deg = bar(T) (HoldoutDraw.stable_deg; it
             feeds ep_stable only) — the unit's stable_rate × its episodes
  row B      the cargo probe on a fixture whose stable_deg = bar(T), its per-unit count printed as trk_fail
trk_stable_pct = floored (allin.floor_pct: one fail never prints 100.00). A T without a frozen bar gets no trk keys. A
cache written before has none (the table prints '?'); `backfill` re-scores a cached row, gates every existing field
equal (wall_s / abi / gate excepted) and appends the missing trk_fail / trk_stable_pct / bar_deg / trk_fail_abi and med3 / med3_abi.

  python -m wnn.control_bench.scoring.track backfill <controller> [--T ...] [--cell all]   add trk_fail to cached rows

CTRL-146 (controller ABI 90; docs/ctrl146_path_tasks_prereg.md): SHAPE reads beside the figure — --shape replaces --T
with SimpleFlight's other references (Chen et al. 2025 §V-A.1: pentagram:0.5 / pentagram:1 = Slow / Fast, zigzag, poly)
and the waypoint mission (waypoints, DRAFT rules), every one built in Rust (controller/ref_shape_spec.rs, ref_mission.rs;
TrackConfig.eval_shape). Same units, episodes, cells, scorers, law, clamp and D7 rule; the random shapes fly 100 fixed
per-episode draws (the same for every unit and controller). The cache stem ends in the shape tag instead of fig8_T<T>
(e.g. ..._pentagram-v1-l2.yaml, ..._waypoints.yaml) and adds succ_at_m / ep_max3 (+ the mission keys), all SUCCESS %
(scoring/track_shape_summary.py). A float read (the figure) is byte-identical to before. No trk keys (no frozen bar).

  python -m wnn.control_bench.scoring.track run --shape pentagram:0.5,pentagram:1,zigzag,poly,waypoints --controllers k1,k2
"""
import argparse
import dataclasses as dc
import os
import re
import subprocess
import sys
import time

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.registry import controller_ids as ids
from wnn.control_bench.registry import mlp_ids as M
from wnn.control_bench.scoring import stress_cells as C
from wnn.control_bench.scoring.allin import floor_pct
from wnn.control_bench.scoring.capture import SinkCall, TraceCall
from wnn.control_bench.scoring.published import SCORER, UNITS, bench_device, load_published, load_run, pool_episodes, scoring_device, unit_evaluator
from wnn.io import research_yaml as ry

RAMP_S, LEAD_S, CRASH_M, TILT_DEG = 1.0, 0.15, 1.0, C.TILT_CLAMP_DEG
RIVAL_IDS = ("mpcofB", "mpcofA", "pid", "lqi")
# Frozen 11/12/2026 (Luiz, CTRL-114): the track-stable bar per TEST period, 5° + the perfect tracker's led-reference cost.
TRK_BAR_DEG = {15.0: 5.25, 5.5: 8.63, 3.5: 17.14}


def trk_bar_deg(t):
	"""bar(T) in degrees, or None for a period without a frozen bar (no trk keys are then written) or a shape read."""
	return None if is_shape(t) else TRK_BAR_DEG.get(float(t))


def is_shape(t) -> bool:
	"""CTRL-146: a read is a figure period (float) or a shape name (str)."""
	return isinstance(t, str)


def read_tag(t) -> str:
	"""The cache-stem / fixture suffix: fig8_T<T> (unchanged) or the shape's Rust tag (pentagram-v1-l2, waypoints, ...)."""
	if not is_shape(t):
		return f"fig8_T{t:g}"
	from wnn.control._accel import track_shape_tag
	return str(track_shape_tag(t))


def read_label(t) -> str:
	"""The experiment label / '[track]' line field: 'T=<T>' (unchanged) or 'shape=<name>'."""
	return f"shape={t}" if is_shape(t) else f"T={t:g}"


def mission_layout(t):
	"""(mission floats per episode, waypoints, radii) of a shape read; (0, 0, []) for the figure."""
	if not is_shape(t):
		return (0, 0, [])
	from wnn.control._accel import track_mission_layout
	return track_mission_layout(t)


def sink_width(t) -> int:
	"""Floats per episode of the read's track_out sink: tracking.SINK, + the mission record for the waypoint mission."""
	from wnn.control.tracking import SINK
	return SINK + int(mission_layout(t)[0])


def smoke_units():
	"""SMOKE ONLY: TRACK_UNITS=n scores the first n TEST units (the cache dir must then be a scratch TRACK_DATA)."""
	return int(os.environ.get("TRACK_UNITS", "0") or 0)


def data_dir():
	return str(BenchPaths.from_env().track_data)


def scored_units():
	n = smoke_units()
	return UNITS[:n] if n else UNITS


def base(k, cell, t, clamp=None, ai="off", att="led", own="led", tpo=None):
	"""Cache stem. The scoring position sensor (ALLIN_POS_SENSOR, cells.pos_sensor_tag: '+pos-mocap-<hash>', '' for
	the truth) is part of the name, as in scoring/allin.py: a mocap read and a truth read never share a cache.
	CTRL-117: a row read on a reference other than its own (`own`: led for a rival, the run's for a WNN) carries
	'+att-<att>' — a rival on now, a WNN under the CTRL-123 yardstick override."""
	aitag = "" if ai == "off" else f"+ai-{ai}"
	atttag = "" if att == own else f"+att-{att}"
	return os.path.join(data_dir(), f"{k}__track_{cell}{C.pos_sensor_tag()}{C.err_ref_tag()}{aitag}{tpo_tag(tpo)}{atttag}_{read_tag(t)}" + (f"__clamp{clamp:g}" if clamp is not None else ""))


def tpo_tag(tpo) -> str:
	"""CTRL-152: a RIVAL row's stiff-teacher variant suffix (RivalVariant.tag: '+tpo-<w>' [+k-..]); '' = the published law.
	`tpo` here is a RivalVariant (ai stays its own argument) or None."""
	return "" if tpo is None else tpo.tag()


def with_tpo(ec, tpo):
	"""CTRL-152 (ABI 97): the rival flies the variant's omega_n (its G5 reference stays the read's); None = unchanged."""
	return ec if tpo is None else tpo.edit(ec)


def run_att_ref(ec0) -> str:
	"""CTRL-117: the run's own --track-att-ref ('led' for every run without it, and for a hold run)."""
	tr = getattr(ec0, "track", None)
	return str(getattr(tr, "att_ref", "led")) if tr is not None else "led"


def track_ec(ec0, cell, t, laps, att="led"):
	"""The scored config: the cell's stressed plant, the TEST reference at period t, D5's 40° clamp, the G5 tracking
	reference `att` (CTRL-117: the WNN's own, or the rival rows' --track-att-ref)."""
	from wnn.control_bench.scoring import long_score as L
	from wnn.control._accel import track_test_steps
	from wnn.control.track_config import TrackConfig
	if is_shape(t):   # CTRL-146: the shape's TEST length (Rust), laps unused
		tr = TrackConfig(lead_s=LEAD_S, ramp_s=RAMP_S, crash_m=CRASH_M, max_tilt_deg=TILT_DEG, eval_shape=t, att_ref=att)
		steps, _ = tr.shape_steps(float(ec0.dt))
		ec, _ = L.long_ec(ec0, cell, steps * float(ec0.dt))
		return dc.replace(ec, steps_per_episode=steps, track=tr, pos_max_tilt_rad=tr.max_tilt_rad()), steps
	steps, _ = track_test_steps(float(t), float(laps), RAMP_S, float(ec0.dt))
	ec, _ = L.long_ec(ec0, cell, steps * float(ec0.dt))
	tr = TrackConfig(lead_s=LEAD_S, ramp_s=RAMP_S, crash_m=CRASH_M, max_tilt_deg=TILT_DEG, eval_period_s=float(t), att_ref=att)
	return dc.replace(ec, steps_per_episode=steps, track=tr, pos_max_tilt_rad=tr.max_tilt_rad()), steps


def score_wnn(k, cell, t, laps, clamp=None, mlp=None, att=None, device=None, unit_seeds=None):
	"""mlp (CTRL-108): an MlpPayload; k is then the paired WNN id whose run supplies everything, and the scored
	controller is that head on the same spec (ev.score_mlp) — the WNN path otherwise unchanged. att (CTRL-123): the
	G5 yardstick override (None = the run's own). device (CTRL-173): "cpu" (the published caches' scorer) | "gpu"
	(the Metal scorer, controller ABI >= 115: the tracking sink is byte-identical); unit_seeds: None = the TEST units."""
	pc = load_published(k)   # thresholds: the NOMINAL 2 s fit on the genome's own spec
	units, metrics, prov = score_pc(pc, cell, t, laps, scored_units() if unit_seeds is None else unit_seeds, clamp, mlp, att=att, device=device)
	return pc.tag, units, metrics, prov


def score_pc(pc, cell, t, laps, unit_seeds, clamp=None, mlp=None, tracer=None, att=None, device=None):
	"""score_wnn's body on an already-loaded PublishedController over `unit_seeds` (the TEST units for every read;
	a run's VAL units for the CTRL-116 #0 selection probe). tracer (CTRL-116 #0): an object with `.eps` (episodes to
	trace, <= 32) and `.take(unit, rows, sink)`, handed each unit's trace rows right after its call (capture.TraceCall)
	so a 35-unit trace never sits in memory at once."""
	from wnn.control.tracking import tilt_clamp_override
	spec, prov = tilt_clamp_override(pc.spec, clamp)   # Amendment 2: test-time only, the cells are untouched
	ec, steps = track_ec(pc.ec0, cell, t, laps, att or run_att_ref(pc.ec0))   # CTRL-117: the run's own G5 reference
	if mlp is not None:   # CTRL-110: a preview head's tables carry its preview tail
		from wnn.control.mlp_payload import with_preview_tail
		ec = with_preview_tail(ec, mlp)
	units, metrics = [], []
	for unit in unit_seeds:
		device = device or bench_device()
		name = SCORER[device]
		call = SinkCall(name, cell, "wnn") if tracer is None else TraceCall(name, cell, "wnn", tracer.eps)
		try:
			with scoring_device(device):
				ev = unit_evaluator(pc, spec, ec, unit, cell, gpu=device == "gpu")
				m = ev.score_genomes([pc.genome])[0] if mlp is None else ev.score_mlp([mlp])[0]
		finally:
			call.restore()
		units.append(_unit_sink(call, unit, pc.a.test_episodes, steps, sink_width(t)))
		metrics.append((m.mean_attitude_error_deg, m.mean_steady_error_deg, trk_fails_from_errs(call.ep_errs, trk_bar_deg(t))))
		if tracer is not None:
			tracer.take(unit, call.rows, units[-1])
	return units, metrics, prov


def trk_fails_from_errs(ep_errs, bar):
	"""One WNN unit (one controller): the episodes that diverged (SENT) OR whose mean err > bar; None without a bar."""
	from wnn.control_bench.scoring.capture import SENT
	if bar is None:
		return None
	if len(ep_errs) != 1:
		sys.exit(f"TRACK GATE FAIL: {len(ep_errs)} controllers' episode errs in the track call, expected 1")
	return sum(1 for e in ep_errs[0] if e >= SENT or e > bar)


def trk_fails_from_rate(stable_rate, sink, bar):
	"""One rival unit: its scorer's own verdict at stable_deg = bar (diverged OR mean err > bar), as rate × the unit's
	episode count (the tracking.SINK-float sink); None without a bar."""
	from wnn.control.tracking import SINK
	if bar is None:
		return None
	return int(round((1.0 - float(stable_rate)) * (len(sink) // SINK)))


def trk_fields(trk_fail, episodes, bar) -> dict:
	"""The OURS trk-stbl % cache keys; {} when there is no count (no frozen bar, or an old probe build)."""
	if trk_fail is None or bar is None:
		return {}
	return dict(trk_fail=int(trk_fail), trk_stable_pct=floor_pct(int(trk_fail), int(episodes)), bar_deg=float(bar))


def _unit_sink(call, unit, episodes, steps, width=7):
	"""width (CTRL-146): floats per episode — 7, or 7 + the mission record on the waypoint mission."""
	if len(call.cap.calls) != 1:
		sys.exit(f"CTRL101 GATE FAIL: u{unit}: {len(call.cap.calls)} scorer calls, expected 1")
	if len(call.sink) != width * int(episodes):
		sys.exit(f"CTRL101 GATE FAIL: u{unit}: sink has {len(call.sink) // width} episodes, expected {episodes}")
	return list(call.sink)


def score_rival(k, cell, t, laps, ai="off", att="led", tpo=None):
	from wnn.control import classical_baseline as CB
	from wnn.control_bench.fair.hook import armed
	tag, _, a, ec0 = load_run("l2bnm_s1")
	ec, steps = track_ec(ec0, cell, t, laps, att)
	if ai != "off":
		ec = dc.replace(ec, alt_integral=ai)   # CTRL-103: the rival's altitude law carries the L3 integrator
	ec = with_tpo(ec, tpo)
	_, tid, hold, est, label = ids.rival(k)
	hold = int(a.action_repeat) if hold is None else hold
	units, metrics = [], []
	for unit in scored_units():
		call = SinkCall("score_classical_baseline", cell, "rival")
		try:
			draw = CB.HoldoutDraw(seed=unit, episodes=pool_episodes(a, cell), steps=steps, eval_folds=a.num_eval_folds,
			                      stable_deg=_rival_stable_deg(t))
			with armed(k):
				r = CB.teacher_metrics(ec, draw, CB.TeacherFeed(use_estimator=est), tid, hold, label)
		finally:
			call.restore()
		units.append(_unit_sink(call, unit, a.test_episodes, steps, sink_width(t)))
		metrics.append((r["mean_attitude_error_deg"], r["mean_steady_error_deg"], trk_fails_from_rate(r["stable_rate"], units[-1], trk_bar_deg(t))))
	return None, units, metrics, None   # prov: rivals fly their own law (no clamp override)


def _rival_stable_deg(t) -> float:
	"""The rival scorer's per-episode stable threshold on the track read: bar(T) (it feeds ep_stable only — err, steady and
	the sink are threshold-free; the backfill reproduction gate re-checks that); the class default without a bar."""
	from wnn.control import classical_baseline as CB
	bar = trk_bar_deg(t)
	return CB.HoldoutDraw.stable_deg if bar is None else bar


def rowb_fixture_dir(cell, t, ai="off", tpo=None):
	return os.path.join(data_dir(), "fixtures", f"{cell}_{read_tag(t)}" + ("" if ai == "off" else f"_ai-{ai}")
	                    + tpo_tag(tpo).replace("+", "_"))


def rowb_reference_lines(t):
	"""The fixture's reference lines: track_fig8 (unchanged) or, CTRL-146, the shape wire + its ramp / lead / crash."""
	from wnn.control_bench.scoring import indi_fixture as F
	if not is_shape(t):
		return [F.line("track_fig8", [t, RAMP_S, LEAD_S, CRASH_M])]
	from wnn.control._accel import track_shape_floats
	return [F.line("track_shape", list(track_shape_floats(t))), F.line("track_shape_ctl", [RAMP_S, LEAD_S, CRASH_M])]


def rowb_shape_fields(fix, t, rows):
	"""CTRL-146: each probe row's per-episode sinks (the probe writes sink_row<R>.f64 beside the fixture) -> the shape
	keys (succ_at_m, ep_max3, the mission), added to the row's printed fields."""
	import numpy as np
	from wnn.control_bench.scoring.track_shape_summary import summarize_shape
	for r, d in rows.items():
		pooled = np.fromfile(os.path.join(fix, f"sink_row{r}.f64"), dtype="<f8").tolist()
		sh = summarize_shape(pooled, mission_layout(t))
		if sh["episodes"] != d["episodes"] or sh["fails"] != d["fails"]:
			sys.exit(f"CTRL146 GATE FAIL: row {r} sink file ({sh['episodes']} eps, {sh['fails']} fails) != the probe's line {d}")
		d.update({kk: v for kk, v in sh.items() if kk not in d})


def probe_rows(stdout, bar=None) -> dict:
	"""The cargo track probe's '[track] row' lines -> {row: fields}; err / steady (CTRL-140) and trk_fail (OURS trk-stbl
	%, 11/12, counted on the fixture's stable_deg = bar) only when the probe build prints them."""
	rx = re.compile(r"\[track\] row (\w+): succ ([\d.]+) RMSE3 ([\d.na]+) RMSExy ([\d.na]+) RMSExy_pooled ([\d.na]+)(?: MEDxy ([\d.na]+))? max ([\d.na]+) fails (\d+)/(\d+)")
	rows = {m.group(1): dict(success_pct=float(m.group(2)), rmse3=float(m.group(3)), rmse_xy=float(m.group(4)),
	                         rmse_xy_pooled=float(m.group(5)), med_xy=float(m.group(6) or "nan"), max3=float(m.group(7)),
	                         fails=int(m.group(8)), episodes=int(m.group(9))) for m in rx.finditer(stdout)}
	# CTRL-140 (Luiz 08/12): err° / steady° per row (G5 tracking-law reference, mean over units); gated on row A below
	for m in re.finditer(r"\[track\] row (\w+): .*? fails \d+/\d+ err ([\d.]+) steady ([\d.]+)", stdout):
		if m.group(1) in rows:
			rows[m.group(1)].update(err=float(m.group(2)), steady=float(m.group(3)))
	for m in re.finditer(r"\[track\] row (\w+): .*? trk_fail (\d+)", stdout):   # OURS trk-stbl % (11/12)
		if m.group(1) in rows:
			rows[m.group(1)].update(trk_fields(int(m.group(2)), rows[m.group(1)]["episodes"], bar))
	for m in re.finditer(r"\[track\] row (\w+): .*? MEDxyz ([\d.na]+)", stdout):   # ABI 94: only when the probe prints it
		if m.group(1) in rows:
			rows[m.group(1)]["med3"] = float(m.group(2))
	return rows


def score_rowb(cell, t, laps, ai="off", trace_eps=None, trace_units=None, tpo=None):
	"""Row B (and A / B88) through the cargo probe on a fixture of THIS cell at period t. trace_eps / trace_units
	(CTRL-119): the probe also writes the per-step trace of those episodes beside the fixture (rowb.read_traces)."""
	from wnn.control_bench.scoring import indi_fixture as F
	from wnn.control_bench.scoring.rowb import clear_traces, trace_lines, unit_fields
	_, _, a, ec0 = load_run("l2bnm_s1")
	ec, steps = track_ec(ec0, cell, t, laps)
	ec = dc.replace(ec, track=None)  # the fixture carries the reference as ONE line, built in Rust
	if ai != "off":
		ec = dc.replace(ec, alt_integral=ai)   # CTRL-103 Amendment 1: the fixture (ABI 80) carries the L3 mode
	ec = with_tpo(ec, tpo)   # CTRL-152: the fixture's teacher_pos_omega line (the probe's rows fly it)
	fix = rowb_fixture_dir(cell, t, ai, tpo)
	os.makedirs(fix, exist_ok=True)
	clear_traces(fix)
	fl = C.floor_of(cell)
	for unit in (int(u) for u in a.test_seeds):
		f = {**unit_fields(a, ec, unit, fl), "stable_deg": _rival_stable_deg(t)}   # trk-stbl: the probe's verdict at bar(T)
		lines = [F.line("unit_seed", unit)] + [F.line(kk, v) for kk, v in f.items()] + rowb_reference_lines(t)
		lines += trace_lines(unit, trace_eps, trace_units) + ([] if tpo is None else tpo.fixture_lines())   # CTRL-152 F2 knobs
		open(os.path.join(fix, f"unit_{unit}.txt"), "w").write("\n".join(lines) + "\n")
	for r in ("A", "B", "B88"):   # CTRL-146: never read a previous run's sink file
		if os.path.exists(os.path.join(fix, f"sink_row{r}.f64")):
			os.remove(os.path.join(fix, f"sink_row{r}.f64"))
	P = BenchPaths.from_env()
	env = {**os.environ, "PYO3_PYTHON": P.python, "WNN_RIVAL_TRACK_FIXTURE": fix, "RAYON_NUM_THREADS": os.environ.get("RAYON_NUM_THREADS", "3")}
	cmd = ["nice", "-n", "15", "cargo", "test", "--release", "-p", "ram_controller", "--lib", "--no-default-features",
	       "rival_probe_tests::test_units_rival_rows_track", "--", "--ignored", "--nocapture", "--test-threads", "1"]
	p = subprocess.run(cmd, cwd=str(P.accelerator), env=env, capture_output=True, text=True)
	rows = probe_rows(p.stdout, trk_bar_deg(t))
	if p.returncode != 0 or sorted(rows) != ["A", "B", "B88"]:
		sys.exit(f"CTRL101 GATE FAIL: row-B tracking probe failed (rc {p.returncode}):\n{(p.stdout + p.stderr)[-3000:]}")
	for r in rows.values():   # CTRL-110: the probe's `fails` IS the crashed count (CellSummary::crashes) = track-fail
		r["track_fail"], r["track_fail_pct"] = r["fails"], 100.0 * r["fails"] / max(r["episodes"], 1)
	if is_shape(t):
		rowb_shape_fields(fix, t, rows)
	return rows


def summary(k, tag, cell, t, units, metrics, laps):
	import numpy as np
	from wnn.control.tracking import summarize_sink
	pooled = [x for u in units for x in u]
	errs, steadys, trk = zip(*metrics)
	if is_shape(t):   # CTRL-146: the shape keys (scoring/track_shape_summary.py); laps / period_s do not apply
		from wnn.control_bench.scoring.track_shape_summary import summarize_shape
		s = summarize_shape(pooled, mission_layout(t))
		return dict(controller=k, tag=tag, experiment=f"track {read_label(t)}", cell=cell, shape=t, units=len(units), **s,
		            err=float(np.mean(errs)), steady=float(np.mean(steadys)), abi=int(__import__("ram_controller").ABI_VERSION))
	s = summarize_sink(pooled)
	return dict(controller=k, tag=tag, experiment=f"track fig8 T={t:g}", cell=cell, period_s=t, laps=laps, units=len(units),
	            **s, err=float(np.mean(errs)), steady=float(np.mean(steadys)), abi=int(__import__("ram_controller").ABI_VERSION),
	            **trk_fields(None if None in trk else sum(trk), s["episodes"], trk_bar_deg(t)))


def _resolve(k, cell, t, clamp, ai, att, tpo=None):
	"""(the read's G5 reference, the row's own, the cache path) after the flag checks score / backfill share."""
	student = ids.is_wnn(k) or M.is_mlp(k)   # flies the paired spec's own tilt-reference law (WNN, or an MLP head on it)
	if clamp is not None and not student:
		sys.exit(f"--track-tilt-clamp-deg is a WNN (student tilt law) override; {k} already flies the {TILT_DEG:g}° clamp")
	if ai != "off" and student:
		sys.exit(f"--alt-integral is a RIVAL re-score; the WNN {k} carries its run's own --alt-integral (argv)")
	if tpo is not None and student:
		sys.exit(f"--rival-teacher-omega is a RIVAL re-score; the WNN {k} carries its run's own --teacher-pos-omega (argv)")
	if tpo is not None and k != "mpcofB":
		tpo.require_classical(k)   # CTRL-153: --rival-knobs binds row B88 only; the classical scorer would drop them
	att, own = _att_for(k, student, att)
	return att, own, base(k, cell, t, clamp, ai, att, own, tpo) + ".yaml"


def score(k, cell, t, laps, clamp=None, ai="off", att=None, tpo=None):
	att, own, out = _resolve(k, cell, t, clamp, ai, att, tpo)
	if ry.exists(out):
		_print_row(k, ai, cell, t, ry.load(out), " (cached)")
		return
	t0 = time.time()
	s = compute(k, cell, t, laps, clamp, ai, att, own, tpo)
	s["wall_s"] = round(time.time() - t0, 1)
	_write(out, s)
	_print_row(k, ai, cell, t, s, "")


def compute(k, cell, t, laps, clamp, ai, att, own, tpo=None) -> dict:
	"""One row's summary (no wall_s): the scorer call(s) + the provenance keys."""
	if k == "mpcofB":
		rows = score_rowb(cell, t, laps, ai, tpo=tpo)
		where = dict(experiment=f"track {read_label(t)}", cell=cell, shape=t) if is_shape(t) else \
			dict(experiment=f"track fig8 T={t:g}", cell=cell, period_s=t, laps=laps)
		s = dict(controller=k, tag=None, **where, units=35,
		         **rows["B88"], rows=rows, gate=_gate_row_a(cell, t, rows["A"], ai, tpo), abi=int(__import__("ram_controller").ABI_VERSION))
		if ai != "off":
			s["alt_integral"] = ai
		if tpo is not None:
			s["variant"] = tpo.tag()
	elif M.is_mlp(k):
		tag, units, metrics, prov = score_wnn(M.base_id(k), cell, t, laps, clamp, mlp=M.load_head(k), att=att)
		s = summary(k, None, cell, t, units, metrics, laps)
		s["paired"], s["mlp_payload"] = tag, M.payload_path(k)
		s["student_tilt_clamp"] = prov or "paired genome's own (the MLP head flies the paired spec's tilt-reference law)"
	else:
		tag, units, metrics, prov = score_wnn(k, cell, t, laps, clamp, att=att) if ids.is_wnn(k) else score_rival(k, cell, t, laps, ai, att, tpo)
		s = summary(k, tag, cell, t, units, metrics, laps)
		s["student_tilt_clamp"] = prov or ("genome's own" if ids.is_wnn(k) else f"{TILT_DEG:g}deg (rival law)")
		if ai != "off":
			s["alt_integral"] = ai
		if tpo is not None:
			s["variant"] = tpo.tag()
	if att != "led" and k != "mpcofB":
		s["track_att_ref"] = att   # CTRL-117: absent = led (every ABI <= 84 cache)
	if att != own:
		s["track_att_ref"], s["run_track_att_ref"] = att, own   # CTRL-123: a yardstick override of a student row
	if C.err_ref_mode():
		s["err_ref"] = "own teacher law"   # CTRL-152: the added column, not THE read (in compute: a backfill reproduces it)
	return s


def _write(out, s):
	ry.dump(s, out)   # atomic (tmp + rename)


# backfill: the keys a re-score may legitimately differ on (timing, the wheel it ran on, the row-A gate's status text),
# plus the provenance stamps an earlier backfill appended (compute() never emits them, so a twice-backfilled cache
# would otherwise fail its own gate: trk_fail_abi from the 11/12 trk-stbl backfill, med3_abi from 13/12).
BACKFILL_FREE = ("wall_s", "abi", "gate", "trk_fail_abi", "med3_abi")


def backfill(k, cell, t, laps, clamp=None, ai="off", att=None, tpo=None):
	"""Add the columns a cached row predates: OURS trk-stbl % (trk_fail / trk_stable_pct / bar_deg / trk_fail_abi, 11/12)
	and MEDxyz (med3 / med3_abi, ABI 94, Luiz 13/12). Re-score, require every existing field to reproduce exactly
	(BACKFILL_FREE excepted; exit 2 otherwise, nothing written), then append only the missing keys. The cache's existing
	keys and values stay byte-identical (ry.dump of the same dict, new keys at the end). Prints no value (freeze
	discipline: values first appear in the table)."""
	att, own, out = _resolve(k, cell, t, clamp, ai, att, tpo)
	if not ry.exists(out):
		print(f"[track] backfill {k} T={t:g}: no cache {os.path.basename(out)} (score it instead)", flush=True)
		return
	old = ry.load(out)
	if "trk_fail" in old and "med3" in old:
		print(f"[track] backfill {k} T={t:g}: already has trk_fail and med3", flush=True)
		return
	new = ry.loads(ry.dumps(compute(k, cell, t, laps, clamp, ai, att, own, tpo)))   # the cache's own float round-trip
	diff = reproduce_diff(old, new)
	if diff:
		print(f"TRACK BACKFILL GATE FAIL: {k} T={t:g} does not reproduce {os.path.basename(out)}: {diff}", file=sys.stderr)
		sys.exit(2)
	add = _backfill_fields(k, t, old, new)
	_write(out, {**old, **add})
	print(f"[track] backfill {k} T={t:g}: added {', '.join(add)} (existing fields reproduced)", flush=True)


def _backfill_fields(k, t, old, new) -> dict:
	"""The keys backfill appends: the trk-stbl block and / or med3, each only when the cache lacks it."""
	add = {}
	if "trk_fail" not in old:
		if "trk_fail" not in new:
			sys.exit(f"[track] backfill {k} T={t:g}: no trk_fail (no frozen bar at this T, or row B's probe build predates it)")
		add.update(trk_fields(new["trk_fail"], old["episodes"], new["bar_deg"]), trk_fail_abi=new["abi"])
	if "med3" not in old:
		if "med3" not in new:
			sys.exit(f"[track] backfill {k} T={t:g}: no med3 (the controller wheel predates ABI 94)")
		add.update(med3=new["med3"], med3_abi=new["abi"])
	return add


def reproduce_diff(old, new, path="") -> list:
	"""[(key path, old, new)] where an existing field of `old` is not reproduced by `new` (NaN == NaN; dicts recurse)."""
	out = []
	for key, v in old.items():
		if not path and key in BACKFILL_FREE:
			continue
		w = new.get(key, KeyError) if isinstance(new, dict) else KeyError
		if isinstance(v, dict) and isinstance(w, dict):
			out += reproduce_diff(v, w, f"{path}{key}.")
		elif not _same(v, w):
			out.append((path + key, v, None if w is KeyError else w))
	return out


def _same(v, w) -> bool:
	if isinstance(v, float) and isinstance(w, float) and v != v and w != w:
		return True
	return v == w and type(v) is type(w)


def _att_for(k, student, att):
	"""(the G5 tracking reference a row is read on, the row's own). CTRL-117: a rival's own is led (row B always reads
	led: position metrics only); --track-att-ref sets it. A WNN / MLP row's own is its run's; CTRL-123: a different
	--track-att-ref is a test-time yardstick override (the flight is unchanged, only err / steady move)."""
	if not student:
		return ("led" if k == "mpcofB" else att or "led"), "led"
	own = run_att_ref(load_run(M.base_id(k) if M.is_mlp(k) else k)[3])
	return att or own, own


def _print_row(k, ai, cell, t, s, note):
	"""The one '[track]' line the driver copies into runs.log; a cache hit prints it too (else the log row is empty)."""
	print(f"[track] {k + ('' if ai == 'off' else '+ai-' + ai) + s.get('variant', ''):10s} {cell} {read_label(t)} succ {s['success_pct']:.1f} RMSE3 {s['rmse3']:.4f} RMSExy {s['rmse_xy']:.4f} "
	      f"max {s.get('max3', float('nan')):.4f} fails {s['fails']}/{s['episodes']} track-fail {s.get('track_fail', '?')}/{s['episodes']} "
	      f"| {s.get('wall_s', '?')}s{note}", flush=True)


def _gate_row_a(cell, t, a_row, ai="off", tpo=None):
	p = base("mpcofA", cell, t, None, ai, tpo=tpo) + ".yaml"
	if not ry.exists(p):
		return "row-A gate n/a (no mpcofA cache yet)"
	r = ry.load(p)
	if int(r.get("units", 0)) != 35:
		return f"row-A gate n/a (mpcofA cache has {r.get('units')} units — a smoke cache)"
	if abs(r["rmse3"] - a_row["rmse3"]) > 1e-4 or r["fails"] != a_row["fails"]:
		sys.exit(f"CTRL101 GATE FAIL: probe row A {a_row} != track.py mpcofA {r['rmse3']:.4f} / {r['fails']}")
	if "err" in a_row:   # CTRL-140: the probe's err / steady are the Python rival scorer's quantity (same law, same units)
		if r.get("track_att_ref", "led") != "led" or abs(r["err"] - a_row["err"]) > 1e-3 or abs(r["steady"] - a_row["steady"]) > 1e-3:
			sys.exit(f"CTRL140 GATE FAIL: probe row A err/steady {a_row['err']:.4f}/{a_row['steady']:.4f} != track.py mpcofA "
			         f"{r['err']:.4f}/{r['steady']:.4f}")
		if "trk_fail" in a_row and "trk_fail" in r and a_row["trk_fail"] != r["trk_fail"]:
			sys.exit("TRACK STABLE GATE FAIL: probe row A trk_fail != track.py mpcofA trk_fail")
		return "row-A gate ok (incl. err/steady)"
	return "row-A gate ok"


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("cmd", choices=("score", "run", "backfill"))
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
	ap.add_argument("--rival-teacher-omega", type=float, default=None, metavar="W",
	                help="CTRL-152: re-score a RIVAL row (mpcofB rows A/B/B88, mpcofA, pid, lqi) with its position loop at "
	                     "omega_n = W, the G5 err reference unchanged (report-only; '+tpo-<W>' cache) — the fairness row "
	                     "beside a --teacher-pos-omega W student. Needs a controller wheel with ABI >= 97.")
	ap.add_argument("--rival-knobs", default=None, metavar="TD:QA:QR:L",
	                help="CTRL-152 F2: row B88 of the mpcofB probe flies these knobs (a VAL retune) instead of the CTRL-88 "
	                     "TUNED ones ('+k-..' cache; controller ABI >= 97)")
	ap.add_argument("--err-ref", choices=("fixed", "own"), default="fixed",
	                help="CTRL-152: 'own' = the added column — err° / steady° against the row's own teacher law (a --teacher-pos-omega "
	                     "run, or --rival-teacher-omega); '+ref-own' cache beside THE read, never replacing it. Default = the "
	                     "fixed 1 rad/s law.")
	ap.add_argument("--track-att-ref", choices=("led", "now"), default=None,
	                help="CTRL-117: the G5 tracking attitude-error reference of the RIVAL rows (default led; '+att-now' cache). "
	                     "WNN / MLP rows default to their run's own; CTRL-123: another value is a yardstick override "
	                     "('+att-<ref>' cache; the flight is unchanged, only err / steady move).")
	ap.add_argument("--shape", default=None, metavar="S1,S2,..",
	                help="CTRL-146: SHAPE reads instead of the figure periods — pentagram:<v>[:<laps>] | zigzag[:<seed>] | "
	                     "poly[:<seed>] | waypoints (TEST set: pentagram:0.5,pentagram:1,zigzag,poly,waypoints)")
	o = ap.parse_args()
	rv = None   # CTRL-152: the rival's stiff-teacher variant (flown omega, F2 knobs); ai stays --alt-integral
	if o.rival_teacher_omega is not None or o.rival_knobs is not None:
		from wnn.control_bench.scoring.rival_variant import RivalVariant
		k4 = None if o.rival_knobs is None else tuple(float(x) for x in o.rival_knobs.split(":"))
		if k4 is not None and len(k4) != 4:
			sys.exit(f"--rival-knobs {o.rival_knobs!r}: expected TD:QA:QR:L")
		rv = RivalVariant(tpo=o.rival_teacher_omega, knobs=k4)
	if o.err_ref == "own":
		os.environ["ALLIN_ERR_REF"] = "own"   # CTRL-152: read by stress_cells.read_err_ref / err_ref_tag
	os.makedirs(data_dir(), exist_ok=True)
	periods = [x.strip() for x in o.shape.split(",") if x.strip()] if o.shape else [float(x) for x in o.T.split(",")]
	if o.shape and o.cmd == "backfill":
		sys.exit("backfill adds the frozen-bar trk keys to FIGURE caches; a --shape read has no bar")
	ks = o.what if o.cmd in ("score", "backfill") else o.controllers.split(",")
	act = backfill if o.cmd == "backfill" else score
	for k in ks:
		for t in periods:
			act(k, o.cell, t, o.laps, o.track_tilt_clamp_deg, o.alt_integral, o.track_att_ref, rv)


if __name__ == "__main__":
	main()
