"""CTRL-103: trace TRI's HOLD fails (REPORT-ONLY, Luiz 03/12 "trace the 21 hover fails first").

Runs scoring/long_score.py's own WNN hold scorer (all-in 10 s + ALLIN_POS_SENSOR; CTRL-127: resolved like the other
probes, --pos-sensor / a set ALLIN_POS_SENSOR / the controller's own all-in cache, and gated against THAT sensor's cache) unchanged, and adds the ABI-81
opt-in per-step trace (track_trace_out / track_trace_eps on the hold call; row = ram_controller.TRACK_TRACE_ROW,
col 36 = the scorer's per-episode "not stable" verdict (ABI 82), col 35 = the scorer's attitude error, rad) to the ONE
scorer call of the target unit (all 35 units are still scored, thresholds fitted on unit 1 as in the production read). Episodes are traced in chunks of 32 (the trace cap).
Gate: Σ col-34 verdicts over the unit's 100 episodes == the cached all-in fails for that unit.

  python -m wnn.control_bench.probes.hold_trace <controller e.g. l2bnmp_mocap_tri_s2> --unit 99990123 [--seconds 10]
  -> <logs>/ctrl103/data/holdtrace/<controller>_u<unit>.npz + a per-episode summary of the fails
"""
import argparse
import glob
import os
import sys

import numpy as np

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.probes import scoring_sensor as SS
from wnn.control_bench.scoring import stress_cells as C
from wnn.control_bench.scoring import long_score as LS
from wnn.control_bench.scoring.capture import OneCall
from wnn.control_bench.scoring.published import UNITS
from wnn.io import research_yaml as ry



class _Stop(Exception):
	pass


def traced_chunk(controller, unit, eps, seconds):
	rows, seen = [], {"i": 0}
	real_call = OneCall.__call__

	def call(self, *aa, **kk):
		u = UNITS[seen["i"]]
		seen["i"] += 1
		if u == unit:
			kk = {**kk, "track_trace_out": rows, "track_trace_eps": list(eps)}
		return real_call(self, *aa, **kk)

	OneCall.__call__ = call
	try:
		LS.score_wnn(controller, "all", seconds)   # every unit is scored (the evaluator wraps exceptions); only `unit` is traced
	finally:
		OneCall.__call__ = real_call
	import ram_controller as RC
	return np.array(rows, dtype=np.float64).reshape(-1, RC.TRACK_TRACE_ROW)


def allin_tags(controller):
	"""The sensor tags ('+pos-<spec>-<hash>') of the controller's all-in 10 s hold caches."""
	d = str(BenchPaths.from_env().allin_data)
	return sorted(os.path.basename(f)[len(controller) + len("__all"):-len("__10s.npz")]
	              for f in glob.glob(os.path.join(d, f"{controller}__all+pos-*__10s.npz")))


def resolve_sensor(controller, explicit):
	"""CTRL-127: the hold scorer reads the sensor ONLY from ALLIN_POS_SENSOR (unset = the truth). By hand, without it,
	this probe used to trace the TRUTH and gate against the mocap cache. --pos-sensor wins, then a set ALLIN_POS_SENSOR
	(the driver), else the sensor of the controller's own all-in cache (exactly one variant)."""
	if explicit is not None or os.environ.get(SS.ENV, "").strip():
		return SS.resolve("", controller, "all", 10.0, explicit)
	tags = allin_tags(controller)
	if len(tags) != 1:
		sys.exit(f"[sensor] {controller} has all-in caches on {len(tags)} sensors {tags}: pass --pos-sensor")
	os.environ[SS.ENV] = SS.spec_of_tag(tags[0])
	if C.pos_sensor_tag() != tags[0]:
		sys.exit(f"[sensor] the preset now resolves to '{C.pos_sensor_tag()}', the all-in cache is '{tags[0]}' (edited preset?)")
	return f"[sensor] scoring position sensor: {os.environ[SS.ENV]} ({tags[0]}) <- the all-in cache {controller}__all{tags[0]}__10s"


def cached_fails(controller, unit):
	"""The all-in cache scored on the SAME sensor as this trace (the gate compares like with like)."""
	f = os.path.join(str(BenchPaths.from_env().allin_data), f"{controller}__all{C.pos_sensor_tag()}__10s.npz")
	if not os.path.exists(f):
		sys.exit(f"HOLD TRACE GATE FAIL: no all-in cache on this trace's sensor ({f})")
	u = np.load(f)["units"]
	return int([r for r in u if int(r[0]) == unit][0][4])


def summarize(tr, ep):
	r = tr[tr[:, 1] == ep]
	att = np.degrees(r[:, 35])
	tilt = np.degrees(np.hypot(r[:, 28], r[:, 29]))
	t = r[:, 3]
	i_max = int(np.argmax(att))
	return dict(ep=int(ep), diverged=bool(len(r) < tr[:, 2].max()), t_end=float(t[-1]),
	            mean_att=float(att.mean()), max_att=float(att.max()), t_max_att=float(t[i_max]),
	            att_first_1s=float(att[t <= 1.0].mean()), att_last_2s=float(att[t >= t[-1] - 2.0].mean()),
	            max_abs_ez=float(np.abs(r[:, 15]).max()), ez_end=float(r[-1, 15]), max_tilt=float(tilt.max()),
	            T_sp_mean=float(np.nanmean(r[:, 16])), T_sp_min=float(np.nanmin(r[:, 16])), T_sp_max=float(np.nanmax(r[:, 16])),
	            p_sp_absmax=float(np.nanmax(np.abs(r[:, 17]))), q_sp_absmax=float(np.nanmax(np.abs(r[:, 18]))),
	            r_sp_absmax=float(np.nanmax(np.abs(r[:, 19]))), alt_err_fed_absmax=float(np.abs(r[:, 31]).max()))


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("controller")
	ap.add_argument("--unit", type=int, required=True)
	ap.add_argument("--seconds", type=float, default=10.0)
	ap.add_argument("--show", default="", help="comma list of episodes to summarize as well (e.g. another arm's fails)")
	SS.add_arg(ap)
	o = ap.parse_args()
	print(resolve_sensor(o.controller, o.pos_sensor), flush=True)
	parts = [traced_chunk(o.controller, o.unit, range(a, min(a + 32, 100)), o.seconds) for a in range(0, 100, 32)]
	tr = np.concatenate(parts)
	eps = sorted({int(e) for e in tr[:, 1]})
	# ABI 82: col 36 = the scorer's per-episode "not stable" verdict on hold AND on the tracking-path hold call (a
	# --track run's hold pool flies the tracking branch on a zero table, where col 34 is the 1 m crash flag).
	# Cross-check: the verdict recomputed from the trace (diverged = short episode, or mean col 35 > 5°) must agree.
	steps_max = int(tr[:, 2].max())
	verdict = {e: bool(tr[tr[:, 1] == e][0, 36]) for e in eps}
	recomp = {e: bool(np.degrees(tr[tr[:, 1] == e][:, 35]).mean() > 5.0 or len(tr[tr[:, 1] == e]) < steps_max) for e in eps}
	got = sum(verdict.values())
	want = cached_fails(o.controller, o.unit)
	if verdict != recomp:
		sys.exit(f"HOLD TRACE GATE FAIL: col 36 verdict != recomputed scorer criterion on eps "
		         f"{sorted(e for e in eps if verdict[e] != recomp[e])}")
	if len(eps) != 100 or got != want:
		sys.exit(f"HOLD TRACE GATE FAIL: {len(eps)} episodes traced, {got} not-stable vs cached fails {want}")
	print(f"[holdtrace] gate ok: {got} fails == cached all-in fails for u{o.unit} ({o.controller}), 100 episodes traced")
	out = str(BenchPaths.from_env().hold_trace_data)
	os.makedirs(out, exist_ok=True)
	path = os.path.join(out, f"{o.controller}_u{o.unit}.npz")
	np.savez_compressed(path, trace=tr.astype(np.float32))
	fails = [e for e in eps if verdict[e]]
	ok = [e for e in eps if not verdict[e]]
	for e in fails:
		print("[holdtrace] FAIL", ry.dumps_line({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summarize(tr, e).items()}))
	for e in [int(x) for x in o.show.split(",") if x]:
		print("[holdtrace] SHOW", ry.dumps_line({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summarize(tr, e).items()}))
	srv = [summarize(tr, e) for e in ok]
	keys = ("mean_att", "max_att", "att_first_1s", "att_last_2s", "max_abs_ez", "max_tilt", "T_sp_min", "T_sp_max", "alt_err_fed_absmax")
	print("[holdtrace] STABLE (n=%d) mean/p90: " % len(srv) + " ".join(
		f"{k} {np.mean([s[k] for s in srv]):.3f}/{np.percentile([s[k] for s in srv], 90):.3f}" for k in keys))
	print(f"[holdtrace] -> {path}")


if __name__ == "__main__":
	main()
