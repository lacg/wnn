"""CTRL-103: trace TRI's HOLD fails (REPORT-ONLY, Luiz 03/12 "trace the 21 hover fails first").

Runs ctrl93/long_score.py's own WNN hold scorer (all-in 10 s + ALLIN_POS_SENSOR) unchanged, and adds the ABI-81
opt-in per-step trace (track_trace_out / track_trace_eps on the hold call; row = ram_controller.TRACK_TRACE_ROW,
col 34 = the scorer's per-episode "not stable" verdict, col 35 = the scorer's attitude error, rad) to the ONE
scorer call of the target unit (all 35 units are still scored, thresholds fitted on unit 1 as in the production read). Episodes are traced in chunks of 32 (the trace cap).
Gate: Σ col-34 verdicts over the unit's 100 episodes == the cached all-in fails for that unit.

  hold_trace.py <controller e.g. l2bnmp_mocap_tri_s2> --unit 99990123 [--seconds 10]
  -> logs/controller/ctrl103/data/holdtrace/<controller>_u<unit>.npz + a per-episode summary of the fails
"""
import argparse, glob, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ctrl93"))
import long_score as LS
import numpy as np

S = LS.S
OUT = os.path.join(HERE, "data", "holdtrace")


class _Stop(Exception):
	pass


def traced_chunk(controller, unit, eps, seconds):
	rows, seen = [], {"i": 0}
	real_call = LS.OneCall.__call__

	def call(self, *aa, **kk):
		u = S.UNITS[seen["i"]]
		seen["i"] += 1
		if u == unit:
			kk = {**kk, "track_trace_out": rows, "track_trace_eps": list(eps)}
		return real_call(self, *aa, **kk)

	LS.OneCall.__call__ = call
	try:
		LS.score_wnn(controller, "all", seconds)   # every unit is scored (the evaluator wraps exceptions); only `unit` is traced
	finally:
		LS.OneCall.__call__ = real_call
	import ram_controller as RC
	return np.array(rows, dtype=np.float64).reshape(-1, RC.TRACK_TRACE_ROW)


def cached_fails(controller, unit):
	f = glob.glob(f"/Users/lacg/wnn/logs/controller/ctrl83/data/{controller}__all+pos-*__10s.npz")[0]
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
	o = ap.parse_args()
	parts = [traced_chunk(o.controller, o.unit, range(a, min(a + 32, 100)), o.seconds) for a in range(0, 100, 32)]
	tr = np.concatenate(parts)
	eps = sorted({int(e) for e in tr[:, 1]})
	# col 34 (ABI 81 hold verdict) does NOT fill on the long_score path (03/12: 0 vs 4) -> the gate uses the scorer's
	# own criterion recomputed from the trace: diverged (short episode) OR mean of col 35 (attitude error) > 5°.
	steps_max = int(tr[:, 2].max())
	verdict = {e: bool(np.degrees(tr[tr[:, 1] == e][:, 35]).mean() > 5.0 or len(tr[tr[:, 1] == e]) < steps_max) for e in eps}
	want = cached_fails(o.controller, o.unit)
	got = sum(verdict.values())
	recomp = {e: bool(np.degrees(tr[tr[:, 1] == e][:, 35]).mean() > 5.0 or len(tr[tr[:, 1] == e]) < steps_max) for e in eps}
	print(f"[holdtrace] DEBUG col34 fails {got} · recomputed (mean att > 5° or short) {sum(recomp.values())} · cached {want} · "
	      f"steps max {steps_max} · rows/ep min {min(len(tr[tr[:, 1] == e]) for e in eps)}")
	np.savez_compressed(os.path.join(OUT, f"{o.controller}_u{o.unit}_debug.npz"), trace=tr.astype(np.float32)) if os.makedirs(OUT, exist_ok=True) is None else None
	if len(eps) != 100 or got != want:
		sys.exit(f"HOLD TRACE GATE FAIL: {len(eps)} episodes traced, {got} not-stable vs cached fails {want}")
	print(f"[holdtrace] gate ok: {got} fails == cached all-in fails for u{o.unit} ({o.controller}), 100 episodes traced")
	os.makedirs(OUT, exist_ok=True)
	path = os.path.join(OUT, f"{o.controller}_u{o.unit}.npz")
	np.savez_compressed(path, trace=tr.astype(np.float32))
	fails = [e for e in eps if verdict[e]]
	ok = [e for e in eps if not verdict[e]]
	for e in fails:
		print("[holdtrace] FAIL", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summarize(tr, e).items()}))
	for e in [int(x) for x in o.show.split(",") if x]:
		print("[holdtrace] SHOW", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summarize(tr, e).items()}))
	srv = [summarize(tr, e) for e in ok]
	keys = ("mean_att", "max_att", "att_first_1s", "att_last_2s", "max_abs_ez", "max_tilt", "T_sp_min", "T_sp_max", "alt_err_fed_absmax")
	print("[holdtrace] STABLE (n=%d) mean/p90: " % len(srv) + " ".join(
		f"{k} {np.mean([s[k] for s in srv]):.3f}/{np.percentile([s[k] for s in srv], 90):.3f}" for k in keys))
	print(f"[holdtrace] -> {path}")


if __name__ == "__main__":
	main()
