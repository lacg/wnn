"""CTRL-116 #0 (a) gain / phase probe (REPORT-ONLY, Luiz 05/12/2026): is the T=3.5 lateral loss a feed-forward GAIN
deficit, a PHASE lag or an OVERSHOOT?

Re-scores a published WNN through scoring/track.py's own scorer path (score_pc = score_wnn's body, unchanged) on the
35 TEST units with the ABI-79 per-step trace on the first --eps episodes of every unit (capture.TraceCall), and reduces
each traced episode to the figure fundamental of the achieved motion vs the reference (probes/gain_phase_tracer.py:
world x at ω, y at 2ω; position and acceleration; lap-1 and last-period windows). Episodes are split by the scorer's
own crash flag (the tracking.SINK-float sink of the same call). Gate: the 35-unit summary of the traced call == the cached
track.py result for the same (controller, cell, T, sensor) — the trace is measurement-only. CTRL-127: the sensor is
the production read's (probes/scoring_sensor.resolve: --pos-sensor, else ALLIN_POS_SENSOR, else the sensor of the
controller's own track cache); before, a by-hand run scored the truth and looked for a truth cache that never existed
("gate n/a (no track cache)") beside the mocap one.

The MPCOF reference rows are NOT available: the ABI-79 trace exists only on score_controllers_cpu (the WNN scorer);
score_classical_baseline / the row-B cargo probe carry no per-step trace (a Rust addition, raised in the report).

  python -m wnn.control_bench.probes.gain_phase <k> [<k2> ..] [--T 3.5] [--cell all] [--eps 16] [--pos-sensor mocap|truth]
  -> <logs>/ctrl116/diag/gainphase_<k>__<cell><pos>_T<T>.yaml + one '[gainphase]' table per controller
"""
import argparse
import os
import sys

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.probes import harmonic as H
from wnn.control_bench.probes import scoring_sensor as SS
from wnn.control_bench.probes.gain_phase_tracer import GainPhaseTracer
from wnn.control_bench.probes.sat_probe import reference
from wnn.control_bench.scoring import track as TK
from wnn.control_bench.scoring.published import load_published
from wnn.io import research_yaml as ry

COLS = ("x_pos_gain", "x_pos_lag", "x_acc_gain", "x_acc_lag", "y_pos_gain", "y_pos_lag", "y_acc_gain", "y_acc_lag")
# The window's position error per axis split three ways (harmonic.decompose, m): |offset| / fundamental RMS / rest RMS.
ERR_COLS = ("x_err_dc", "x_err_fund", "x_err_resid", "y_err_dc", "y_err_fund", "y_err_resid")


def out_dir():
	return os.path.join(str(BenchPaths.from_env().logs), "ctrl116", "diag")


def traced_run(k, cell, t, laps, n_eps):
	import ram_controller as RC
	pc = load_published(k)
	table, _, _, _ = reference(pc.ec0, cell, t, laps)
	tracer = GainPhaseTracer(range(n_eps), table, t, RC.TRACK_TRACE_ROW)
	units, metrics, _ = TK.score_pc(pc, cell, t, laps, TK.scored_units(), tracer=tracer)
	return pc.tag, TK.summary(k, pc.tag, cell, t, units, metrics, laps), tracer.episodes


def gate(k, cell, t, s):
	"""The traced call reproduces the cached production read (succ, RMSExy, fails) — else the trace perturbed it."""
	p = TK.base(k, cell, t) + ".yaml"
	if not ry.exists(p):
		return "gate n/a (no track cache)"
	c = ry.load(p)
	same = c["fails"] == s["fails"] and abs(c["rmse_xy"] - s["rmse_xy"]) < 1e-9
	if not same:
		sys.exit(f"GAINPHASE GATE FAIL {k}: traced {s['fails']} / {s['rmse_xy']} vs cache {c['fails']} / {c['rmse_xy']}")
	return f"gate ok (== {os.path.basename(p)}: succ {c['success_pct']:.1f} RMSExy {c['rmse_xy']:.4f})"


def aggregate(episodes):
	"""{group: {window: {col: (median, q25, q75, n)}}} for failed / survived × lap1 / last."""
	groups = {"failed": [e for e in episodes if e["crashed"]], "survived": [e for e in episodes if not e["crashed"]]}
	return {g: {w: {c: H.quartiles([e.get(f"{w}_{c}") for e in es]) for c in COLS + ERR_COLS} for w in ("lap1", "last")}
	        for g, es in groups.items()}


def _cell(c, m, a, b):
	return (f"{m:6.1f} [{a:4.0f},{b:4.0f}]" if c.endswith("lag") else f"{m:6.3f} [{a:5.3f},{b:5.3f}]" if "_err_" in c
	        else f"{m:6.2f} [{a:5.2f},{b:5.2f}]").rjust(19)


def block(agg, cols):
	lines = [f"  {'group':9s} {'win':5s} {'n':>4s} " + " ".join(f"{c:>19s}" for c in cols)]
	for g, ws in agg.items():
		for w, cs in ws.items():
			lines.append(f"  {g:9s} {w:5s} {cs[cols[0]][3]:4d} " + " ".join(_cell(c, *cs[c][:3]) for c in cols))
	return lines


def table_lines(k, agg, n):
	return ([f"[gainphase] {k}  (median [q25,q75]; gain = |H|, lag = deg behind the reference; x at w, y at 2w)"] + block(agg, COLS)
	        + ["  position error split (m): |offset| / fundamental RMS / residual RMS"] + block(agg, ERR_COLS)
	        + [f"  ({n} traced episodes)"])


def _set_env(value):
	if value is None:
		os.environ.pop(SS.ENV, None)
	else:
		os.environ[SS.ENV] = value


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("controllers", nargs="+")
	ap.add_argument("--T", type=float, default=3.5)
	ap.add_argument("--cell", choices=("nom", "all"), default="all")
	ap.add_argument("--laps", type=float, default=4.0)
	ap.add_argument("--eps", type=int, default=16, help="episodes traced per unit (0..eps-1, <= 32)")
	SS.add_arg(ap)
	o = ap.parse_args()
	os.makedirs(out_dir(), exist_ok=True)
	env = os.environ.get(SS.ENV)
	for k in o.controllers:
		_set_env(env)   # each controller resolves its own production sensor, from the same starting point
		print(SS.resolve(TK.data_dir(), k, o.cell, o.T, o.pos_sensor), flush=True)
		tag, s, eps = traced_run(k, o.cell, o.T, o.laps, o.eps)
		g, agg = gate(k, o.cell, o.T, s), aggregate(eps)
		path = os.path.join(out_dir(), f"gainphase_{k}__{o.cell}{TK.C.pos_sensor_tag()}_T{o.T:g}.yaml")
		ry.dump(dict(controller=k, tag=tag, cell=o.cell, period_s=o.T, pos_sensor=TK.C.pos_sensor_tag(), summary=s, gate=g,
		             aggregate=agg, episodes=eps), path)
		print("\n".join(table_lines(k, agg, len(eps))) + f"\n  {g} -> {path}", flush=True)


if __name__ == "__main__":
	main()
