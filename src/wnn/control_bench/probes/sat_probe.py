"""CTRL-107 saturation probe (REPORT-ONLY, the prereg's mechanism line): how much of the tracking rows'
signal falls PAST the outermost thermometer cut on the TEST figure.

The run's thresholds are its published address function: track.py's own fit (_test_thresholds on the
nominal 2 s config, the train seed) — never re-derived here. The default line's samples are NOT the controller's own
observations (CTRL-116 #0 labels them so):

  * ar_x(ref) = a_ref(k + lead), x and y, from the TEST reference table (TrackConfig.fixed, the Rust table every
    scorer reads) over the metric window (k > w0 = ramp): controller-independent, so TR and TRL differ only
    by their cuts — the REFERENCE's excursion past the cut, not what any controller read;
  * ev_x(truev) = v_ref(k) - v(k), x and y, from ONE unit's per-step trace (trace_probe.traced = track.py's
    score_wnn with the ABI-79 trace kwargs) over the in-window, not-yet-crashed rows. v is the TRUE
    velocity (the student reads the mocap sensor: 0.01 m/s noise, 10 ms delay), so ev is approximate.

CTRL-116 #0 (b), --student-obs N: the STUDENT's OWN observed value of EVERY input row (probes/student_obs.py: the
ABI-49 Rust student sampler, the run's training plant, the figure pinned to each --student-T), per row: the fraction
past the outermost cut and the occupancy of every thermometer bin; written to <logs>/ctrl116/diag/satobs_<k>.yaml.

  python -m wnn.control_bench.probes.sat_probe <k> [--T 3.5] [--cell all] [--unit 99990101] [--eps 0-31]
          [--student-obs 32 --student-T 3.5,5.5 --seed 116]
  -> '[satprobe] <k> <cell> T=<T> ar_x(ref) cut +-a..b past P% | ar_y(ref) .. | ev_x(truev) .. | ev_y(truev) .. (u<unit> n=<eps>)'
     (+ with --student-obs: '[satprobe] <k> obs <row> cut a..b | T=3.5 past P% outer Q% | T=5.5 ..' per input row)
"""
import argparse
import os

import numpy as np

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.probes import scoring_sensor as SS
from wnn.control_bench.probes import student_obs as SO
from wnn.control_bench.probes import trace_probe as TP
from wnn.control_bench.scoring import track as TK
from wnn.control_bench.scoring.published import load_published
from wnn.io import research_yaml as ry

ROWS = ("ar_x", "ar_y", "ev_x", "ev_y")
LABEL = {"ar_x": "ar_x(ref)", "ar_y": "ar_y(ref)", "ev_x": "ev_x(truev)", "ev_y": "ev_y(truev)"}
past = SO.past


def run_thresholds(k):
	"""{row name: its bpf cuts} — the fit track.py's score_wnn scores under."""
	pc = load_published(k)
	return {n: c for n, c in all_cuts(pc).items() if n in ROWS}, pc.ec0


def all_cuts(pc):
	"""{feature name: its bpf cuts} of a PublishedController, in layout order."""
	from wnn.control.feature_layout import feature_names
	thr, bpf = np.asarray(pc.thr, dtype=float), int(pc.spec.bits_per_feature)
	return {n: thr[i * bpf:(i + 1) * bpf] for i, n in enumerate(feature_names(pc.spec))}


def reference(ec0, cell, t, laps):
	"""(table rows [steps+1+lead, 6], lead, w0, steps) of the TEST figure track.py scores."""
	ec, steps = TK.track_ec(ec0, cell, t, laps)
	table, lead, _, w0, _ = ec.track.fixed(float(t), steps, float(ec0.dt))
	return np.asarray(table, dtype=float).reshape(-1, 6), int(lead), int(w0), int(steps)


def ev_samples(k, cell, t, laps, unit, eps, table):
	tr, _ = TP.traced(k, cell, t, laps, None, unit, eps)
	keep = (tr[:, TP.C_INWIN] > 0) & (tr[:, TP.C_CRASH] == 0)
	kk = tr[keep, TP.C_K].astype(int)
	return {"ev_x": table[kk, 2] - tr[keep, TP.C_VX], "ev_y": table[kk, 3] - tr[keep, TP.C_VY]}


def student_rows(pc, periods, laps, n_eps, seed):
	"""{T: {row: dict(past, occupancy, n)}} of the student's own observations (probes/student_obs.py)."""
	cuts = all_cuts(pc)
	names, out = list(cuts), {}
	for t in periods:
		cols, per, steps = SO.sample(pc, t, laps, n_eps, seed)
		keep = SO.keep_mask(cols, names, per, steps, float(pc.ec0.dt), TK.CRASH_M)
		out[t] = {n: dict(past=SO.past(cols[i][keep], c), occupancy=SO.occupancy(cols[i][keep], c), n=int(keep.sum()),
		                  rows_per_ep=per, q=SO.quantiles(cols[i][keep]))
		          for i, (n, c) in enumerate(cuts.items()) if c[0] != c[-1]}
	return out


def parse_periods(spec):
	"""'3.5,5.5,hold' -> [3.5, 5.5, None] (None = hover, CTRL-127 check (b))."""
	return [None if x.strip() == "hold" else float(x) for x in spec.split(",")]


def period_label(t):
	return "hold" if t is None else f"T={t:g}"


def quantile_lines(k, res):
	"""CTRL-127 check (a): one line per input row, |x| p99 (and signed p1 / p99) per period."""
	lines = []
	for n in next(iter(res.values())):
		per = " | ".join(f"{period_label(t)} |x|p99 {r[n]['q']['abs_p99']:.3g} (p1 {r[n]['q']['p01']:+.3g} p99 {r[n]['q']['p99']:+.3g})"
		                 for t, r in res.items())
		lines.append(f"[satprobe] {k} q   {n:10s} {per}")
	return lines


def student_lines(k, cuts, res):
	"""One line per input row: past% and the two outer bins' occupancy (the bins next to the outermost cuts) per period."""
	lines = []
	for n in next(iter(res.values())):
		c, m = cuts[n], len(cuts[n]) // 2
		per = " | ".join(f"{period_label(t)} past {100 * r[n]['past']:5.1f}% outer-bins {100 * (r[n]['occupancy'][1] + r[n]['occupancy'][-2]):5.1f}%"
		                 for t, r in res.items())
		lines.append(f"[satprobe] {k} obs {n:10s} cut {c[0]:+.3g}..{c[-1]:+.3g} inner {c[m - 1]:+.3g}..{c[m]:+.3g} | {per}")
	return lines


def student_main(k, o):
	pc = load_published(k)
	res = student_rows(pc, parse_periods(o.student_T), o.laps, o.student_obs, o.seed)
	d = os.path.join(str(BenchPaths.from_env().logs), "ctrl116", "diag")
	os.makedirs(d, exist_ok=True)
	path = os.path.join(d, f"satobs_{k}.yaml")
	ry.dump(dict(controller=k, tag=pc.tag, eps=o.student_obs, seed=o.seed, laps=o.laps,
	             cuts={n: c.tolist() for n, c in all_cuts(pc).items()}, periods={period_label(t).removeprefix("T="): r for t, r in res.items()}), path)
	print("\n".join(student_lines(k, all_cuts(pc), res) + quantile_lines(k, res)) + f"\n[satprobe] {k} obs -> {path} (student sampler, training plant, "
	      f"T pinned, ramp starts, no rotation, {o.student_obs} eps, seed {o.seed}; outer-bins = the bins next to the outermost cuts)")


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("k")
	ap.add_argument("--T", type=float, default=3.5)
	ap.add_argument("--cell", choices=("nom", "all"), default="all")
	ap.add_argument("--laps", type=float, default=4.0)
	ap.add_argument("--unit", type=int, default=99990101)
	ap.add_argument("--eps", default="0-31", help="'a-b' or a comma list (<= 32, the trace cap)")
	ap.add_argument("--student-obs", type=int, default=0, help="CTRL-116 #0 (b): N student-sampler episodes per period (0 = off)")
	ap.add_argument("--student-T", default="3.5,5.5", help="comma list of figure periods (s); 'hold' = hover (zero table)")
	ap.add_argument("--seed", type=int, default=116)
	SS.add_arg(ap)
	o = ap.parse_args()
	if o.student_obs > 0:
		student_main(o.k, o)
		return
	print(SS.resolve(TK.data_dir(), o.k, o.cell, o.T, o.pos_sensor), flush=True)   # CTRL-127: ev from the production sensor
	lo, _, hi = o.eps.partition("-")
	eps = list(range(int(lo), int(hi) + 1)) if hi else [int(x) for x in o.eps.split(",")]
	cuts, ec0 = run_thresholds(o.k)
	table, lead, w0, steps = reference(ec0, o.cell, o.T, o.laps)
	ks = np.arange(w0 + 1, steps + 1)
	samples = {"ar_x": table[ks + lead, 4], "ar_y": table[ks + lead, 5]}
	if "ev_x" in cuts:
		samples.update(ev_samples(o.k, o.cell, o.T, o.laps, o.unit, eps, table))
	parts = []
	for n in ROWS:
		if n not in cuts or n not in samples:
			continue
		c, x = cuts[n], samples[n]
		parts.append(f"{LABEL[n]} cut {c[0]:+.3g}..{c[-1]:+.3g} |x|p95 {np.quantile(np.abs(x), 0.95):.3g} past {100 * past(x, c):.1f}%")
	print(f"[satprobe] {o.k} {o.cell} T={o.T:g} " + " | ".join(parts) + f" (ar: REFERENCE table, window {len(ks)} steps; ev: TRUE v, u{o.unit} n={len(eps)} eps)")


if __name__ == "__main__":
	main()
