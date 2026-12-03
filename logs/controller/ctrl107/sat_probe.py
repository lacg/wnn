"""CTRL-107 saturation probe (REPORT-ONLY, the prereg's mechanism line): how much of the tracking rows'
signal falls PAST the outermost thermometer cut on the TEST figure.

The run's thresholds are its published address function: track.py's own fit (_test_thresholds on the
nominal 2 s config, the train seed) — never re-derived here. The samples:

  * ar = a_ref(k + lead), x and y, from the TEST reference table (TrackConfig.fixed, the Rust table every
    scorer reads) over the metric window (k > w0 = ramp): controller-independent, so TR and TRL differ only
    by their cuts;
  * ev = v_ref(k) - v(k), x and y, from ONE unit's per-step trace (trace_probe.traced = track.py's
    score_wnn with the ABI-79 trace kwargs) over the in-window, not-yet-crashed rows. v is the TRUE
    velocity (the student reads the mocap sensor: 0.01 m/s noise, 10 ms delay), so ev is approximate.

  sat_probe.py <k> [--T 3.5] [--cell all] [--unit 99990101] [--eps 0-31]
  -> '[satprobe] <k> <cell> T=<T> ar_x cut +-a..b past P% | ar_y .. | ev_x .. | ev_y .. (u<unit> n=<eps>)'
"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
C101 = os.path.join(os.path.dirname(HERE), "ctrl101")
sys.path.insert(0, C101)
import numpy as np
import track as TK
import trace_probe as TP

ROWS = ("ar_x", "ar_y", "ev_x", "ev_y")


def run_thresholds(k):
	"""{row name: its bpf cuts} — the fit track.py's score_wnn scores under."""
	import score_cell as S
	from wnn.control.phased_ga import _test_thresholds, _ctl_load
	from wnn.control.feature_layout import feature_names
	from wnn.seeds import resolve_seed_set
	tag, _, a, ec0 = S.load_run(k)
	seeds = resolve_seed_set(base=a.base_seed, run_index=0, train=a.train_seed, test=a.test_seed, val=a.val_seed)
	spec = _ctl_load(f"/Users/lacg/wnn/logs/controller/ctrl48/{tag}_winner.yaml.gz")["spec"]
	thr = np.asarray(_test_thresholds(a, ec0, spec, S.UNITS[0], seeds.train, use_score=True), dtype=float)
	bpf, names = int(spec.bits_per_feature), list(feature_names(spec))
	return {n: thr[i * bpf:(i + 1) * bpf] for i, n in enumerate(names) if n in ROWS}, ec0


def reference(ec0, cell, t, laps):
	"""(table rows [steps+1+lead, 6], lead, w0, steps) of the TEST figure track.py scores."""
	ec, steps = TK.track_ec(ec0, cell, t, laps)
	table, lead, _, w0, _ = ec.track.fixed(float(t), steps, float(ec0.dt))
	return np.asarray(table, dtype=float).reshape(-1, 6), int(lead), int(w0), int(steps)


def past(x, cuts):
	"""Fraction of samples strictly outside [cuts[0], cuts[-1]]."""
	return float(np.mean((x < cuts[0]) | (x > cuts[-1]))) if len(x) else float("nan")


def ev_samples(k, cell, t, laps, unit, eps, table):
	tr, _ = TP.traced(k, cell, t, laps, None, unit, eps)
	keep = (tr[:, TP.C_INWIN] > 0) & (tr[:, TP.C_CRASH] == 0)
	kk = tr[keep, TP.C_K].astype(int)
	return {"ev_x": table[kk, 2] - tr[keep, TP.C_VX], "ev_y": table[kk, 3] - tr[keep, TP.C_VY]}


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("k")
	ap.add_argument("--T", type=float, default=3.5)
	ap.add_argument("--cell", choices=("nom", "all"), default="all")
	ap.add_argument("--laps", type=float, default=4.0)
	ap.add_argument("--unit", type=int, default=99990101)
	ap.add_argument("--eps", default="0-31", help="'a-b' or a comma list (<= 32, the trace cap)")
	o = ap.parse_args()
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
		parts.append(f"{n} cut {c[0]:+.3g}..{c[-1]:+.3g} |x|p95 {np.quantile(np.abs(x), 0.95):.3g} past {100 * past(x, c):.1f}%")
	print(f"[satprobe] {o.k} {o.cell} T={o.T:g} " + " | ".join(parts) + f" (ar: window {len(ks)} steps; ev: u{o.unit} n={len(eps)} eps)")


if __name__ == "__main__":
	main()
