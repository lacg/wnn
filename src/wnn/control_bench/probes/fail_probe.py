"""CTRL-101 fail probe (REPORT-ONLY, Luiz 02/12: "where are the gaps to attack to get closer to 0 fails").

Re-runs track.py's OWN scorers (score_wnn / score_rival — never reimplemented) and keeps the per-episode
tracking.SINK-float sinks that track.py collapses into the summary, so the fails can be located:

  * per unit (35 TEST units): which airframes carry the fails
  * WHEN: crash time -> ramp (t < ramp_s) / lap 1 / lap 2 / lap 3 / lap 4 (early vs late = compounding drift?)
  * WHERE on the figure: phase = ((t - ramp) / T) mod 1 at the crash, in 8 bins
  * PAIRED vs a rival on the SAME episodes (same unit seed + episode index): both fail / only k fails / only rival

  python -m wnn.control_bench.probes.fail_probe dump <k> --T 15 --cell all [--clamp 40]    -> data/failprobe/<k>__<cell><pos>_T<T>.yaml (cached)
  python -m wnn.control_bench.probes.fail_probe report <k> --T 15 --cell all [--vs mpcofA]

CTRL-127: a dump carries the scoring sensor in its name (<pos> = stress_cells.pos_sensor_tag, '' = the truth, as in
track.py's caches) and in its body (pos_sensor): a mocap dump and a truth dump never share a file, so a gate never
compares a read against another sensor's dump. A legacy dump (pre-CTRL-127, no sensor in the name) is read only when it
reproduces the same-sensor production track cache (total fails equal) — the provenance check its name cannot give.
"""
import argparse
import os

from wnn.control.tracking import SINK  # floats per episode (8 since controller ABI 94)
from wnn.control_bench.registry import controller_ids as ids
from wnn.control_bench.scoring import track as TK
from wnn.io import research_yaml as ry


def out_dir():
	return os.path.join(TK.data_dir(), "failprobe")


def path(k, cell, t):
	return os.path.join(out_dir(), f"{k}__{cell}{TK.C.pos_sensor_tag()}_T{t:g}.yaml")


def legacy_path(k, cell, t):
	return os.path.join(out_dir(), f"{k}__{cell}_T{t:g}.yaml")


def existing(k, cell, t):
	"""The dump of (k, cell, T) on the CURRENT scoring sensor, or None (the tagged file, else a legacy untagged one)."""
	for p in dict.fromkeys((path(k, cell, t), legacy_path(k, cell, t))):
		if ry.exists(p) and on_this_sensor(ry.load(p), TK.base(k, cell, t) + ".yaml"):
			return p
	return None


def on_this_sensor(d, cache):
	"""A dump body is on the current sensor: its recorded pos_sensor, or (legacy, none recorded) it reproduces the
	same-sensor production track cache `cache` (same total fails)."""
	if "pos_sensor" in d:
		return d["pos_sensor"] == TK.C.pos_sensor_tag()
	return ry.exists(cache) and sum(e["crashed"] for e in d["episodes"]) == ry.load(cache)["fails"]


def dump(k, cell, t, laps, clamp):
	p = existing(k, cell, t)
	if p is not None:
		print(f"[failprobe] cached {p}")
		return
	p = path(k, cell, t)
	if ry.exists(p):   # a legacy dump on another sensor holds this name (the truth's): never overwritten
		raise SystemExit(f"[failprobe] {p} exists but is not a '{TK.C.pos_sensor_tag()}' read: move it aside first")
	os.makedirs(out_dir(), exist_ok=True)
	if ids.is_wnn(k):
		_, units, _, _ = TK.score_wnn(k, cell, t, laps, clamp)
	else:
		_, units, _, _ = TK.score_rival(k, cell, t, laps)
	seeds = [int(u) for u in TK.scored_units()]
	eps = [dict(unit=seeds[i], ep=j // SINK, crashed=bool(u[j + 4]), crash_step=int(u[j + 5]), max_e3=u[j + 3],
	            n_w=int(u[j + 6]), rmse_xy=((u[j + 1] / u[j + 6]) ** 0.5 if u[j + 6] > 0 else None),
	            rmse_z=((max(u[j] - u[j + 1], 0.0) / u[j + 6]) ** 0.5 if u[j + 6] > 0 else None),
	            sum_e3_sq=u[j], sum_exy_sq=u[j + 1], sum_exy=u[j + 2])
	       for i, u in enumerate(units) for j in range(0, len(u), SINK)]
	ry.dump(dict(controller=k, cell=cell, period_s=t, laps=laps, ramp_s=TK.RAMP_S, dt=0.001,
	             pos_sensor=TK.C.pos_sensor_tag(), episodes=eps), p)
	print(f"[failprobe] {k} {cell} T={t:g}: {sum(e['crashed'] for e in eps)}/{len(eps)} fails -> {p}")


def when_bin(t_c, ramp, T, laps):
	if t_c < ramp:
		return "ramp"
	lap = int((t_c - ramp) // T) + 1
	return f"lap{min(lap, int(laps))}"


def report(k, cell, t, vs):
	p = existing(k, cell, t)
	if p is None:
		raise SystemExit(f"[failprobe] no {k} {cell} T={t:g} dump on this scoring sensor ('{TK.C.pos_sensor_tag()}'): dump it first")
	d = ry.load(p)
	eps, ramp, T, dt, laps = d["episodes"], d["ramp_s"], d["period_s"], d["dt"], d["laps"]
	fails = [e for e in eps if e["crashed"]]
	print(f"== {k} {cell} T={t:g}: {len(fails)}/{len(eps)} fails")
	per_unit = {}
	for e in fails:
		per_unit[e["unit"]] = per_unit.get(e["unit"], 0) + 1
	counts = sorted(per_unit.values(), reverse=True)
	print(f"  per unit (35): units with any fail {len(per_unit)}; worst 5 {sorted(per_unit.items(), key=lambda x: -x[1])[:5]}; "
	      f"top-5 units carry {sum(counts[:5])}/{len(fails)}")
	tc = [e["crash_step"] * dt for e in fails]
	order = ["ramp"] + [f"lap{i}" for i in range(1, int(laps) + 1)]
	w = {b: 0 for b in order}
	for x in tc:
		w[when_bin(x, ramp, T, laps)] += 1
	print("  WHEN  " + "  ".join(f"{b} {w[b]}" for b in order) + f"   (crash t median {sorted(tc)[len(tc)//2]:.2f} s)" if tc else "  WHEN  -")
	# CTRL-106 M: the crash-time split of the two climb kinds (docs/ctrl101_fail_probe_findings.md): launch < 2 s, drift >= 2 s.
	print(f"  SPLIT launch(t<2s) {sum(x < 2.0 for x in tc)} · drift(t>=2s) {sum(x >= 2.0 for x in tc)}")
	ph = [0] * 8
	for x in tc:
		if x >= ramp:   # reference time s = t - ramp/2 after the smoothstep ramp (design §1.1)
			ph[int((((x - ramp / 2) / T) % 1.0) * 8)] += 1
	print("  WHERE phase/8 " + " ".join(f"{i}/8:{n}" for i, n in enumerate(ph)) +
	      "   (x = cos 2πφ − 1, y = ½ sin 4πφ: 0/8 and 4/8 = lobe tips, |a| = ω²; 2/8, 6/8 = the crossing)")
	mx = sorted(e["max_e3"] for e in eps if not e["crashed"])
	if mx:
		q = lambda f: mx[min(int(f * len(mx)), len(mx) - 1)]
		print(f"  survivors max‖e‖ p50 {q(.5):.3f} p90 {q(.9):.3f} p99 {q(.99):.3f} m  (crash line 1.0 m; >0.8 = near-miss: {sum(x > .8 for x in mx)})")
	if "rmse_z" in eps[0]:
		_asym_report(eps)
	pv = existing(vs, cell, t) if vs else None
	if pv is not None:
		r = {(e["unit"], e["ep"]): e["crashed"] for e in ry.load(pv)["episodes"]}
		both = sum(1 for e in eps if e["crashed"] and r.get((e["unit"], e["ep"])))
		only_k = sum(1 for e in eps if e["crashed"] and not r.get((e["unit"], e["ep"])))
		only_v = sum(1 for e in eps if not e["crashed"] and r.get((e["unit"], e["ep"])))
		print(f"  PAIRED vs {vs} (same episodes): both fail {both} · only {k} {only_k} · only {vs} {only_v}")


def _unit_asym(u):
	f = os.path.join(TK.data_dir(), "fixtures", "nom_fig8_T15", f"unit_{u}.txt")   # the unit's fixed factor (all-in fixtures carry the per-episode wear floor)
	for l in open(f):
		p = l.split()
		if p[0] == "dist_motor_asym":
			return sum(float(x) for x in p[1:]) / 4


def _asym_report(eps):
	"""H1: z vs xy error (RMS over the window up to the crash), split by the unit's mean thrust factor."""
	A = {u: _unit_asym(u) for u in {e["unit"] for e in eps}}
	band = lambda a: "weak<1.00" if a < 1.0 else ("strong>=1.05" if a >= 1.05 else "mid")
	for crashed in (False, True):
		g = {}
		for e in eps:
			if e["crashed"] == crashed and e["rmse_z"] is not None:
				g.setdefault(band(A[e["unit"]]), []).append((e["rmse_xy"], e["rmse_z"]))
		row = " | ".join(f"{b}: n {len(v)} xy {sum(x for x, _ in v) / len(v):.3f} z {sum(z for _, z in v) / len(v):.3f}"
		                 for b, v in sorted(g.items()) if v)
		print(f"  H1 {'crashed ' if crashed else 'survivors'} (RMS to crash, m) {row}")
	# CTRL-103 M2: the vertical share of the crashes (rmse_z > rmse_xy up to the crash), overall and on strong units.
	cz = [e for e in eps if e["crashed"] and e["rmse_z"] is not None]
	zd = [e for e in cz if e["rmse_z"] > e["rmse_xy"]]
	st = [e for e in cz if band(A[e["unit"]]) == "strong>=1.05"]
	print(f"  H1 z-share crashed: z-dominated {len(zd)}/{len(cz)} · on strong units {len(st)}/{len(cz)} "
	      f"(z-dominated there {sum(1 for e in st if e['rmse_z'] > e['rmse_xy'])})")


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("cmd", choices=("dump", "report"))
	ap.add_argument("k")
	ap.add_argument("--T", type=float, default=15.0)
	ap.add_argument("--cell", choices=("nom", "all"), default="all")
	ap.add_argument("--laps", type=float, default=4.0)
	ap.add_argument("--clamp", type=float, default=None)
	ap.add_argument("--vs", default=None)
	o = ap.parse_args()
	(dump(o.k, o.cell, o.T, o.laps, o.clamp) if o.cmd == "dump" else report(o.k, o.cell, o.T, o.vs))


if __name__ == "__main__":
	main()
