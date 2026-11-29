"""CTRL-97 step 4: the latency curve — fails and err vs FIXED control latency (0..12 ms), everything else at the all-in
levels, 10 s, 35 TEST units x 100 eps. REPORT-ONLY (reads the score97.py curve caches).

  curve97.py [--csv ctrl97/data/latency_curve.csv]

Prints one table (rows = controller groups, columns = latency; cell = fails Σ/episodes and mean err °, means over the
group's seeds that are scored) and writes the per-controller CSV for the figure:
  group, controller, seed, latency_ms, fails, episodes, stable_pct, err_deg, steady_deg, pos_m
A group with a missing seed at some latency prints the seeds it has as (n=k).
"""
import argparse, csv, glob, json, os, re, statistics, sys
HERE = os.path.dirname(os.path.abspath(__file__))
CURVE = os.path.join(HERE, "data", "curve")
LAT = (0, 2, 4, 6, 8, 10, 12)
GROUPS = [("WNN l2bnmi (base)", r"l2bnmi_s(\d)"), ("WNN l2bnmiz (DR)", r"l2bnmiz_s(\d)"),
	("MPCOF eq-info (ref)", r"(mpcofB)"), ("PID", r"(pid)")]
for arm, lab in (("a", "2×64"), ("b", "2×574"), ("c", "2×366")):
	for v, vl in (("", "raw"), ("cap", "capped"), ("dr", "DR")):
		GROUPS.append((f"MLP ({arm}) {lab} {vl}", rf"mlp{arm}{v}_s(\d)"))


def load():
	R = []
	for p in glob.glob(os.path.join(CURVE, "*__allat*__10s.json")):
		d = json.load(open(p))
		R.append(d)
	return R


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--csv", default=os.path.join(HERE, "data", "latency_curve.csv"))
	o = ap.parse_args()
	R = load()
	rows, out = [], []
	for g, rx in GROUPS:
		members = [d for d in R if re.fullmatch(rx, d["controller"])]
		if not members:
			continue
		cells = []
		for ms in LAT:
			m = [d for d in members if d["latency_ms"] == ms]
			if not m:
				cells.append("–"); continue
			f, n = sum(d["fails"] for d in m), sum(d["episodes"] for d in m)
			e = statistics.mean(d["err"] for d in m)
			nn = "" if len(m) in (1, 3) else f" (n={len(m)})"
			cells.append(f"{f}/{n} {e:.2f}°{nn}")
		rows.append([g] + cells)
		for d in sorted(members, key=lambda d: (d["controller"], d["latency_ms"])):
			mm = re.fullmatch(rx, d["controller"]).group(1)
			out.append(dict(group=g, controller=d["controller"], seed=mm if mm.isdigit() else "", latency_ms=d["latency_ms"],
			                fails=d["fails"], episodes=d["episodes"], stable_pct=d["stable"], err_deg=round(d["err"], 4),
			                steady_deg=round(d["steady"], 4), pos_m=round(d["pos"], 4)))
	h = ["controller (fails Σ/eps · mean err)"] + [f"{ms} ms" for ms in LAT]
	w = [max(len(r[i]) for r in [h] + rows) for i in range(len(h))]
	print("latency curve: all-in levels, control latency FIXED per column, 10 s, 35 TEST units x 100 eps per controller-seed")
	for r in [h] + rows:
		print(" | ".join(r[i].ljust(w[i]) for i in range(len(h))))
	with open(o.csv, "w", newline="") as f:
		wr = csv.DictWriter(f, fieldnames=list(out[0]) if out else ["group"])
		wr.writeheader()
		wr.writerows(out)
	print(f"csv: {o.csv} ({len(out)} rows)")


if __name__ == "__main__":
	main()
