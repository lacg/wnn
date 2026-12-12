"""Summarise reach.yaml (VAL): per probe, dF1 / dFPR vs the same-draw G pick, wins over 9 (3 genomes x 3 draws)."""
from collections import defaultdict

import numpy as np

import ids_graft_gap_common as C
from wnn.io import research_yaml as ry

rows = list(ry.load_records(f"{C.OUT}/reach.yaml"))
ref = {(r["flow"], r["seed_off"]): r for r in rows if r["probe"] == "G (pick)"}
by = defaultdict(list)
for r in rows:
	g = ref[(r["flow"], r["seed_off"])]
	key = r["probe"].replace(f"S{r['cand'].split()[0][1:]}", "S*") if False else r["probe"]
	by[r["probe"]].append((r["flow"], r["seed_off"], r["f1"] - g["f1"], r["fpr"] - g["fpr"], r["fpr"], r["cand"]))
print("VAL, paired with the same genome's G pick at the same graft seed; wins = dF1 > 0 of 9")
print(f"{'probe':<28} {'dF1 mean':>9} {'sd':>6} {'wins':>5} {'dFPR':>8} {'max FPR':>8}  per-genome dF1 (7591/7592/7593)   cands")
for p, v in by.items():
	d = np.array([x[2] for x in v]); dp = np.array([x[3] for x in v])
	per = [np.mean([x[2] for x in v if x[0] == f]) for f, _, _ in C.PAIRS]
	cands = sorted({x[5] for x in v})
	print(f"{p:<28} {d.mean():+9.3f} {d.std(ddof=1) if len(d) > 1 else 0:6.3f} {int((d > 0).sum()):>3}/{len(d)} {dp.mean():+8.4f}"
		f" {max(x[4] for x in v):8.3f}  {per[0]:+.3f} / {per[1]:+.3f} / {per[2]:+.3f}   {'; '.join(cands)}")
g = [r for r in rows if r["probe"] == "G (pick)"]
print("\nG pick per draw (VAL F1 / FPR):", "; ".join(f"{r['flow']}+{r['seed_off']}: {r['f1']:.3f}/{r['fpr']:.3f}" for r in g))
