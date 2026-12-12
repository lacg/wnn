"""IDS graft gap, step 2 (VAL only): decompose the G-vs-RF-raw VAL gap by region x attack category x FN/FP.

Inputs (no Rust here): val_margins.npz from step 1 (E and G at their own F1-optimal VAL tau = margin_val_cal rule);
IDS-77 RF raw top-20 VAL probabilities (fit on TRAIN only, 100 trees, depth None, seeds 20421-23; VAL threshold rule
of verify_ids_baselines) and RF on the cut-E bits (seed 20421). Pairs: (7591/7645, rf20421), (7592/7648, rf20422),
(7593/7651, rf20423).

Counterfactual (as IDS-86 p1a): take model A's VAL predictions, substitute model B's on region R only, recompute macro
F1; dF1_R is R's share of the B-A gap.

	cd /Users/lacg/wnn && PYTHONPATH=src:scripts/analysis nice -n 10 wnn/bin/python scripts/analysis/ids_graft_gap_decomp.py
"""

import numpy as np
import pandas as pd

import ids_graft_gap_common as C
from wnn.io import research_yaml as ry

NAMES = ry.load(f"{C.I77}/meta.yaml")["names"]


def val_frame():
	import verify_ids_baselines as V
	from datasets import load_dataset
	va = load_dataset(V.HF_REPOS["unsw"], "random_3way")["validation"].to_pandas()
	lab = np.load(f"{C.I77}/val_labels.npz")
	assert np.array_equal(va.label.values, lab["y_bin"])
	return va, lab["y_bin"].astype(int), lab["y_multi"]


def regions(va):
	st, cs = va.sttl.values, va.ct_state_ttl.values
	S = (st == 254) & (cs == 1); T = (st == 254) & (cs == 2); U = (st == 62) & (cs == 1)
	return {"S (254,1)": S, "T (254,2)": T, "U (62,1)": U, "rest": ~(S | T | U)}


def preds():
	z = np.load(f"{C.OUT}/val_margins.npz")
	cat = list(ry.load_records(f"{C.I77}/rf_val_cat.yaml"))
	rthr = {r["seed"]: r["thr"] for r in cat if r.get("model") == "rf_raw"}
	ethr = [r["thr"] for r in cat if r.get("model") == "rf_E"][0]
	P = {}
	for ef, gf, seed in C.PAIRS:
		P[("E", ef)] = z[f"E_{ef}"] >= z[f"tau_E_{ef}"]
		P[("G", ef)] = z[f"G_{ef}"] >= z[f"tau_G_{ef}"]
		P[("RF", ef)] = np.round(np.load(f"{C.I77}/pv_rf_raw_{seed}.npy").astype(np.float64), 6) >= rthr[seed]   # undo float32 storage: the stored rule
	P[("RFE", 7591)] = np.round(np.load(f"{C.I77}/pv_rf_E_20421.npy").astype(np.float64), 6) >= ethr
	return P


def decompose(a, b, yb, yv, REG, pair):
	"""Rows: per region and per (region, category) the B-substituted counterfactual dF1 and the disagreement counts."""
	fa, pa = C.macro_f1(a, yb); fb, pb = C.macro_f1(b, yb)
	rows = [dict(pair=pair, region="ALL", cat="(all)", n=len(yb), dF1=fb - fa, A_f1=fa, B_f1=fb, A_fpr=pa, B_fpr=pb,
		fn_A_only=int(((yb == 1) & ~a & b).sum()), fn_B_only=int(((yb == 1) & a & ~b).sum()),
		fp_A_only=int(((yb == 0) & a & ~b).sum()), fp_B_only=int(((yb == 0) & ~a & b).sum()),
		A_fn=int(((yb == 1) & ~a).sum()), B_fn=int(((yb == 1) & ~b).sum()), A_fp=int(((yb == 0) & a).sum()), B_fp=int(((yb == 0) & b).sum()))]
	for name, m in REG.items():
		A = m & (yb == 1); B = m & (yb == 0)
		cf = np.where(m, b, a)
		rows.append(dict(pair=pair, region=name, cat="(all)", n=int(m.sum()), att=int(A.sum()), dF1=C.macro_f1(cf, yb)[0] - fa,
			fn_A_only=int((A & ~a & b).sum()), fn_B_only=int((A & a & ~b).sum()), fp_A_only=int((B & a & ~b).sum()),
			fp_B_only=int((B & ~a & b).sum()), A_fn=int((A & ~a).sum()), B_fn=int((A & ~b).sum()), A_fp=int((B & a).sum()), B_fp=int((B & b).sum())))
		for c in np.unique(yv[m]):
			Ac = m & (yv == c)
			cfc = np.where(Ac, b, a)
			lab = "Normal(FP)" if c == 0 else NAMES[c]
			r = dict(pair=pair, region=name, cat=lab, n=int(Ac.sum()), dF1=C.macro_f1(cfc, yb)[0] - fa)
			if c == 0:
				r.update(fp_A_only=int((Ac & a & ~b).sum()), fp_B_only=int((Ac & ~a & b).sum()), A_fp=int((Ac & a).sum()), B_fp=int((Ac & b).sum()))
			else:
				r.update(fn_A_only=int((Ac & ~a & b).sum()), fn_B_only=int((Ac & a & ~b).sum()), A_fn=int((Ac & ~a).sum()), B_fn=int((Ac & ~b).sum()))
			rows.append(r)
	return rows


def table(rows, title):
	d = pd.DataFrame(rows)
	g = d.groupby(["region", "cat"], sort=False).mean(numeric_only=True)
	cols = [c for c in ("n", "dF1", "A_fn", "B_fn", "fn_A_only", "fn_B_only", "A_fp", "B_fp", "fp_A_only", "fp_B_only") if c in g]
	g = g[cols]
	g = g[(g["dF1"].abs() >= 0.004) | (g.index.get_level_values("cat") == "(all)")]
	print(f"\n=== {title} (VAL; mean over pairs; A = first model, B = substituted) ===")
	print(g.round(3).to_string())
	return d


def cell_mining(P, yb, va):
	"""G-only FN minus RF-only FN (and FP) per (sttl, ct_state_ttl, proto, service, state) cell, mean over pairs."""
	keys = va[["sttl", "ct_state_ttl", "proto", "service", "state"]].astype(str).agg("|".join, axis=1).values
	out = []
	for ef, _, _ in C.PAIRS:
		g, r = P[("G", ef)], P[("RF", ef)]
		df = pd.DataFrame({"k": keys, "gfn": (yb == 1) & ~g & r, "rfn": (yb == 1) & g & ~r,
			"gfp": (yb == 0) & g & ~r, "rfp": (yb == 0) & ~g & r, "att": yb == 1, "nor": yb == 0})
		out.append(df.groupby("k").sum())
	m = sum(out) / len(out)
	m["net_fn"] = m.gfn - m.rfn; m["net_fp"] = m.gfp - m.rfp
	print("\n=== cells by net FN (G-only minus RF-only, VAL, mean of 3 pairs) — top 15 ===")
	print(m.sort_values("net_fn", ascending=False).head(15).round(1).to_string())
	print("\n=== cells by net FP (G-only minus RF-only) — top 8 and bottom 5 ===")
	s = m.sort_values("net_fp", ascending=False)
	print(pd.concat([s.head(8), s.tail(5)]).round(1).to_string())
	m.to_csv(f"{C.OUT}/val_cells.csv")


def matched_fpr(P, yb):
	z = np.load(f"{C.OUT}/val_margins.npz")
	rprob = {s: np.load(f"{C.I77}/pv_rf_raw_{s}.npy") for _, _, s in C.PAIRS}
	print("\n=== recall at matched VAL FPR (best threshold with FPR <= bound), % ===")
	for tag, src in (("E", "E"), ("G", "G")):
		for ef, _, _ in C.PAIRS:
			print(f"  {tag} {ef}  " + "  ".join(f"<= {b:.3f}: {rec_at(z[f'{src}_{ef}'], yb, b):.2f}" for b in (0.20, 0.25, 0.288, 0.30)))
	for _, _, s in C.PAIRS:
		print(f"  RF {s} " + "  ".join(f"<= {b:.3f}: {rec_at(rprob[s], yb, b):.2f}" for b in (0.20, 0.25, 0.288, 0.30)))


def rec_at(m, yb, bound):
	m = np.asarray(m, dtype=np.float64); P = (yb == 1).sum(); N = (yb == 0).sum()
	o = np.argsort(-m, kind="stable"); ms = m[o]; ys = yb[o]
	tp = np.cumsum(ys == 1); fp = np.cumsum(ys == 0); last = np.r_[ms[1:] != ms[:-1], True]
	ok = fp[last] / N * 100 <= bound
	return float(tp[last][ok].max() / P * 100) if ok.any() else 0.0


def main():
	va, yb, yv = val_frame()
	REG = regions(va)
	P = preds()
	pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
	print("=== per-model VAL operating point (own threshold) ===")
	for k, p in P.items():
		f1, fpr = C.macro_f1(p, yb)
		print(f"  {k[0]:>3} {k[1]}  F1 {f1:.3f}  FPR {fpr:.3f}  FN {int(((yb == 1) & ~p).sum())}  FP {int(((yb == 0) & p).sum())}"
			f"  Fuzzers rec {p[yv == NAMES.index('Fuzzers')].mean() * 100:.1f}")
	rows = []
	for ef, _, _ in C.PAIRS:
		rows += decompose(P[("G", ef)], P[("RF", ef)], yb, yv, REG, f"G{ef}/RF")
	table(rows, "G -> RF raw").to_csv(f"{C.OUT}/val_decomp_G_RF.csv", index=False)
	rows = []
	for ef, _, _ in C.PAIRS:
		rows += decompose(P[("E", ef)], P[("G", ef)], yb, yv, REG, f"E{ef}/G")
	table(rows, "E -> G (what the graft closed)").to_csv(f"{C.OUT}/val_decomp_E_G.csv", index=False)
	table(decompose(P[("RFE", 7591)], P[("RF", 7591)], yb, yv, REG, "RFE/RF20421"),
		"RF on cut-E bits -> RF raw (encoding, seed 20421)").to_csv(f"{C.OUT}/val_decomp_RFE_RF.csv", index=False)
	table(decompose(P[("G", 7591)], P[("RFE", 7591)], yb, yv, REG, "G7591/RFE"),
		"G -> RF on cut-E bits (model on the same bits, s1)").to_csv(f"{C.OUT}/val_decomp_G_RFE.csv", index=False)
	cell_mining(P, yb, va)
	matched_fpr(P, yb)


if __name__ == "__main__":
	main()
