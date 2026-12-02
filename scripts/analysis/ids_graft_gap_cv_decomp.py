"""IDS graft gap, TRAIN-CV readout: out-of-fold (OOF) decomposition and the encoding-resolution ablation.

Each model's OOF scores over all 1.27M TRAIN rows are read at its own F1-optimal OOF threshold (the TRAIN-CV analog of
margin_val_cal; RF uses the classical linspace rule). Regions S/T/U/rest from the retained TRAIN columns.

	cd /Users/lacg/wnn && PYTHONPATH=src:scripts/analysis:scripts nice -n 10 wnn/bin/python scripts/analysis/ids_graft_gap_cv_decomp.py
"""
import json

import numpy as np
import pandas as pd

import ids_graft_gap_common as C
from ids_graft_gap_decomp import NAMES, decompose, table


def train_meta():
	fac = C.factory()
	d = C.load_dataset(fac)
	st, cs = np.asarray(d.train_columns["sttl"]), np.asarray(d.train_columns["ct_state_ttl"])
	S = (st == 254) & (cs == 1); T = (st == 254) & (cs == 2); U = (st == 62) & (cs == 1)
	return np.asarray(d.y_train_binary).astype(int), np.asarray(d.y_train_multi), \
		{"S (254,1)": S, "T (254,2)": T, "U (62,1)": U, "rest": ~(S | T | U)}


def main():
	yb, yv, REG = train_meta()
	pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
	rf = dict(np.load(f"{C.OUT}/cv_rf.npz"))
	P = {}
	for k, p in rf.items():
		p = np.round(p.astype(np.float64), 6)
		P[k] = p >= C.rf_threshold(yb, p)
	try:
		w = np.load(f"{C.OUT}/cv_wnn.npz")
		for k in w.files:
			m = w[k].astype(np.float64)
			P[k] = m >= C.f1_opt_tau(m, yb)
	except FileNotFoundError:
		pass
	fz = NAMES.index("Fuzzers")
	print("=== TRAIN-CV OOF operating points (own threshold) ===")
	for k, p in P.items():
		f1, fpr = C.macro_f1(p, yb)
		print(f"  {k:<26} F1 {f1:.3f}  FPR {fpr:.3f}  FN {int(((yb == 1) & ~p).sum()):>6}  FP {int(((yb == 0) & p).sum()):>6}"
			f"  Fuzzers rec {p[yv == fz].mean() * 100:.1f}  Fuzz-S {p[(yv == fz) & REG['S (254,1)']].mean() * 100:.1f}"
			f"  Fuzz-T {p[(yv == fz) & REG['T (254,2)']].mean() * 100:.1f}", flush=True)
	if "G_7591" in P:
		rows = []
		for ef, _, _ in C.PAIRS:
			rows += decompose(P[f"G_{ef}"], P["rf_raw"], yb, yv, REG, f"G{ef}/RF")
		table(rows, "TRAIN-CV: G -> RF raw").to_csv(f"{C.OUT}/cv_decomp_G_RF.csv", index=False)
		rows = []
		for ef, _, _ in C.PAIRS:
			rows += decompose(P[f"E_{ef}"], P[f"G_{ef}"], yb, yv, REG, f"E{ef}/G")
		table(rows, "TRAIN-CV: E -> G").to_csv(f"{C.OUT}/cv_decomp_E_G.csv", index=False)
		rows = []
		for ef, _, _ in C.PAIRS:
			rows += decompose(P[f"G_{ef}"], P["rf_bucket"], yb, yv, REG, f"G{ef}/RFb")
		table(rows, "TRAIN-CV: G -> RF on cut-E buckets").to_csv(f"{C.OUT}/cv_decomp_G_RFb.csv", index=False)
	table(decompose(P["rf_bucket"], P["rf_raw"], yb, yv, REG, "RFb/RF"),
		"TRAIN-CV: RF on cut-E buckets -> RF raw (encoding)").to_csv(f"{C.OUT}/cv_decomp_RFb_RF.csv", index=False)
	abl = [k for k in P if k.startswith("rf_bucket_raw_")]
	if abl:
		base = C.macro_f1(P["rf_bucket"], yb)[0]; gap = C.macro_f1(P["rf_raw"], yb)[0] - base
		print(f"\n=== TRAIN-CV encoding ablation: RF buckets with ONE feature raw (gap raw - bucket = {gap:+.3f}) ===")
		for k in abl:
			f1, fpr = C.macro_f1(P[k], yb)
			rT = decompose(P["rf_bucket"], P[k], yb, yv, REG, k)
			share = {r["region"]: r["dF1"] for r in rT if r["cat"] == "(all)" and r["region"] != "ALL"}
			print(f"  {k[14:]:<18} F1 {f1:.3f} (d {f1 - base:+.3f} = {100 * (f1 - base) / gap:5.0f}% of gap) FPR {fpr:.3f}  "
				+ "  ".join(f"{n.split()[0]} {v:+.3f}" for n, v in share.items()))


if __name__ == "__main__":
	main()
