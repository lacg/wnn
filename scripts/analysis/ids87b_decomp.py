"""IDS-87b step 1b (TRAIN-CV only): where do the unswt E genomes' OOF errors concentrate, and where does RF raw
top-20 (same folds) beat them? By TTL-signature anchor pattern (sttl, ct_state_ttl[, dttl]) x attack_cat.

Each model is read at its own F1-optimal OOF threshold (TRAIN-CV analog of margin_val_cal). Counterfactual as IDS-86
p1a: substitute RF's OOF predictions into E's on one region only, recompute macro F1 -> the region's share of the gap.
Mean over the 3 hosts (each host = its genome on its own fold partition).

	cd /Users/lacg/wnn && PYTHONPATH=.claude/worktrees/ids87-graft/src:.claude/worktrees/ids87-graft/scripts/analysis \
		nice -n 10 wnn/bin/python .claude/worktrees/ids87-graft/scripts/analysis/ids87b_decomp.py [dttl]
"""
import sys

import numpy as np
import pandas as pd

import ids87b_common as C


def frame():
	from datasets import load_dataset
	import verify_ids_baselines as V
	tr = load_dataset(V.HF_REPOS["unsw"], C.SPLIT, split="train").to_pandas()
	tr["attack_cat"] = tr.attack_cat.fillna("Normal").astype(str).str.strip().replace({"": "Normal", "Backdoors": "Backdoor"})
	return tr


def preds(yb):
	z = np.load(f"{C.OUT}/oof.npz")
	P = {}
	for f in C.HOSTS:
		for t in ("E", "RF"):
			m = z[f"{t}_{f}"].astype(np.float64)
			P[(t, f)] = m >= C.f1_opt_tau(m, yb)
	return P


def main():
	tr = frame()
	yb = tr.label.values.astype(int)
	P = preds(yb)
	keys = ["sttl", "ct_state_ttl"] + (["dttl"] if "dttl" in sys.argv[1:] else [])
	sig = tr[keys].astype(str).agg(",".join, axis=1).values
	cat = tr.attack_cat.values
	base = {f: C.macro_f1(P[("E", f)], yb)[0] for f in C.HOSTS}
	gap = np.mean([C.macro_f1(P[("RF", f)], yb)[0] - base[f] for f in C.HOSTS])
	print(f"TRAIN-CV OOF: E F1 " + " / ".join(f"{base[f]:.3f}" for f in C.HOSTS) + f"; RF raw - E gap (mean) {gap:+.3f}")
	rows = []
	for s in pd.unique(sig):
		m = sig == s
		if m.sum() < 200:
			continue
		for c in ["(all)"] + sorted(pd.unique(cat[m])):
			mm = m if c == "(all)" else m & (cat == c)
			if c != "(all)" and mm.sum() < 100:
				continue
			r = dict(sig=s, cat=c, n=int(mm.sum()), benign=int((mm & (yb == 0)).sum()))
			d, efn, efp, rfn, rfp = [], [], [], [], []
			for f in C.HOSTS:
				a, b = P[("E", f)], P[("RF", f)]
				d.append(C.macro_f1(np.where(mm, b, a), yb)[0] - base[f])
				efn.append(((yb == 1) & mm & ~a).sum()); efp.append(((yb == 0) & mm & a).sum())
				rfn.append(((yb == 1) & mm & ~b).sum()); rfp.append(((yb == 0) & mm & b).sum())
			r.update(dF1=np.mean(d), dF1_min=np.min(d), E_FN=np.mean(efn), E_FP=np.mean(efp), RF_FN=np.mean(rfn), RF_FP=np.mean(rfp))
			rows.append(r)
	df = pd.DataFrame(rows)
	df["E_err"] = df.E_FN + df.E_FP
	pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
	allr = df[df.cat == "(all)"].sort_values("E_err", ascending=False)
	print("\n=== by signature (" + ",".join(keys) + "), sorted by E errors (mean of 3 hosts, TRAIN-CV OOF) ===")
	print(allr.round(3).to_string(index=False))
	print("\n=== signature x attack_cat, |dF1| >= 0.02 or E_err >= 300 ===")
	sub = df[(df.cat != "(all)") & ((df.dF1.abs() >= 0.02) | (df.E_err >= 300))].sort_values("dF1", ascending=False)
	print(sub.round(3).to_string(index=False))
	tag = "_".join(keys)
	df.to_csv(f"{C.OUT}/decomp_{tag}.csv", index=False)
	tot = {"E_FN": np.mean([((yb == 1) & ~P[("E", f)]).sum() for f in C.HOSTS]), "E_FP": np.mean([((yb == 0) & P[("E", f)]).sum() for f in C.HOSTS])}
	print("\ntotals (mean):", tot)


if __name__ == "__main__":
	main()
