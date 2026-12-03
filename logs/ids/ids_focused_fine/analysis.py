"""Fine-sweep tables + smooth fit + knee. Draw-SD = pooled within-genome SD of dF1 over the 5 draws (sqrt of the mean
of the 3 per-genome variances). Smooth fit: least squares, quadratic in (W, log2 q) with interaction, on the 49 point
means of one (arm, variant). Plateau = max of the fitted surface on the grid. Knee = among points whose WORST draw
(15 pairs) has FPR <= 0.288, the smallest W, then the smallest q, whose fitted dF1 >= plateau - draw-SD(point)."""
import json, sys
import numpy as np, pandas as pd
OUT = "/Users/lacg/wnn/logs/ids/ids_focused_fine"; CAP = 0.288
R = [json.loads(l) for l in open(f"{OUT}/sweep.jsonl")]
P = pd.DataFrame([r for r in R if r["step"] == "point"])
M = pd.DataFrame([json.loads(l) for l in open(f"{OUT}/mech.jsonl")]) if len(sys.argv) < 2 else None
def dsd(g):
	return float(np.sqrt(g.groupby("flow").dF1.var(ddof=1).mean()))
rows = []
for (arm, var, W, q), g in P.groupby(["arm", "var", "W", "q"]):
	rows.append(dict(arm=arm, var=var, W=W, q=q, n=len(g), F1=g.f1.mean(), dF1=g.dF1.mean(), dsd=dsd(g), wins=int((g.dF1 > 0).sum()),
		FPR=g.fpr.mean(), maxFPR=g.fpr.max(), r25=g.r25.mean(), dr25=g.dr25.mean(), aucS=g.aucS.mean(), aucT=g.aucT.mean(), cellsM=g.cells.mean() / 1e6,
		g7591=g[g.flow == 7591].dF1.mean(), g7592=g[g.flow == 7592].dF1.mean(), g7593=g[g.flow == 7593].dF1.mean()))
T = pd.DataFrame(rows)
def fit(t):
	x = (t.W.values - 104) / 24; z = (np.log2(t.q.values) - np.log2(40)) / 1.3
	A = np.column_stack([np.ones_like(x), x, z, x * x, z * z, x * z]); c, *_ = np.linalg.lstsq(A, t.dF1.values, rcond=None); f = A @ c
	return f, float(np.std(t.dF1.values - f, ddof=6)), c
knees = {}
for (arm, var), t in T.groupby(["arm", "var"]):
	t = t.sort_values(["W", "q"]).copy(); f, rsd, c = fit(t); T.loc[t.index, "fit"] = f; plateau = f.max(); T.loc[t.index, "plateau"] = plateau
	ok = t[(t.maxFPR <= CAP) & (f >= plateau - t.dsd.values)].sort_values(["W", "q"])
	ok_q = t[(t.maxFPR <= CAP) & (f >= plateau - t.dsd.values)].sort_values(["q", "W"])
	cap_ok = t[t.maxFPR <= CAP]
	knees[(arm, var)] = dict(plateau=plateau, at=tuple(t.iloc[int(np.argmax(f))][["W", "q"]].astype(int)), resid_sd=rsd, med_dsd=float(t.dsd.median()),
		knee_Wfirst=tuple(ok.iloc[0][["W", "q"]].astype(int)) if len(ok) else None, knee_qfirst=tuple(ok_q.iloc[0][["W", "q"]].astype(int)) if len(ok_q) else None,
		n_cap_ok=len(cap_ok), best_cap_ok=tuple(cap_ok.sort_values("dF1").iloc[-1][["W", "q", "dF1"]]) if len(cap_ok) else None, coef=c.round(4).tolist())
pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500)
T.to_csv(f"{OUT}/fine_table.csv", index=False)
fmt = lambda t: t[["arm", "var", "W", "q", "F1", "dF1", "dsd", "wins", "FPR", "maxFPR", "dr25", "aucS", "aucT", "cellsM", "fit", "g7591", "g7592", "g7593"]].round(3).to_string(index=False)
for arm in ("S", "S+T80"):
	for var in ("a", "b"):
		print(f"\n== arm {arm} variant {var} ==\n" + fmt(T[(T.arm == arm) & (T["var"] == var)]))
print("\n== knees ==")
for k, v in knees.items(): print(k, json.dumps(v, default=float))
# W-curves and q-curves (raw mean +- draw-SD and fit) per variant, arm S
for var in ("a", "b"):
	t = T[(T.arm == "S") & (T["var"] == var)]
	print(f"\n== dF1 grid (raw mean / draw-SD / fit / maxFPR) arm S var {var} ==")
	for q in sorted(t.q.unique()):
		r = t[t.q == q].sort_values("W"); print(f"q={q:3d} " + "  ".join(f"W{int(a.W)}:{a.dF1:+.3f}±{a.dsd:.3f}/{a.fit:+.3f}/{a.maxFPR:.3f}" for a in r.itertuples()))
	print("marginal over q, by W:", t.groupby("W").dF1.mean().round(3).to_dict()); print("marginal over W, by q:", t.groupby("q").dF1.mean().round(3).to_dict())
# T width check at the best capped S point per variant
for var in ("a", "b"):
	k = knees[("S", var)]["knee_Wfirst"]
	if k is None: continue
	print(f"\n== T width check at S knee {k} var {var} ==")
	print(fmt(T[(T.W == k[0]) & (T.q == k[1]) & (T["var"] == var)]))
json.dump({f"{a}|{v}": d for (a, v), d in knees.items()}, open(f"{OUT}/knees.json", "w"), default=float, indent=1)
if M is not None:
	print("\n== mechanism ==")
	c = M[M.step == "conn"].pivot_table(index="W", columns="q", values="jaccard").round(3); print("pairwise Jaccard (W x q)\n", c.to_string())
	print(M[M.step == "conn"].groupby("W")[["sbytes_cuts", "ttl_bits"]].mean().round(1).to_string())
	print(M[M.step == "addr"].drop(columns=["step"]).round(3).to_string(index=False))
