"""Tables for docs/directed_mutation_probe_results.md from children.jsonl (probe.py). Plain text, pipe-delimited."""
import json, sys
from math import comb
import numpy as np

OUT = "/Volumes/20260401-WDBlack-SN850X-2TB/src/ids/directed-probe/wnn/logs/ids/directed_probe"
ARMS = ("directed", "random", "noanchor")
rows = [json.loads(l) for l in open(f"{OUT}/children.jsonl")]
flows = sorted({r["flow"] for r in rows})
kids = {(r["flow"], r["arm"], r["i"]): r for r in rows if r["arm"] != "parent"}
parents = {r["flow"]: r for r in rows if r["arm"] == "parent"}


def sel(arm, flow=None):
	return [r for (f, a, _), r in sorted(kids.items()) if a == arm and (flow is None or f == flow)]


def ms(x):
	x = np.asarray(x, float)
	return f"{x.mean():+.4f} ± {x.std(ddof=1):.4f}" if len(x) > 1 else f"{x.mean():+.4f}"


def sign_p(wins, n):
	"""Two-sided exact sign test (ties dropped by the caller)."""
	k = min(wins, n - wins)
	return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def arm_line(label, rs):
	dj = [r["d_j_f1"] for r in rs]; dc = [r["d_cv_f1"] for r in rs]
	ratio = np.mean(dc) / np.mean(dj) if np.mean(dj) != 0 else float("nan")
	return (f"{label:<22}| {sum(d > 0 for d in dj):>3}/{len(rs):<3} | {ms(dj):>18} | {ms([r['d_j_fpr'] for r in rs]):>18} | "
		f"{ms([r['d_j_auc'] for r in rs]):>18} | {ms([r['d_j_rec_at'] for r in rs]):>18} | {sum(d > 0 for d in dc):>3}/{len(rs):<3} | "
		f"{ms(dc):>18} | {ms([r['d_fit'] * 1e4 for r in rs]):>18} | {ratio:>8.2f}")


HEAD = (f"{'arm (genome)':<22}| judge wins | judge dF1 (pp)     | judge dFPR (pp)    | judge dAUC (pp)    | judge dRec@FPR(pp) | "
	f"CV wins | CV dF1 (pp)        | CV dFit gain x1e-4 | CV/judge")


def main_table():
	print(HEAD); print("-" * len(HEAD))
	for arm in ARMS:
		print(arm_line(f"{arm} (pooled)", sel(arm)))
		for f in flows:
			print(arm_line(f"  {arm} {f}", sel(arm, f)))
		print("-" * len(HEAD))


def paired(a, b):
	print(f"\npaired on the same victim, {a} vs {b} (judge dF1; ties dropped):")
	for f in flows + [None]:
		x = np.array([r["d_j_f1"] for r in sel(a, f)]); y = np.array([r["d_j_f1"] for r in sel(b, f)])
		w, l = int((x > y).sum()), int((x < y).sum())
		print(f"  {f or 'pooled':<8} {a} better {w:>3}, worse {l:>3}, tie {len(x) - w - l:>3} | mean diff {ms(x - y)} pp | sign p = {sign_p(w, w + l):.3g}")


def parent_table():
	print("parents (K-fold CV over folds 0-4; judge = fold 5, trained on folds 0-4):")
	for f in flows:
		p = parents[f]
		print(f"  {f}: CV F1 {p['cv_f1']:.3f} FPR {p['cv_fpr']:.3f} fit {p['fit']:.4f} | judge F1 {p['j_f1']:.3f} FPR {p['j_fpr']:.3f} AUC {p['j_auc']:.3f}")


def gate():
	ok = [np.mean([r["d_j_f1"] > 0 for r in sel("directed", f)]) > np.mean([r["d_j_f1"] > 0 for r in sel("random", f)]) for f in flows]
	print(f"\nprereg gate (directed judge beat-rate > random's on 3/3 genomes): {sum(ok)}/{len(flows)} -> {'PASS' if all(ok) and len(ok) == 3 else 'FAIL'}")
	print(f"directed moves with E_j empty (uniform fallback): {sum(not r['directed'] for r in sel('directed'))}/{len(sel('directed'))}")


if __name__ == "__main__":
	parent_table(); print(); main_table(); paired("directed", "random"); paired("noanchor", "random"); paired("directed", "noanchor"); gate()
