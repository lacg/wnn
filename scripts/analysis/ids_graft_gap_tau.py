"""IDS graft gap, lever probe D (VAL only, no Rust): a per-stratum threshold on G's margin.

The global margin_val_cal tau is F1-optimal on VAL. Here stratum R (T, U or S) gets its own tau_R, chosen jointly
with the global tau on VAL. Threshold calibration is exactly what VAL is for, but a second free threshold can overfit,
so the number that counts is the selection-honest split-half: pick (tau, tau_R) on a random half of VAL, score the
other half; the base picks its own tau on the same half. 50 splits per genome.

	cd /Users/lacg/wnn && PYTHONPATH=src:scripts/analysis nice -n 10 wnn/bin/python scripts/analysis/ids_graft_gap_tau.py
"""
import numpy as np

import ids_graft_gap_common as C
from ids_graft_gap_decomp import regions, val_frame

GRID_G, GRID_R = 300, 200


def counts(m, y, grid):
	"""TP, FP at every threshold of `grid` (pred = m >= t)."""
	pos = np.sort(m[y == 1]); neg = np.sort(m[y == 0])
	tp = len(pos) - np.searchsorted(pos, grid, side="left"); fp = len(neg) - np.searchsorted(neg, grid, side="left")
	return tp, fp


def f1_grid(tp, fp, P, N):
	fn = P - tp; tn = N - fp
	return (2 * tp / np.maximum(2 * tp + fp + fn, 1) + 2 * tn / np.maximum(2 * tn + fn + fp, 1)) / 2 * 100


def grids(m, mask):
	qg = np.unique(m[m >= np.quantile(m, 0.9)])                        # every distinct score in the top decile
	qr = np.unique(np.r_[np.quantile(m[mask], np.linspace(0.0, 1.0, GRID_R)), qg[:: max(1, len(qg) // GRID_R)]])
	return qg, qr


def fit(m, y, mask, rows, qg, qr):
	"""(tau_global, tau_R) maximising macro F1 on `rows`; the base (single tau) as well."""
	o, r = rows & ~mask, rows & mask
	tpo, fpo = counts(m[o], y[o], qg); tpr, fpr = counts(m[r], y[r], qr)
	P = int(y[rows].sum()); N = int((y[rows] == 0).sum())
	F = f1_grid(tpo[:, None] + tpr[None, :], fpo[:, None] + fpr[None, :], P, N)
	i, j = np.unravel_index(int(np.argmax(F)), F.shape)
	tpb, fpb = counts(m[rows], y[rows], qg)
	b = int(np.argmax(f1_grid(tpb, fpb, P, N)))
	return qg[i], qr[j], qg[b]


def score(m, y, mask, rows, tg, tr):
	pred = np.where(mask, m >= tr, m >= tg)
	return C.macro_f1(pred[rows], y[rows])


def main():
	va, yb, _ = val_frame()
	REG = regions(va)
	z = np.load(f"{C.OUT}/val_margins.npz")
	allr = np.ones(len(yb), bool)
	print("per-stratum threshold on G (VAL). in-sample = both taus fit on all VAL (optimistic);"
		" honest = split-half, 50 splits, mean dF1 vs single-tau base (share positive)")
	for name in ("T (254,2)", "S (254,1)", "U (62,1)"):
		mask = REG[name]
		for ef, _, _ in C.PAIRS:
			m = z[f"G_{ef}"].astype(np.float64)
			qg, qr = grids(m, mask)
			tg, tr, tb = fit(m, yb, mask, allr, qg, qr)
			f_in, fpr_in = score(m, yb, mask, allr, tg, tr)
			f_b, fpr_b = score(m, yb, mask, allr, tb, tb)
			rng = np.random.default_rng(ef); d = []; dfpr = []
			for _ in range(50):
				a = np.zeros(len(yb), bool); a[rng.permutation(len(yb))[: len(yb) // 2]] = True
				tg_a, tr_a, tb_a = fit(m, yb, mask, a, qg, qr)
				fa, pa = score(m, yb, mask, ~a, tg_a, tr_a); fb, pb = score(m, yb, mask, ~a, tb_a, tb_a)
				d.append(fa - fb); dfpr.append(pa - pb)
			d = np.array(d)
			inT = (mask & (yb == 0))
			print(f"  {name:<10} G{ef}: in-sample F1 {f_in:.3f} (base {f_b:.3f}, d {f_in - f_b:+.3f}) FPR {fpr_in:.3f}"
				f" (base {fpr_b:.3f}); in-stratum normal flagged {int((inT & (m >= tr)).sum())} vs {int((inT & (m >= tb)).sum())}"
				f" | honest dF1 {d.mean():+.3f} ({(d > 0).mean() * 100:.0f}% >0) dFPR {np.mean(dfpr):+.4f}", flush=True)


if __name__ == "__main__":
	main()
