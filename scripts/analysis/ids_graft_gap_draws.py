"""IDS graft gap, lever probe F: does TRAIN-CV rank the focused-neuron DRAWS the way VAL does?

The graft makes one draw per candidate. If the 5-fold TRAIN CV (the production per-fold-genome K-fold, per-fold
rfgain80 pools; Rust evaluate_per_fold_mean) orders several draws of the SAME pick like VAL does, a best-of-k-on-CV
draw search is an honest lever (no VAL in selection). Per tuning genome: the pick redrawn with graft seeds
flow seed + 1000 j, j = 0..K-1 (j = 0 is the production G). VAL read at the F1-optimal VAL tau (TEST never cached).

	cd /Users/lacg/wnn && PYTHONPATH=src:scripts/analysis:scripts nice -n 10 wnn/bin/python scripts/analysis/ids_graft_gap_draws.py
"""
import numpy as np

import ids_graft_gap_common as C
import ids57_abi_equivalence as H
from ids_graft_gap_reach import grafter, strata_map

K = 8


def main():
	from scipy.stats import spearmanr
	from wnn.ram.strategies.connectivity.graft_candidate import GraftCandidate
	from wnn.ram.strategies.connectivity.graft_fold_genomes import GraftFoldGenomes
	log = C.log_records("draws")
	fac = C.factory()
	dataset = C.load_dataset(fac)
	vd = H.val_as_report(dataset)
	yb = np.asarray(dataset.y_val_binary)
	picks = np.load(f"{C.OUT}/val_margins.npz")
	smap = strata_map(None)
	opt = fac._optimizer(dataset, C.settings(7591))
	folds = tuple(range(opt.k_folds))
	_, sel = grafter(dataset, smap, 0)
	fold_pools = [sel.pools(opt.fold_training_rows(k)) for k in folds]
	full = sel.pools(np.arange(len(dataset.y_train_binary)))
	summary = []
	for eflow, gflow, seed in C.PAIRS:
		_, E = C.final_genome(eflow, "ga_neurons")
		pk = picks[f"pick_{eflow}"]
		pick = GraftCandidate.of(tuple(pk[:2]), tuple(pk[2:]))
		ev = C.report_evaluator(fac, vd, C.settings(eflow))
		cv, val = [], []
		for j in range(K):
			graft, _ = grafter(dataset, smap, seed + 1000 * j)
			fg = GraftFoldGenomes(pick, folds, tuple(graft.graft(E, pick, fold_pools[k]) for k in folds))
			mean, per = opt.evaluate_per_fold_mean([fg])[0]
			m = C.margins(ev, graft.graft(E, pick, full))
			f1, fpr = C.macro_f1(m >= C.f1_opt_tau(m, yb), yb)
			cv.append(mean.f1 * 100); val.append(f1)
			log(flow=eflow, draw=j, cand=pick.label(smap.names), cv_f1=mean.f1 * 100, cv_fpr=mean.fpr * 100, val_f1=f1, val_fpr=fpr)
		cv, val = np.array(cv), np.array(val)
		rho = spearmanr(cv, val).correlation
		best = int(np.argmax(cv))
		summary.append((eflow, rho, val[best] - val[0], val.mean() - val[0], val.std(ddof=1), cv.std(ddof=1)))
		del ev
	print("\nflow  spearman(CV,VAL)  VAL(best-of-K by CV) - VAL(draw 0)  VAL(mean draw) - VAL(draw 0)  VAL draw-SD  CV draw-SD")
	for r in summary:
		print(f"{r[0]}  {r[1]:+.2f}  {r[2]:+.3f}  {r[3]:+.3f}  {r[4]:.3f}  {r[5]:.3f}")


if __name__ == "__main__":
	main()
