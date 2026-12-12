"""IDS graft gap, lever probe G on TRAIN-CV: the wide7 pool vs the strata_v1 pool at each genome's pick, through the
production per-fold-genome K-fold (Rust evaluate_per_fold_mean; per-fold rfgain80 pools fitted on the 4 training folds
only). This is the partition the in-flow graft selection reads, so it says whether the flow would see the gain.
Also a leave-one-feature-out over the 7 features (draw 0) to see which features carry it.

	cd /Users/lacg/wnn && PYTHONPATH=src:scripts/analysis:scripts nice -n 10 wnn/bin/python scripts/analysis/ids_graft_gap_widepool_cv.py
"""
from pathlib import Path

import numpy as np

import ids_graft_gap_common as C
from ids_graft_gap_reach import SEEDS, grafter, strata_map
from ids_graft_gap_widepool import S7, T7


def map_of(sets_s, sets_t, tag):
	from wnn.ids.graft_strata_map import GraftStrataMap, GraftStratum
	base = GraftStrataMap.load("strata_v1", "unsw-nb15")
	S, T = base.strata
	return GraftStrataMap(tag, "unsw-nb15", base.anchor_features,
		(GraftStratum("S", S.rule, S.positive, S.negative, sets_s), GraftStratum("T", T.rule, T.positive, T.negative, sets_t)), Path("probe"))


def main():
	from wnn.ram.strategies.connectivity.graft_candidate import GraftCandidate
	from wnn.ram.strategies.connectivity.graft_fold_genomes import GraftFoldGenomes
	log = C.log_records("widepool_cv")
	fac = C.factory()
	dataset = C.load_dataset(fac)
	picks = np.load(f"{C.OUT}/val_margins.npz")
	opt = fac._optimizer(dataset, C.settings(7591))
	folds = tuple(range(opt.k_folds))
	maps = {"base": strata_map(None), "wide7": map_of(S7, T7, "wide7")}
	for f in S7[0]:
		maps[f"wide7-{f}"] = map_of((tuple(x for x in S7[0] if x != f),), (tuple(x for x in T7[0] if x != f) or T7[0],), f"w7-{f}")
	fold_pools = {}
	for k, m in maps.items():
		_, sel = grafter(dataset, m, 0)
		fold_pools[k] = [sel.pools(opt.fold_training_rows(j)) for j in folds]
		print(k, "fold-0 pool sizes", [len(p) for p in fold_pools[k][0]], flush=True)
	for eflow, gflow, seed in C.PAIRS:
		_, E = C.final_genome(eflow, "ga_neurons")
		pk = picks[f"pick_{eflow}"]
		pick = GraftCandidate.of(tuple(pk[:2]), tuple(pk[2:]))
		for dseed in SEEDS:
			for k, m in maps.items():
				if k.startswith("wide7-") and dseed != 0:
					continue
				graft, _ = grafter(dataset, m, seed + dseed)
				cap = [min(len(fold_pools[k][j][s]) for j in folds) + 12 for s in (0, 1)]   # + anchors - 2 drawn
				c = GraftCandidate.of(tuple(min(w, cap[s]) for s, w in enumerate(pick.widths)), pick.qs)
				fg = GraftFoldGenomes(c, folds, tuple(graft.graft(E, c, fold_pools[k][j]) for j in folds))
				mean, per = opt.evaluate_per_fold_mean([fg])[0]
				log(flow=eflow, seed_off=dseed, pool=k, cand=c.label(("S", "T")), cv_f1=mean.f1 * 100, cv_fpr=mean.fpr * 100,
					per_fold=[round(p.f1 * 100, 3) for p in per])


if __name__ == "__main__":
	main()
