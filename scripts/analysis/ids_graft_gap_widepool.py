"""IDS graft gap, lever probe G (VAL only): a WIDER separating-bit pool (7 features per stratum instead of the k=3
greedy sets), since RF's in-stratum paths use 7-9 distinct features (IDS-85/86) and the 219-bit pool makes wide focused
neurons converge (Jaccard .41 at 128b). Same production FocusedGraft, same pick, same seeds as ids_graft_gap_reach.py;
paired against the same-draw G pick.

	cd /Users/lacg/wnn && PYTHONPATH=src:scripts/analysis:scripts nice -n 10 wnn/bin/python scripts/analysis/ids_graft_gap_widepool.py
"""
from pathlib import Path

import numpy as np

import ids_graft_gap_common as C
import ids57_abi_equivalence as H
from ids_graft_gap_reach import SEEDS, grafter, strata_map

S7 = (("sbytes", "Spkts", "ct_srv_dst", "smeansz", "dmeansz", "ct_src_dport_ltm", "dur"),)
T7 = (("sbytes", "smeansz", "ct_srv_dst", "ct_src_dport_ltm", "proto", "Spkts", "dur"),)


def wide_map():
	from wnn.ids.graft_strata_map import GraftStrataMap, GraftStratum
	base = GraftStrataMap.load("strata_v1", "unsw-nb15")
	S, T = base.strata
	return GraftStrataMap("probe_wide7", "unsw-nb15", base.anchor_features,
		(GraftStratum("S", S.rule, S.positive, S.negative, S7), GraftStratum("T", T.rule, T.positive, T.negative, T7)), Path("probe"))


def capped(m, yb, bound):
	"""Best macro F1 over thresholds whose VAL FPR <= bound (%)."""
	P = int((yb == 1).sum()); N = int((yb == 0).sum())
	o = np.argsort(-m, kind="stable"); ms = m[o]; ys = yb[o]
	tp = np.cumsum(ys == 1); fp = np.cumsum(ys == 0); last = np.r_[ms[1:] != ms[:-1], True]
	tp, fp = tp[last], fp[last]; fn = P - tp; tn = N - fp
	f1 = (2 * tp / np.maximum(2 * tp + fp + fn, 1) + 2 * tn / np.maximum(2 * tn + fn + fp, 1)) / 2 * 100
	ok = fp / N * 100 <= bound
	i = int(np.argmax(np.where(ok, f1, -1)))
	return float(f1[i]), float(fp[i] / N * 100)


def main():
	from wnn.ram.strategies.connectivity.graft_candidate import GraftCandidate
	log = C.log_records("widepool")
	fac = C.factory()
	dataset = C.load_dataset(fac)
	vd = H.val_as_report(dataset)
	yb = np.asarray(dataset.y_val_binary)
	picks = np.load(f"{C.OUT}/val_margins.npz")
	maps = {"base": strata_map(None), "wide7": wide_map()}
	pools = {k: grafter(dataset, m, 0)[1].pools(np.arange(len(dataset.y_train_binary))) for k, m in maps.items()}
	print({k: [len(p) for p in v] for k, v in pools.items()}, flush=True)
	for eflow, gflow, seed in C.PAIRS:
		_, E = C.final_genome(eflow, "ga_neurons")
		pk = picks[f"pick_{eflow}"]
		ws, wt, qs, qt = (int(x) for x in pk)
		ev = C.report_evaluator(fac, vd, C.settings(eflow))
		for dseed in SEEDS:
			for k in maps:
				graft = grafter(dataset, maps[k], seed + dseed)[0]
				for w in sorted({ws, 160}):
					cand = GraftCandidate.of((w, wt or 80), (qs, qt))
					m = C.margins(ev, graft.graft(E, cand, pools[k]))
					f1, fpr = C.macro_f1(m >= C.f1_opt_tau(m, yb), yb)
					fc, pc = capped(m, yb, 0.288)
					from ids_graft_gap_decomp import rec_at
					log(flow=eflow, seed_off=dseed, pool=k, cand=cand.label(("S", "T")), f1=f1, fpr=fpr, f1_cap288=fc, fpr_cap288=pc,
						rec_at_025=rec_at(m, yb, 0.25))
		del ev


if __name__ == "__main__":
	main()
