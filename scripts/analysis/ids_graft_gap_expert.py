"""IDS graft gap, lever probe E (VAL only): a stratum EXPERT instead of in-cluster graft neurons.

The graft puts focused neurons inside the global clusters, where ~400 E neurons still vote on every T row. Probe: a
separate ordinary BINARY-vote WNN (same memory mode, write rule, theta and sample rate as E) trained in Rust ONLY on the
TRAIN rows of stratum R (all categories, binary label), scored on the VAL rows of R. Routing is by the deterministic
strata rule (TTL columns). Final decision: G on rows outside R, the expert on R, each with its own threshold.

Readout: in-R AUC (expert vs G vs RF raw), and VAL macro F1 with the two thresholds chosen (i) on all VAL (in-sample)
and (ii) split-half honest (50 splits) against G's single-threshold base, exactly as ids_graft_gap_tau.py.
Expert genomes: 2 clusters x N neurons x W bits drawn uniformly (seeded) from R's full-TRAIN rfgain80 pool, or from all
encoded bits (`all`). Nothing is searched; 3 draws per configuration.

	cd /Users/lacg/wnn && PYTHONPATH=src:scripts/analysis:scripts nice -n 10 wnn/bin/python scripts/analysis/ids_graft_gap_expert.py
"""
import dataclasses
import json

import numpy as np

import ids_graft_gap_common as C
import ids57_abi_equivalence as H
from ids_graft_gap_decomp import regions, val_frame
from ids_graft_gap_tau import fit, grids, score

CONFIGS = [("pool", 250, 16), ("pool", 250, 32), ("pool", 250, 64), ("all", 250, 32), ("pool", 100, 24)]
DRAWS = (0, 1, 2)


def auc(m, y):
	from sklearn.metrics import roc_auc_score
	return roc_auc_score(y, m) * 100


def expert_dataset(dataset, tr_rows, va_rows):
	Xv = dataset.X_val.as_packed_uint8()[va_rows].copy()
	from wnn.ids.encoded_array import InMemoryEncoded
	Xv = InMemoryEncoded(Xv, total_bits=dataset.X_val.total_bits)
	yb, ym = np.asarray(dataset.y_train_binary), np.asarray(dataset.y_train_multi)
	vb, vm = np.asarray(dataset.y_val_binary)[va_rows], np.asarray(dataset.y_val_multi)[va_rows]
	return dataclasses.replace(dataset, X_train=C.subset(dataset.X_train, tr_rows), y_train_binary=yb[tr_rows].copy(),
		y_train_multi=ym[tr_rows].copy(), X_test=Xv, y_test_binary=vb.copy(), y_test_multi=vm.copy(), X_val=Xv,
		y_val_binary=vb.copy(), y_val_multi=vm.copy(), train_columns=None)


def genome(source, n, w, seed):
	from wnn.ram.strategies.connectivity.adaptive_cluster import ClusterGenome
	rng = np.random.default_rng([seed, n, w, 0xE7])
	conns = [int(x) for _ in range(2 * n) for x in rng.choice(source, w, replace=False)]
	return ClusterGenome(bits_per_neuron=[w] * 2 * n, neurons_per_cluster=[n, n], connections=conns)


def main():
	log = C.log_jsonl("expert")
	fac = C.factory()
	dataset = C.load_dataset(fac)
	va, yb, _ = val_frame()
	REG = regions(va)
	z = np.load(f"{C.OUT}/val_margins.npz")
	from wnn.ids.graft_strata_map import GraftStrataMap
	from wnn.ids.separating_bit_selector import SeparatingBitSelector
	smap = GraftStrataMap.load("strata_v1", "unsw-nb15")
	sel = SeparatingBitSelector(smap, dataset)
	pools = sel.pools(np.arange(len(dataset.y_train_binary)))
	st, cs = np.asarray(dataset.train_columns["sttl"]), np.asarray(dataset.train_columns["ct_state_ttl"])
	s = C.settings(7591)
	rf = {sd: np.round(np.load(f"{C.I77}/pv_rf_raw_{sd}.npy").astype(np.float64), 6) for _, _, sd in C.PAIRS}
	for k, (name, rule) in enumerate((("T (254,2)", (254, 2)), ("S (254,1)", (254, 1)))):
		mask = REG[name]
		tr_rows = np.flatnonzero((st == rule[0]) & (cs == rule[1]))
		va_rows = np.flatnonzero(mask)
		ev = C.report_evaluator(fac, expert_dataset(dataset, tr_rows, va_rows), s)
		yR = yb[mask]
		pool = np.fromiter(sorted(pools[1 if name.startswith("T") else 0]), dtype=np.int64)
		print(f"\n=== {name}: expert on {len(tr_rows):,} TRAIN rows, read on {len(va_rows):,} VAL rows; "
			f"in-{name[0]} AUC: G " + " / ".join(f"{auc(z[f'G_{ef}'][mask], yR):.1f}" for ef, _, _ in C.PAIRS)
			+ "  RF raw " + " / ".join(f"{auc(rf[sd][mask], yR):.1f}" for _, _, sd in C.PAIRS), flush=True)
		for src, n, w in CONFIGS:
			source = pool if src == "pool" else np.arange(dataset.X_train.total_bits)
			for d in DRAWS:
				mx = C.margins(ev, genome(source, n, w, 1000 + d))
				a = auc(mx, yR)
				for ef, _, _ in C.PAIRS:
					m = z[f"G_{ef}"].astype(np.float64).copy(); m[mask] = mx
					qg, qr = grids(m, mask)
					allr = np.ones(len(yb), bool)
					tg, tr, _ = fit(m, yb, mask, allr, qg, qr)
					f_in, fpr_in = score(m, yb, mask, allr, tg, tr)
					g = z[f"G_{ef}"].astype(np.float64); tb = C.f1_opt_tau(g, yb); f_b, fpr_b = C.macro_f1(g >= tb, yb)
					rng = np.random.default_rng(ef + d); dd = []; dfp = []
					for _ in range(30):
						h = np.zeros(len(yb), bool); h[rng.permutation(len(yb))[: len(yb) // 2]] = True
						tg_a, tr_a, _ = fit(m, yb, mask, h, qg, qr)
						tb_a = C.f1_opt_tau(g[h], yb[h])
						fa, pa = score(m, yb, mask, ~h, tg_a, tr_a); fb, pb = C.macro_f1(g[~h] >= tb_a, yb[~h])
						dd.append(fa - fb); dfp.append(pa - pb)
					log(stratum=name[0], src=src, n=n, w=w, draw=d, flow=ef, auc_R=a, f1_in=f_in, fpr_in=fpr_in,
						d_in=f_in - f_b, d_honest=float(np.mean(dd)), pos_share=float(np.mean(np.array(dd) > 0)),
						dfpr_honest=float(np.mean(dfp)))
		del ev


if __name__ == "__main__":
	main()
