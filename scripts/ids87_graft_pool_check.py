"""IDS-87 pre-TEST check P (READ-ONLY, CPU, TRAIN only): can the frozen IDS-86 graft run on unswt?

For each host (7600-7602) with the IDS-87 G params:
- loads the dataset exactly as the flow would (split, 16-bit cut-E encoder, dedupe on, retained
  strata columns) and prints the encoder's per-feature bit budget, the anchor bits and the
  stratum sizes on TRAIN;
- fits the rfgain80_v1 separating pools on FULL TRAIN (the refit pools) and prints size + hash
  (the IDS-87 pins: computed here, logged, then frozen in the prereg);
- prints the widest focused neuron the pool supports (W_max = |pool ∪ anchors|: the 2 drawn anchors
  plus every other source bit) against the frozen widths 80..160;
- loads the source GA winners read-only (GraftSourceLoader over a mode=ro sqlite shim) and prints
  per-cluster neuron counts and widths against the largest Σq.
No Rust cache, no GPU, no K-fold scoring, VAL and TEST never touched. Per-fold pools need the Rust
fold partition and are not computed here (they are subsets of TRAIN: same order of size).

	python scripts/ids87_graft_pool_check.py [--flows 7600 7601 7602]
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids86_graft_dry_run import CHECKPOINTS, DB_URI, ReadOnlyDashboard  # noqa: E402
from ids86_queue_graft_flows import ARMS, GRAFT_COMMON  # noqa: E402


def params_for(flow: int) -> dict:
	cfg = ReadOnlyDashboard(DB_URI).get_flow(flow)["config"]["params"]
	return {**cfg, **GRAFT_COMMON, **ARMS["G"], "ids_graft_source_flow": flow}


def dataset_report(params: dict):
	from wnn.ids.graft_strata_map import GraftStrataMap
	from wnn.ids.separating_bit_selector import SeparatingBitSelector
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	s = IdsEvaluatorSettings.from_params(params)
	ds = IdsEvaluatorFactory(log=print).load(s)
	ranges = ds.encoder.feature_bit_ranges()
	print("encoder bits per feature:", {f: b - a for f, (a, b) in ranges.items()}, "total", ds.X_train.total_bits)
	smap = GraftStrataMap.load(s.graft.strata_map, s.dataset_name, s.graft.strata)
	anchors = smap.anchor_bits(ds.encoder)
	print(f"anchor bits ({smap.anchor_features}): {len(anchors)}")
	for k, st in enumerate(smap.strata):
		member = smap.member_mask(ds, k)
		pos, neg = smap.label_masks(ds, k)
		print(f"stratum {st.name}: TRAIN rows {int(member.sum())}, Fuzzers {int((member & pos).sum())}, benign {int((member & neg).sum())}")
	sel = SeparatingBitSelector(smap, ds)
	pools = sel.pools(np.arange(len(ds.y_train_binary)))
	widths = params["ids_graft_widths"]
	for k, (st, pool) in enumerate(zip(smap.strata, pools)):
		source = np.union1d(np.fromiter(sorted(pool), dtype=np.int64), np.asarray(anchors))
		w_max = len(source)  # 2 drawn anchors + every other source bit
		print(f"pool {st.name}: {len(pool)} separating bits + {len(anchors)} anchor bits = {len(source)} source bits, "
			f"hash {SeparatingBitSelector.pool_hash(set(pool) | set(anchors))}; widest feasible focused W = {w_max}; "
			f"frozen widths {widths[k]} -> infeasible {[w for w in widths[k] if w > w_max]}")
	return pools


def source_report(flow: int, params: dict) -> None:
	from wnn.ram.experiments.graft_source_loader import GraftSourceLoader
	from wnn.ram.genome_hash import genome_hash
	src = GraftSourceLoader(ReadOnlyDashboard(DB_URI), CHECKPOINTS, print).load(flow, params)
	by_hash = {genome_hash(g): g for g in src.population}
	max_q = sum(max(q) for q in params["ids_graft_qs"]) + params["ids_graft_fine_step"] * params["ids_graft_fine_radius"]
	for gtype, h in sorted(src.paired_hashes.items()):
		g = by_hash.get(h)
		if g is None:
			print(f"  {gtype} {h}: not in the final population (re-derived by the graft phase)")
			continue
		off = g.cluster_neuron_offsets
		per = [(off[c + 1] - off[c], min(g.bits_per_neuron[off[c]:off[c + 1]]), max(g.bits_per_neuron[off[c]:off[c + 1]]))
			for c in range(g.num_clusters)]
		print(f"  {gtype} {h}: clusters (neurons, min b, max b) {per}; largest Σq {max_q} -> "
			f"{'OK' if all(n > max_q for n, _, _ in per) else 'REFUSED (Σq >= neurons)'}")


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--flows", type=int, nargs="+", default=[7600, 7601, 7602])
	a = ap.parse_args()
	for flow in a.flows:
		print(f"\n=== IDS-87 pool check, host {flow} (TRAIN only) ===")
		params = params_for(flow)
		source_report(flow, params)
		dataset_report(params)


if __name__ == "__main__":
	main()
