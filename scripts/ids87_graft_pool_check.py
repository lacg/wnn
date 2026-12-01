"""IDS-87 pre-TEST check P (READ-ONLY, CPU, TRAIN only): can the frozen IDS-86 graft run on unswt?

For each host (7600-7602) with the IDS-87 G params:
- loads the dataset exactly as the flow would (split, 16-bit cut-E encoder, dedupe on, retained
  strata columns) and prints the encoder's per-feature bit budget, the anchor bits and the
  stratum sizes on TRAIN;
- fits the rfgain80_v1 separating pools on FULL TRAIN (the refit pools) and prints size + hash
  (the IDS-87 pins: computed here, logged, then frozen in the prereg);
- uses the exact IDS-87 G body params (B1-a ladder included), and prints the widest focused neuron the pool supports (W_max = |pool ∪ anchors|: the 2 drawn anchors
  plus every other source bit) against the frozen widths 80..160;
- loads the source GA winners read-only (GraftSourceLoader over a mode=ro sqlite shim) and prints
  per-cluster neuron counts and how many coarse candidates stay feasible under B2-a (Σq < the smallest
  cluster); PASS = every reachable width fits its source, best_f1 loses no candidate, every source keeps
  at least one non-baseline candidate.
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
from ids87_queue_graft_flows import bodies  # noqa: E402  (the IDS-87 G bodies: host verbatim + graft + B1-a ladder)

FAILS: list = []


def params_for(flow: int) -> dict:
	"""The exact params of the IDS-87 G body for this host."""
	return next(b["config"]["params"] for b in bodies(["G"]) if b["config"]["params"]["ids_graft_source_flow"] == flow)


def reachable_widths(params: dict, k: int) -> list[int]:
	"""Every width stratum k can carry: its ladder, its coarse widths, and the fine pass's reach."""
	from wnn.ram.experiments.graft_settings import GraftSettings
	g = GraftSettings.from_params(params)
	ws = set(g.widths[k]) | set(g.coarse_widths[k])
	if g.search == "coarse_fine" and g.refine[k]:
		lo, hi = min(g.coarse_widths[k]), max(g.coarse_widths[k])
		ws |= {min(max(w + g.w_step * j, lo), hi) for w in g.coarse_widths[k] for j in range(-g.fine_radius, g.fine_radius + 1)}
	return sorted(ws)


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
		print(f"stratum {st.name}: TRAIN rows {int(member.sum())}, {st.positive} {int((member & pos).sum())}, benign {int((member & neg).sum())}")
	sel = SeparatingBitSelector(smap, ds)
	pools = sel.pools(np.arange(len(ds.y_train_binary)))
	for k, (st, pool) in enumerate(zip(smap.strata, pools)):
		widths = reachable_widths(params, k)
		source = np.union1d(np.fromiter(sorted(pool), dtype=np.int64), np.asarray(anchors))
		w_max = len(source)  # 2 drawn anchors + every other source bit
		print(f"pool {st.name}: {len(pool)} separating bits + {len(anchors)} anchor bits = {len(source)} source bits, "
			f"hash {SeparatingBitSelector.pool_hash(set(pool) | set(anchors))}; widest feasible focused W = {w_max}; "
			f"reachable widths {widths} -> infeasible {[w for w in widths if w > w_max]}")
		if any(w > w_max for w in widths):
			FAILS.append(f"stratum {st.name}: widths above the source ({w_max})")
	return pools


def source_report(flow: int, params: dict) -> None:
	from wnn.ram.experiments.graft_source_loader import GraftSourceLoader
	from wnn.ram.genome_hash import genome_hash
	src = GraftSourceLoader(ReadOnlyDashboard(DB_URI), CHECKPOINTS, print).load(flow, params)
	by_hash = {genome_hash(g): g for g in src.population}
	from wnn.ram.experiments.graft_settings import GraftSettings
	from wnn.ram.strategies.connectivity.graft_candidate import GraftCandidate
	g_s = GraftSettings.from_params(params)
	coarse = GraftCandidate.grid(g_s.coarse_widths, g_s.qs)
	max_q = sum(max(q) for q in params["ids_graft_qs"]) + params["ids_graft_fine_step"] * params["ids_graft_fine_radius"]
	for gtype, h in sorted(src.paired_hashes.items()):
		g = by_hash.get(h)
		if g is None:
			print(f"  {gtype} {h}: not in the final population (re-derived by the graft phase)")
			continue
		off = g.cluster_neuron_offsets
		per = [(off[c + 1] - off[c], min(g.bits_per_neuron[off[c]:off[c + 1]]), max(g.bits_per_neuron[off[c]:off[c + 1]]))
			for c in range(g.num_clusters)]
		limit = min(n for n, _, _ in per)
		feasible = [c for c in coarse if c.total_q < limit]
		print(f"  {gtype} {h}: clusters (neurons, min b, max b) {per}; largest Σq {max_q}; coarse candidates "
			f"feasible under B2-a {len(feasible)}/{len(coarse)}")
		if gtype == "best_f1" and len(feasible) != len(coarse):
			FAILS.append(f"{flow} best_f1: the reporting source loses candidates")
		if len(feasible) < 2:
			FAILS.append(f"{flow} {gtype}: only the baseline is feasible")


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--flows", type=int, nargs="+", default=[7600, 7601, 7602])
	a = ap.parse_args()
	for flow in a.flows:
		print(f"\n=== IDS-87 pool check, host {flow} (TRAIN only) ===")
		params = params_for(flow)
		source_report(flow, params)
		dataset_report(params)
	print("\nCHECK P: " + ("PASS" if not FAILS else "FAIL " + "; ".join(FAILS)))


if __name__ == "__main__":
	main()
