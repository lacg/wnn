"""IDS-104: what the GW neurons read, and which errors they repair.

read   : feature counts of the neurons GW adds to E (stored genomes, best_f1).
repair : E and GW trained on 4 of the 5 TRAIN folds, scored on the fifth (out of fold), errors by pocket and type.

	PYTHONPATH=src nice -n 15 <python> scripts/analysis/ids104_gw_role.py read|repair [folds]
"""
import sqlite3
import sys

import numpy as np

import ids104_common as C
import ids57_abi_equivalence as H
from ids_graft_gap_common import f1_opt_tau, macro_f1


def final_genome(db, flow, phase):
	gh = db.execute("select t.genome_hash from test_summaries t join experiments e on e.id=t.experiment_id where t.flow_id=? "
		"and e.phase_type=? and t.test_point='final' and t.genome_type='best_f1'", (flow, phase)).fetchone()[0]
	return H.stored_genome(db, gh)


def neurons(g):
	off, coff = g.cluster_neuron_offsets, g.connection_offsets
	return [(c, tuple(g.connections[coff[i]:coff[i + 1]])) for c in range(g.num_clusters) for i in range(off[c], off[c + 1])]


def added(E, G):
	host = set(neurons(E))
	return [n for n in neurons(G) if n not in host]


def pick_of(E, G):
	"""The graft's (W, q) per stratum cannot be read from the genome; it is in the flow's provenance. Here: widths seen."""
	widths = [len(c) for k, c in added(E, G) if k == 0]
	return {w: widths.count(w) for w in sorted(set(widths))}


def read(dataset, db):
	ranges = dataset.encoder.feature_bit_ranges()
	name = np.empty(dataset.X_train.total_bits, dtype=object)
	for f, (a, b) in ranges.items():
		name[a:b] = f
	for ef, gf in C.GW_PAIRS:
		E, G = final_genome(db, ef, "ga_neurons"), final_genome(db, gf, "graft")
		for tag, ns in (("E", neurons(E)), ("GW added", added(E, G))):
			k = np.concatenate([name[list(c)] for _, c in ns])
			per = {f: round(float((k == f).sum() / len(ns)), 1) for f in ranges}
			print(gf, tag, len(ns), pick_of(E, G) if tag != "E" else "", dict(sorted(per.items(), key=lambda kv: -kv[1])[:12]), flush=True)


def repair(dataset, s, fac, db, folds):
	import ids_graft_gap_common as L
	yb, ym, reg = np.asarray(dataset.y_train_binary), np.asarray(dataset.y_train_multi), C.regions(dataset)
	opt = fac._optimizer(dataset, s)
	F = [opt.train_fold_rows(k) for k in range(5)]
	names = list(dataset.category_names)
	for ef, gf in C.GW_PAIRS:
		E, G = final_genome(db, ef, "ga_neurons"), final_genome(db, gf, "graft")
		for k in folds:
			hold = np.sort(F[k]); train = np.sort(np.concatenate([F[j] for j in range(5) if j != k]))
			ev = L.report_evaluator(fac, L.fold_dataset(dataset, train, hold), s)
			y = yb[hold]; P = {}
			for t, g in (("E", E), ("GW", G)):
				m = L.margins(ev, g); P[t] = m >= f1_opt_tau(m, y)
			del ev
			print(ef, "fold", k, "F1/FPR E", macro_f1(P["E"], y), "GW", macro_f1(P["GW"], y), flush=True)
			for r, mask in reg.items():
				mk = mask[hold]
				miss = {names[c]: tuple(int((mk & (ym[hold] == c) & ~P[t]).sum()) for t in P) for c in range(1, 10)}
				print("   ", r, "missed attacks E->GW", {n: v for n, v in miss.items() if max(v) > 3},
					"false alarms", tuple(int((mk & (y == 0) & P[t]).sum()) for t in P), flush=True)


def main():
	fac, s, d = C.load("legacy")
	db = sqlite3.connect(H.DB_URI, uri=True)
	read(d, db) if sys.argv[1] == "read" else repair(d, s, fac, db, [int(x) for x in sys.argv[2:]] or [0])


if __name__ == "__main__":
	main()
