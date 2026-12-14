"""IDS-97 part B: ranked post-hoc pruning of a host genome (READ-ONLY, offline, no flow).

Each logical neuron is ranked by its VAL separation (Rust export_neuron_outputs on the VAL
partition, the tuning partition: P(TRUE | own class) - P(TRUE | other class), counting only);
the top-k per cluster are kept, connections intact. The pruned genome is then judged on the
5-fold TRAIN CV (Rust; the ranking never touched the train folds) and, in-sample, on VAL.
TEST is not read.

	RAYON_NUM_THREADS=4 nice -n 15 python scripts/ids97_ranked_prune.py 7747 0.5 0.25 0.10 0.05
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ids57_abi_equivalence import apply_production_env  # noqa: E402
from ids97_gap_dump import genome_from_checkpoint, host  # noqa: E402
from ids97_lever_probe import probe  # noqa: E402


def separation(ev, g) -> np.ndarray:
	no = ev.export_neuron_outputs(g, partition="val", packed=True)
	cells, y = no.unpacked_cells() == 1, np.asarray(no.labels)
	sep, first = [], 0
	for c, n in enumerate(no.neurons_per_cluster):
		own, other = cells[y == c, first:first + n].mean(axis=0), cells[y != c, first:first + n].mean(axis=0)
		sep.append(own - other)
		first += n
	return sep


def keep_top(g, sep, frac: float):
	from wnn.ram.genome import ClusterGenome
	starts = np.concatenate([[0], np.cumsum(g.bits_per_neuron)])
	bits, conns, npc, first = [], [], [], 0
	for n, s in zip(g.neurons_per_cluster, sep):
		keep = np.sort(np.argsort(-s)[:max(1, int(round(frac * n)))]) + first
		for j in keep:
			bits.append(g.bits_per_neuron[j])
			conns += list(g.connections[starts[j]:starts[j + 1]])
		npc.append(len(keep))
		first += n
	return ClusterGenome(bits, npc, conns, g.threshold)


def main():
	flow_id, fracs = int(sys.argv[1]), [float(x) for x in sys.argv[2:]]
	name, params, seq, ghash, _ = host(flow_id)
	apply_production_env(params)
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	fac = IdsEvaluatorFactory(lambda m: None)
	s = IdsEvaluatorSettings.from_params(params)
	ds = fac.load(s)
	g = genome_from_checkpoint(name, seq, ghash)
	_opt, ev = fac.flat(ds, s)
	sep = separation(ev, g)
	del _opt, ev
	print(f"flow {flow_id} npc {list(g.neurons_per_cluster)}; VAL separation per cluster mean "
		f"{[round(float(x.mean()), 4) for x in sep]}")
	print("arm        | neurons | bits | cells | CV F1 % (mean+-SE) | CV FPR % (mean+-SE) | VAL AUC | VAL val_cal F1 / FPR (in-sample)")
	for frac in fracs:
		g2 = keep_top(g, sep, frac)
		r = probe(fac, ds, params, g2, {}, None)
		print(f"rank{int(100 * frac):>3}pc  | {r['neurons']:>7} | {r['bits']:>4} | {r['cells']:>9} | {r['cv_f1']:.3f} +- "
			f"{r['cv_f1_se']:.3f} | {r['cv_fpr']:.3f} +- {r['cv_fpr_se']:.3f} | {r['val_auc']:.5f} | "
			f"{r['val_f1']:.3f} / {r['val_fpr']:.3f}", flush=True)


if __name__ == "__main__":
	main()
