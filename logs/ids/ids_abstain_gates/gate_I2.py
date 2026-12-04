"""Arm I2 (VAL only): 50 neurons/cluster x 160b instead of 250 x 80b. 5 random draws (seeds 1000-1004), random
per-bit connections; trained by Rust (rate .25) under BINARY (vote .02, E's rule; miss reads FALSE), QUAD_WEIGHTED
(OI nudge; miss reads WEAK_FALSE .25) and QUAD + ids_coverage_aware (miss reads 0 = abstain, A's read).
Paired baseline: the random 2x250x80 draw of the same seed (BINARY vote .02). Also distinct addresses per neuron
(stored keys from export_trained) and the VAL miss rate (QUAD plain reads code 1 only on misses: probe.py)."""
from common import *
D = Data(); L = Log("gate_I2")
MODES = {"BINARY": dict(), "QUAD": dict(memory_mode="QUAD_WEIGHTED", ids_write_rule=None, ids_vote_share=None),
	"QUAD_abstain": dict(memory_mode="QUAD_WEIGHTED", ids_write_rule=None, ids_vote_share=None, ids_coverage_aware=True)}
for s in RAND_SEEDS:
	for gname, g in (("r250x80", rand_genome(s)), ("r50x160", rand_genome(s, 50, 160)), ("r100x160", rand_genome(s, 100, 160))):
		for mname, over in MODES.items():
			if gname == "r250x80" and mname == "QUAD_abstain": continue
			if gname == "r100x160" and mname != "QUAD_abstain": continue
			ev = D.evaluator(**over); ex = ev.export_neuron_outputs(g, partition="val", packed=True); sc = np.asarray(ex.scores)
			m = sc[:, 1] - sc[:, 0]; idx, keys, fp = unit_cells(ev, g)
			extra = {}
			if mname == "QUAD":
				cells = ex.unpacked_cells(); extra = dict(val_miss_rate=float((cells == 1).mean()),
					val_miss_rate_fuzS=float((cells[D.fuz & D.S] == 1).mean()), val_miss_rate_benign=float((cells[D.yb == 0] == 1).mean()))
			L(seed=s, genome=gname, mode=mname, cells=int(fp.physical_cells), keys_per_neuron=float(keys.mean()),
				keys_per_neuron_p90=float(np.percentile(keys, 90)), **extra, **readout(D, m))
			np.save(f"{OUT}/m_I2_{gname}_{mname}_s{s}.npy", m.astype(np.float32))
			gc.collect()
