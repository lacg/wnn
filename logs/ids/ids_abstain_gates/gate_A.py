"""Arm A (VAL only): abstaining sparse bank, QUAD_WEIGHTED cells (OI nudge, same TRAIN rows, rate .25), read with
ids_coverage_aware=True so a never-written address reads cell 0 (weight 0 = abstain) and a written one its QUAD weight
(verified in probe: only misses change). A1 combine: score_c = mean(kept E neurons, Rust retrain of the cut genome)
+ sum(bank weights in c) / n_c(kept)  (one ordinary neuron's weight, no renormalisation). EQUAL CELLS: E neurons dropped
per cluster until the removed stored cells >= the bank's stored cells in that cluster; drop rules: 'rand' (seeded) and
'impact' (lowest in-sample TRAIN discrimination P(TRUE|own) - P(TRUE|other), TRAIN rows only). Also 'add' (+bank, E
intact, more cells) and 'cut' (E cut alone) as references. Bases: E 7591-7593 and random 2x250x80 draws 1000-1004."""
from common import *
D = Data(); L = Log("gate_A")
ev = D.evaluator()
evq = D.evaluator(memory_mode="QUAD_WEIGHTED", ids_write_rule=None, ids_vote_share=None, ids_coverage_aware=True)
WS = (128, 160, 256); KS = (8, 16, 32)
trn = np.asarray(D.dataset.y_train_binary); rng0 = np.random.default_rng(99)
TR_ROWS = np.sort(np.r_[np.flatnonzero(trn == 1), rng0.choice(np.flatnonzero(trn == 0), 150000, replace=False)])
ytr = trn[TR_ROWS]
which = sys.argv[1:] or ["E", "rand"]
bases = ([(f"E{f}", e_genome(f)) for f in E_FLOWS] if "E" in which else []) + ([(f"r{s}", rand_genome(s)) for s in RAND_SEEDS] if "rand" in which else [])
for bname, g in bases:
	npc = list(g.neurons_per_cluster); W0 = g.bits_per_neuron[0]; C = np.asarray(g.connections).reshape(-1, W0)
	starts = [0, npc[0]]
	ex = ev.export_neuron_outputs(g, partition="val", packed=True); sc = np.asarray(ex.scores); m0 = sc[:, 1] - sc[:, 0]
	idx, keys, fp = unit_cells(ev, g); ncell = keys[idx]; Ecells = int(fp.physical_cells)
	L(base=bname, variant="base", cells=Ecells, npc=npc, **readout(D, m0))
	extr = ev.export_neuron_outputs(g, partition="train", rows=[int(r) for r in TR_ROWS])
	cells_tr = extr.unpacked_cells() == 1
	imp = np.empty(sum(npc))
	for c in (0, 1):
		sl = slice(starts[c], starts[c] + npc[c])
		imp[sl] = cells_tr[ytr == c][:, sl].mean(0) - cells_tr[ytr != c][:, sl].mean(0)
	del extr, cells_tr
	for Wb in WS:
		for k in KS:
			rng = np.random.default_rng([int(bname[1:]), Wb, k])
			bank = genome((k, k), Wb, rng.integers(0, T, 2 * k * Wb))
			exb = evq.export_neuron_outputs(bank, partition="val"); Wt = weights_of(exb); check_scores(exb, Wt)
			bsum = np.c_[Wt[:, :k].sum(1), Wt[:, k:].sum(1)].astype(np.float64)
			bidx, bkeys, bfp = unit_cells(evq, bank); bcl = [int(bkeys[bidx[:k]].sum()), int(bkeys[bidx[k:]].sum())]
			miss = float((exb.unpacked_cells() == 0).mean())
			common_kw = dict(base=bname, W=Wb, k=k, bank_cells=int(bfp.physical_cells), bank_keys_per_neuron=float(bkeys.mean()), bank_zero_read=miss)
			madd = (sc[:, 1] + bsum[:, 1] / npc[1]) - (sc[:, 0] + bsum[:, 0] / npc[0])
			L(variant="add", cells=Ecells + int(bfp.physical_cells), **common_kw, **readout(D, madd))
			for rule in ("rand", "impact"):
				keep = []
				for c in (0, 1):
					ids = np.arange(starts[c], starts[c] + npc[c])
					order = np.random.default_rng(7 + c).permutation(ids) if rule == "rand" else ids[np.argsort(imp[ids], kind="stable")]
					cum = np.cumsum(ncell[order]); ndrop = int(np.searchsorted(cum, bcl[c]) + 1)
					keep.append(np.sort(order[ndrop:]))
				kn = [len(keep[0]), len(keep[1])]
				gcut = genome(kn, W0, C[np.r_[keep[0], keep[1]]])
				exc = ev.export_neuron_outputs(gcut, partition="val", packed=True); scc = np.asarray(exc.scores)
				cidx, ckeys, cfp = unit_cells(ev, gcut)
				mcut = scc[:, 1] - scc[:, 0]
				m = (scc[:, 1] + bsum[:, 1] / kn[1]) - (scc[:, 0] + bsum[:, 0] / kn[0])
				L(variant=f"cut_{rule}", cells=int(cfp.physical_cells), kept=kn, **common_kw, **readout(D, mcut))
				L(variant=f"eq_{rule}", cells=int(cfp.physical_cells) + int(bfp.physical_cells), kept=kn, **common_kw, **readout(D, m))
				np.save(f"{OUT}/m_A_{bname}_W{Wb}_k{k}_{rule}.npy", m.astype(np.float32))
			np.save(f"{OUT}/m_A_{bname}_W{Wb}_k{k}_add.npy", madd.astype(np.float32))
			gc.collect()
	np.save(f"{OUT}/m_base_{bname}.npy", m0.astype(np.float32))
