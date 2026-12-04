"""Probe (VAL only): (1) baseline reproduces E 95.681/0.255; (2) mean of exported per-neuron weights == Rust score;
(3) dropping neurons = subsetting cells (identity-keyed sampling) checked against a Rust retrain of a cut genome;
(4) QUAD + ids_coverage_aware: miss reads cell 0 (weight 0) = abstain; (5) suppress_negatives / flip_labels give
own-visit cells with the SAME per-neuron sample (consistency checks)."""
from common import *
D = Data(); L = Log("probe")
ev = D.evaluator()
res = []
for f in E_FLOWS:
	g = e_genome(f); ex = ev.export_neuron_outputs(g, partition="val"); W = weights_of(ex); check_scores(ex, W)
	sc = np.asarray(ex.scores); r = readout(D, sc[:, 1] - sc[:, 0]); res.append(r)
	idx, keys, fp = unit_cells(ev, g)
	L(check="baseline", flow=f, npc=g.neurons_per_cluster, bits=sorted(set(g.bits_per_neuron)), weights=ex.cell_weights,
		cells_phys=int(fp.physical_cells), cells_log=int(fp.logical_cells), keys_sum=int(keys[np.unique(idx)].sum()),
		keys_mean=float(keys.mean()), units=len(keys), **r)
print("BASELINE mean f1", np.mean([r["f1"] for r in res]), "fpr", np.mean([r["fpr"] for r in res]), flush=True)
# (3) cut genome retrain vs subset
g = e_genome(7591); n0, n1 = g.neurons_per_cluster; C = np.asarray(g.connections).reshape(-1, 80)
rng = np.random.default_rng(1); k0 = np.sort(rng.choice(n0, 100, replace=False)); k1 = np.sort(rng.choice(n1, 100, replace=False)) + n0
ex = ev.export_neuron_outputs(g, partition="val"); W = weights_of(ex)
sub = np.c_[W[:, k0].mean(1), W[:, k1].mean(1)]
gc_ = genome((100, 100), 80, C[np.r_[k0, k1]]); ex2 = ev.export_neuron_outputs(gc_, partition="val")
L(check="subset_vs_retrain", maxdiff=float(np.abs(sub - np.asarray(ex2.scores)).max()))
# (4) QUAD coverage-aware bank
evq = D.evaluator(memory_mode="QUAD_WEIGHTED", ids_write_rule=None, ids_vote_share=None, ids_coverage_aware=True)
bank = genome((8, 8), 160, np.random.default_rng(5).integers(0, T, 16 * 160))
exq = evq.export_neuron_outputs(bank, partition="val"); cq = exq.unpacked_cells(); Wq = weights_of(exq); check_scores(exq, Wq)
idx, keys, fp = unit_cells(evq, bank)
L(check="quad_cov", weights=exq.cell_weights, codes={int(c): int((cq == c).sum()) for c in np.unique(cq)}, keys_mean=float(keys.mean()),
	cells=int(fp.physical_cells))
evq0 = D.evaluator(memory_mode="QUAD_WEIGHTED", ids_write_rule=None, ids_vote_share=None)
exq0 = evq0.export_neuron_outputs(bank, partition="val"); cq0 = exq0.unpacked_cells()
# a hit must read the same cell with and without coverage-aware; only misses (code 0 under cov) may differ
L(check="quad_cov_vs_plain", weights_plain=exq0.cell_weights, codes_plain={int(c): int((cq0 == c).sum()) for c in np.unique(cq0)},
	diff_where_cov_nonzero=int(((cq != cq0) & (cq != 0)).sum()), cov0_plain_codes={int(c): int(((cq == 0) & (cq0 == c)).sum()) for c in np.unique(cq0)})
# (5) own-visit cells: suppress negatives, orig and flipped, on E7591 (BINARY vote .02)
evs = D.evaluator(ids_suppress_negatives=True); evf = D.evaluator(ids_suppress_negatives=True, flip_labels=True)
evp5 = D.evaluator(ids_vote_share=0.5); evf5 = D.evaluator(ids_vote_share=0.5, flip_labels=True)
c_prod = ev.export_neuron_outputs(g, partition="val").unpacked_cells() == 1
c_sa = evs.export_neuron_outputs(g, partition="val").unpacked_cells() == 1
c_sb = evf.export_neuron_outputs(g, partition="val").unpacked_cells() == 1
c_p5 = evp5.export_neuron_outputs(g, partition="val").unpacked_cells() == 1
c_f5 = evf5.export_neuron_outputs(g, partition="val").unpacked_cells() == 1
L(check="own_visit", prod_true=float(c_prod.mean()), own_true=float(c_sa.mean()), other_true=float(c_sb.mean()),
	prod_not_subset_own=int((c_prod & ~c_sa).sum()), p5_and_f5=int((c_p5 & c_f5).sum()),
	pure_own_but_prod_false=int((c_sa & ~c_sb & ~c_prod).sum()), pure_other_but_prod_true=int((c_sb & ~c_sa & c_prod).sum()),
	p5_true_not_own=int((c_p5 & ~c_sa).sum()), f5_true_not_other=int((c_f5 & ~c_sb).sum()), both=float((c_sa & c_sb).mean()),
	prod_true_contested=float((c_prod & c_sa & c_sb).sum() / max(c_prod.sum(), 1)))
