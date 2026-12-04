"""Arm C (VAL only): conflict abstention on E's own cells (BINARY, vote theta .02, rate .25 = production E).
Per (neuron, VAL row) contested flags come from Rust exports of the SAME genome with the same per-neuron sample:
  own-visit  : ids_suppress_negatives=True            -> cell TRUE iff >= 1 own-class TRAIN visit at that address
  other-visit: ids_suppress_negatives=True, flip_labels -> cell TRUE iff >= 1 other-class visit
  share > x  : ids_vote_share=x (orig and flip_labels)  -> TRUE iff own (other) share > x  (exact 1/100 grid)
(probe.py verified these masks are consistent: 0 violations). C: contested = written by BOTH classes -> read 0.
C2(x): contested = minority share > x (x = .10, .25). Read 0 = contributes 0, denominator stays n_c (as E).
Under BINARY, 0 == FALSE, so C turns contested TRUE cells off. 'renorm' = denominator = non-abstaining neurons
(diagnostic only, not the preregistered read)."""
from common import *
D = Data(); L = Log("gate_C")
ev = D.evaluator()
EV = {"own": D.evaluator(ids_suppress_negatives=True), "oth": D.evaluator(ids_suppress_negatives=True, flip_labels=True)}
for x in (0.1, 0.25):
	EV[f"a{x}"] = D.evaluator(ids_vote_share=x); EV[f"b{x}"] = D.evaluator(ids_vote_share=x, flip_labels=True)
for f in E_FLOWS:
	g = e_genome(f); ex = ev.export_neuron_outputs(g, partition="val"); W = weights_of(ex); check_scores(ex, W)
	prod = ex.unpacked_cells() == 1; sl = ex.cluster_slices()
	X = {k: e.export_neuron_outputs(g, partition="val").unpacked_cells() == 1 for k, e in EV.items()}
	sc = np.asarray(ex.scores); m0 = sc[:, 1] - sc[:, 0]
	idx, keys, fp = unit_cells(ev, g); cells = int(fp.physical_cells)
	L(flow=f, variant="base", cells=cells, **readout(D, m0)); np.save(f"{OUT}/m_base_E{f}.npy", m0.astype(np.float32))
	cont = {"C": X["own"] & X["oth"], "C2_0.1": X["a0.1"] & X["b0.1"], "C2_0.25": X["a0.25"] & X["b0.25"]}
	for name, ct in cont.items():
		cell = prod & ~ct
		m = cell[:, sl[1]].mean(1) - cell[:, sl[0]].mean(1)
		vote = ~ct
		mr = cell[:, sl[1]].sum(1) / np.maximum(vote[:, sl[1]].sum(1), 1) - cell[:, sl[0]].sum(1) / np.maximum(vote[:, sl[0]].sum(1), 1)
		stats = dict(contested_read=float(ct.mean()), prod_true_turned_off=float((prod & ct).sum() / prod.sum()),
			contested_read_fuzS_att=float(ct[D.fuz & D.S][:, sl[1]].mean()), contested_read_benign=float(ct[D.yb == 0].mean()))
		L(flow=f, variant=name, cells=cells, **stats, **readout(D, m)); np.save(f"{OUT}/m_C_E{f}_{name}.npy", m.astype(np.float32))
		L(flow=f, variant=name + "_renorm", cells=cells, **readout(D, mr)); np.save(f"{OUT}/m_C_E{f}_{name}_renorm.npy", mr.astype(np.float32))
	del X; gc.collect()
