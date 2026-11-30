"""Consistency check: is a mixed-width genome (E 80b + k wide neurons, BINARY) scored as the neuron-weighted mix of its parts?
score_c(combined) should equal (n_c * score_c(E alone) + k * score_c(wide alone)) / (n_c + k). VAL only."""
import sys, json, sqlite3
sys.path.insert(0, "/Users/lacg/wnn/scripts"); sys.path.insert(0, "/Users/lacg/wnn/logs/ids/ids_e_gap")
import numpy as np
import ids57_abi_equivalence as H
from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
from wnn.ram.strategies.connectivity.adaptive_cluster import ClusterGenome
db = sqlite3.connect(H.DB_URI, uri=True); base = H.flow_params(db, 7591)
factory = IdsEvaluatorFactory(log=lambda m: None); H.apply_production_env(base); s = H.settings_for(base)
dataset = factory.load(s); val = H.val_as_report(dataset); opt, ev = factory.flat(val, s)
gh = db.execute("select t.genome_hash from test_summaries t join experiments e on e.id=t.experiment_id where t.flow_id=7591 and e.phase_type='ga_neurons' and t.test_point='final' and t.genome_type='best_f1'").fetchone()[0]
g0 = H.stored_genome(db, gh); T = 1104
for k, width in ((8, 1104), (8, 160), (8, 80)):
	rng = np.random.default_rng(5)
	wide = [rng.permutation(T) if width == T else rng.integers(0, T, width) for _ in range(2 * k)]
	gw = ClusterGenome(bits_per_neuron=[width] * 2 * k, neurons_per_cluster=[k, k], connections=[int(x) for c in wide for x in c])
	npc = list(g0.neurons_per_cluster); bpn = list(g0.bits_per_neuron); conns = list(g0.connections)
	nb, cn, pn, pc = [], [], 0, 0
	for ci, n in enumerate(npc):
		w = sum(bpn[pn:pn + n]); nb += bpn[pn:pn + n] + [width] * k; cn += conns[pc:pc + w] + [int(x) for c in wide[ci * k:(ci + 1) * k] for x in c]; pn += n; pc += w
	gc_ = ClusterGenome(bits_per_neuron=nb, neurons_per_cluster=[n + k for n in npc], connections=cn)
	sE = np.asarray(ev.export_neuron_outputs(g0, partition="val", packed=True).scores, dtype=np.float64)
	sW = np.asarray(ev.export_neuron_outputs(gw, partition="val", packed=True).scores, dtype=np.float64)
	sC = np.asarray(ev.export_neuron_outputs(gc_, partition="val", packed=True).scores, dtype=np.float64)
	exp = np.stack([(npc[c] * sE[:, c] + k * sW[:, c]) / (npc[c] + k) for c in range(2)], 1)
	print(json.dumps(dict(k=k, width=width, max_abs_diff=float(np.abs(sC - exp).max()), mean_abs_diff=float(np.abs(sC - exp).mean()),
		wide_alone_mean=sW.mean(0).round(4).tolist(), E_mean=sE.mean(0).round(4).tolist(), comb_mean=sC.mean(0).round(4).tolist())), flush=True)
