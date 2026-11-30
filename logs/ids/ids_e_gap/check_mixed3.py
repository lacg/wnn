"""Mixed-width scoring check on the PRODUCTION evaluate path (evaluate_multiclass_at_thresholds, VAL in the report slot) and on
export_neuron_outputs. Random genomes 2x(n_a @ w_a + n_b @ w_b), BINARY vote, flow 7591 params. If scoring is right, the
combined export score = neuron-weighted mean of the two homogeneous parts, and F1 moves smoothly."""
import sys, json, sqlite3
sys.path.insert(0, "/Users/lacg/wnn/scripts")
import numpy as np
import ids57_abi_equivalence as H
from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
from wnn.ram.strategies.connectivity.adaptive_cluster import ClusterGenome
db = sqlite3.connect(H.DB_URI, uri=True); base = H.flow_params(db, 7591)
base = dict(base, ids_write_rule=sys.argv[1]); base.pop("ids_vote_share", None); factory = IdsEvaluatorFactory(log=lambda m: None); H.apply_production_env(base); s = H.settings_for(base)
dataset = factory.load(s); val = H.val_as_report(dataset); opt, ev = factory.flat(val, s); T = 1104
def mk(parts, seed):
	rng = np.random.default_rng(seed); nb, cn = [], []
	for c in range(2):
		for n, w in parts:
			for _ in range(n):
				nb.append(w); cn += [int(x) for x in rng.integers(0, T, w)]
	return ClusterGenome(bits_per_neuron=nb, neurons_per_cluster=[sum(n for n, _ in parts)] * 2, connections=cn)
def sub(parts, seed, which):
	g = mk(parts, seed); nb = list(g.bits_per_neuron); cn = list(g.connections); per = sum(n for n, _ in parts)
	# extract the neurons of part `which` from both clusters, preserving connections
	keep_b, keep_c, pos, idx = [], [], 0, 0
	for c in range(2):
		for pi, (n, w) in enumerate(parts):
			for _ in range(n):
				if pi == which:
					keep_b.append(w); keep_c += cn[pos:pos + w]
				pos += w
	return ClusterGenome(bits_per_neuron=keep_b, neurons_per_cluster=[parts[which][0]] * 2, connections=keep_c)
for parts in (((100, 80), (100, 96)), ((100, 32), (100, 48))):
	g = mk(parts, 11)
	sc = np.asarray(ev.export_neuron_outputs(g, partition="val", packed=True).scores, dtype=np.float64)
	sa = np.asarray(ev.export_neuron_outputs(sub(parts, 11, 0), partition="val", packed=True).scores, dtype=np.float64)
	sb = np.asarray(ev.export_neuron_outputs(sub(parts, 11, 1), partition="val", packed=True).scores, dtype=np.float64)
	exp = (sa + sb) / 2
	f = lambda gg: ev.evaluate_multiclass_at_thresholds(gg)["modes"]["margin_val_cal"]["macro_f1"] * 100
	print(json.dumps(dict(parts=parts, export_max_diff=float(np.abs(sc - exp).max()), f1_combined=f(g), f1_part_a=f(sub(parts, 11, 0)),
		f1_part_b=f(sub(parts, 11, 1)), comb_mean=sc.mean(0).round(4).tolist(), exp_mean=exp.mean(0).round(4).tolist())), flush=True)
