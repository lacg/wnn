"""Cell footprint of the wide 'lookup' neuron groups (TERNARY, theta .02, rate .25) vs the E genome (BINARY). VAL slot only."""
import sys, json, sqlite3
sys.path.insert(0, "/Users/lacg/wnn/scripts")
import numpy as np
import ids57_abi_equivalence as H
from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
from wnn.ram.strategies.connectivity.adaptive_cluster import ClusterGenome
db = sqlite3.connect(H.DB_URI, uri=True); base = H.flow_params(db, 7591); T = 1104
for mode in ("BINARY", "TERNARY"):
	p = dict(base, memory_mode=mode); H.apply_production_env(p); s = H.settings_for(p)
	factory = IdsEvaluatorFactory(log=lambda m: None); ds = factory.load(s); val = H.val_as_report(ds); opt, ev = factory.flat(val, s)
	if mode == "BINARY":
		gh = db.execute("select t.genome_hash from test_summaries t join experiments e on e.id=t.experiment_id where t.flow_id=7591 and e.phase_type='ga_neurons' and t.test_point='final' and t.genome_type='best_f1'").fetchone()[0]
		print("E7591", ev.evaluate_multiclass_at_thresholds(H.stored_genome(db, gh))["footprint"], flush=True); continue
	for k, w in ((32, 320), (32, 160)):
		rng = np.random.default_rng(7591 * 1000 + k + w)
		g = ClusterGenome(bits_per_neuron=[w] * 2 * k, neurons_per_cluster=[k, k], connections=[int(x) for _ in range(2 * k) for x in rng.integers(0, T, w)])
		print(f"wide k{k} w{w}", ev.evaluate_multiclass_at_thresholds(g)["footprint"], flush=True)
