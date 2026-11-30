"""IDS-80 follow-up: same genomes, neuron_sample_rate overridden (TRAIN 5-fold CV only)."""
import json, random, sqlite3, sys, time
sys.path.insert(0, "/tmp/ids80"); sys.path.insert(0, "/Users/lacg/wnn/scripts")
from cv_dups import DB, E, GRID, load, neurons, build, dedup, refill_random, log
RATE = float(sys.argv[1])
def main():
	from ids57_abi_equivalence import apply_production_env, flow_params, settings_for, val_as_report
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	db = sqlite3.connect(DB, uri=True)
	out = open("/tmp/ids80/cv_rate_results.jsonl", "a")
	for f in (7591, 7592, 7593):
		params = dict(flow_params(db, f)); params["neuron_sample_rate"] = RATE
		apply_production_env(params)
		s = settings_for(params)
		log(f"[{f}] rate={s.neuron_sample_rate} mode={s.memory_mode_name} rule={s.write_rule}")
		factory = IdsEvaluatorFactory(log=log)
		dataset = val_as_report(factory.load(s))
		opt = factory._optimizer(dataset, s)
		tib = int(dataset.X_train.total_bits)
		base = neurons(*load(db, E[f]))
		for v, cl in (("a_asis", base), ("b_dedup", dedup(base)), ("c1_refill_random", refill_random(base, tib, random.Random(2000 * f))),
				("g_grid_winner", neurons(*load(db, GRID[f])))):
			t0 = time.time(); m = opt.evaluate_batch([build(cl)])[0]
			rec = dict(flow=f, rate=RATE, variant=v, neurons=sum(len(c) for c in cl), distinct=sum(len(set(c)) for c in cl),
				f1=m.f1, fpr=m.fpr, acc=m.acc, ce=m.ce, secs=round(time.time() - t0, 1))
			log(json.dumps(rec)); out.write(json.dumps(rec) + "\n"); out.flush()
		del opt, dataset, factory
main()
