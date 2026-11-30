#!/usr/bin/env python
"""IDS-80 offline probe: what are duplicate neurons worth? TRAIN 5-fold CV only.

Scoring is the worker's own path: IdsEvaluatorSettings.from_params(flow 7591) ->
IdsEvaluatorFactory.load -> (VAL put in the report slot, TEST never reaches Rust)
-> factory._optimizer -> IDSEvaluator.evaluate_batch (5-fold CV, kfold_per_gen 5).
Python only edits connection lists (genome surgery); it never scores.
"""
import collections, dataclasses, json, os, random, sqlite3, sys, time
sys.path.insert(0, "/Users/lacg/wnn/scripts")
DB = "file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"
E = {7591: "9eb675edb1324084", 7592: "22a2b5e2590bd608", 7593: "2cd380f5a4adf25b"}
E500 = {7639: "a67a92025f8dc442", 7640: "b21ec0e5d6dc1549"}
GRID = {7591: "d78659429d05f145", 7592: "c592e1fbf9a4bcf7", 7593: "717b4f47f1706433"}
REFILLS = int(os.environ.get("IDS80_REFILLS", "4"))
MUT_K = 4  # connections re-drawn per mutated copy (5% of 80)

def log(m): print(time.strftime("%H:%M:%S"), m, flush=True)

def load(db, h):
	t, c = db.execute("select tiers_json, connections_json from genomes where genome_hash=? limit 1", (h,)).fetchone()
	t = json.loads(t)
	conns = json.loads(c) if c.startswith("[") else [int(x) for x in c.split(",")]
	return t["bits_per_neuron"], t["neurons_per_cluster"], conns

def neurons(bits, npc, conns):
	"""[[tuple(conns) per neuron] per cluster]"""
	out, i, o = [], 0, 0
	for n in npc:
		cl = []
		for _ in range(n):
			b = bits[i]; cl.append(tuple(conns[o:o + b])); i += 1; o += b
		out.append(cl)
	return out

def build(clusters):
	from wnn.ram.strategies.connectivity.adaptive_cluster import ClusterGenome
	bits = [len(k) for cl in clusters for k in cl]
	conns = [int(x) for cl in clusters for k in cl for x in k]
	return ClusterGenome(bits_per_neuron=bits, neurons_per_cluster=[len(cl) for cl in clusters], connections=conns)

def dedup(clusters):
	return [list(dict.fromkeys(cl)) for cl in clusters]

def refill_random(clusters, tib, rng):
	out = []
	for cl in clusters:
		seen, new = set(), []
		for k in cl:
			if k in seen:
				k = tuple(rng.randrange(tib) for _ in range(len(k)))
			seen.add(k); new.append(k)
		out.append(new)
	return out

def refill_mutate(clusters, tib, rng):
	out = []
	for cl in clusters:
		seen, new = set(), []
		for k in cl:
			if k in seen:
				m = list(k)
				for p in rng.sample(range(len(m)), MUT_K):
					m[p] = rng.randrange(tib)
				k = tuple(m)
			seen.add(k); new.append(k)
		out.append(new)
	return out

def permute_copies(clusters, rng):
	"""NULL control: every extra copy gets its connection ORDER shuffled. Same
	address partition as the original (a bit permutation of the address), new
	identity -> a fresh 25% row-sample draw. Distributionally the same as as-is;
	the spread across draws = the sampling-mask noise floor."""
	out = []
	for cl in clusters:
		seen, new = set(), []
		for k in cl:
			if k in seen:
				m = list(k); rng.shuffle(m); k = tuple(m)
			seen.add(k); new.append(k)
		out.append(new)
	return out

def uniform_copies(clusters, rng):
	"""Same distinct neurons and same per-cluster count, but copies spread evenly
	(round-robin over a shuffled distinct list): tests whether the GA's CHOICE of
	which neurons to multiply matters, vs having copies at all."""
	out = []
	for cl in clusters:
		d = list(dict.fromkeys(cl)); rng.shuffle(d)
		out.append([d[i % len(d)] for i in range(len(cl))])
	return out

SEED_GROUPS = {7591: [7591, 7639], 7592: [7592, 7640], 7593: [7593]}

def jobs_for(db, f, tib):
	base = neurons(*load(db, E.get(f) or E500[f]))
	if f in E500:
		js = [(f, "a_asis", 0, base), (f, "b_dedup", 0, dedup(base))]
		js += [(f, "c1_refill_random", r, refill_random(base, tib, random.Random(2000 * f + r))) for r in range(2)]
		return js
	js = [(f, "a_asis", 0, base), (f, "b_dedup", 0, dedup(base)), (f, "g_grid_winner", 0, neurons(*load(db, GRID[f])))]
	for r in range(REFILLS):
		js.append((f, "n_permcopies", r, permute_copies(base, random.Random(1000 * f + r))))
		js.append((f, "c1_refill_random", r, refill_random(base, tib, random.Random(2000 * f + r))))
		js.append((f, "c2_refill_mut4", r, refill_mutate(base, tib, random.Random(3000 * f + r))))
		js.append((f, "d_uniform_copies", r, uniform_copies(base, random.Random(4000 * f + r))))
	return js

def main():
	from ids57_abi_equivalence import apply_production_env, flow_params, settings_for, val_as_report
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	db = sqlite3.connect(DB, uri=True)
	out = open("/tmp/ids80/cv_results.jsonl", "a")
	groups = [int(x) for x in sys.argv[1:]] or list(SEED_GROUPS)
	for lead in groups:
		params = flow_params(db, lead)
		apply_production_env(params)
		s = settings_for(params)
		log(f"[{lead}] seed={s.seed} mode={s.memory_mode_name} rule={s.write_rule} rate={s.neuron_sample_rate} k={s.k_folds}/{s.kfold_per_gen} split={s.split}")
		factory = IdsEvaluatorFactory(log=log)
		dataset = val_as_report(factory.load(s))
		opt = factory._optimizer(dataset, s)
		tib = int(dataset.X_train.total_bits)
		for f in SEED_GROUPS[lead]:
			assert flow_params(db, f).get("seed") == params.get("seed"), (f, lead)
			for f_, v, r, cl in jobs_for(db, f, tib):
				g = build(cl)
				t0 = time.time()
				m = opt.evaluate_batch([g])[0]
				rec = dict(flow=f_, variant=v, rep=r, neurons=[len(c) for c in cl], distinct=[len(set(c)) for c in cl],
					f1=m.f1, fpr=m.fpr, acc=m.acc, ce=m.ce, threshold=m.threshold, secs=round(time.time() - t0, 1))
				log(json.dumps(rec)); out.write(json.dumps(rec) + "\n"); out.flush()
		del opt, dataset, factory
		import gc; gc.collect()

if __name__ == "__main__":
	main()
