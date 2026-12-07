"""Directed-mutation operator probe (docs/directed_mutation_design.md §9.2; Luiz 30/11/2026: D1 approved, D7 = probe first).

TRAIN only. The Rust cache is built from the 80% TRAIN rows alone (the eval slot holds a copy of TRAIN, the VAL slot is
empty), so VAL and TEST never enter it. With ids_num_parts = 6 the TRAIN rows split into 6 stratified folds:
  - folds 0-4 = the K = 5 CV world: the error signal (one rotating world fold, scored out-of-fold) and the K-fold
    fitness (each fold trained on the other 4 WORLD folds) live here;
  - fold 5 = the judge: never seen by the proposal or the fitness; children are trained on folds 0-4 and scored on it.
All RAM work is Rust (ram_accelerator.ids_directed_probe / ids_world_kfold_mean / ids_world_judge_scores); Python
only orchestrates and reads metrics off the returned scores.

Per E winner (flows 7591-7593, the genome's own params; BINARY, vote, theta .02, rate .25), the 32 lowest-credit
victims (last copies), one NEURONS-replace child per victim per arm, arms paired draw-for-draw on the same victim:
  directed  eps 0.1, 2 anchor bits
  random    eps 1.0 (the uniform draw exactly)
  noanchor  eps 0.1, 0 anchor bits (D3 control)

usage: probe.py [smoke]
"""
import os, sys, json, time, dataclasses, sqlite3, gc
os.environ.setdefault("RAYON_NUM_THREADS", "8")
SCRATCH = "/Volumes/20260401-WDBlack-SN850X-2TB/src/ids/directed-probe"
OUT = f"{SCRATCH}/wnn/logs/ids/directed_probe"
sys.path.insert(0, "/Users/lacg/wnn/scripts")
import numpy as np
import ram_accelerator as A
assert A.__file__.startswith(f"{SCRATCH}/site/"), f"ram_accelerator must come from the scratch site, got {A.__file__}"
assert hasattr(A, "ids_directed_probe"), "scratch wheel lacks the probe surface"
import ids57_abi_equivalence as H
from sklearn.metrics import roc_auc_score
from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
from wnn.ram.fitness.FitnessCalculatorHarmonicRank import FitnessCalculatorHarmonicRank
from wnn.ram.metrics import IDSMetrics

E_FLOWS = (7591, 7592, 7593)
PARTS, WORLD, JUDGE = 6, [0, 1, 2, 3, 4], 5
VICTIMS, MAX_ROWS, SEED, CHUNK = 32, 32768, 930, 25
ARMS = {"directed": (0.1, 2), "random": (1.0, 2), "noanchor": (0.1, 0)}
db = sqlite3.connect(H.DB_URI, uri=True)
FACTORY = IdsEvaluatorFactory(log=lambda m: None)


def log(name, **kw):
	s = json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in kw.items()})
	print(s, flush=True)
	with open(f"{OUT}/{name}.jsonl", "a") as f:
		f.write(s + "\n")


def e_genome(flow):
	"""The GA-neurons best_f1 genome of an E flow (as logs/ids/ids_abstain_gates/common.py)."""
	gh = db.execute("select t.genome_hash from test_summaries t join experiments e on e.id=t.experiment_id where t.flow_id=? "
		"and e.phase_type='ga_neurons' and t.test_point='final' and t.genome_type='best_f1'", (flow,)).fetchone()[0]
	g = H.stored_genome(db, gh)
	return list(g.bits_per_neuron), list(g.neurons_per_cluster), list(g.connections)


def train_only(dataset):
	"""TRAIN rows only: the eval slot is TRAIN itself, VAL is dropped — nothing else reaches Rust."""
	return dataclasses.replace(dataset, X_test=dataset.X_train, y_test_binary=dataset.y_train_binary,
		y_test_multi=dataset.y_train_multi, X_val=None, y_val_binary=None, y_val_multi=None)


class Flow:
	"""One E flow: its settings with ids_num_parts = 6, a TRAIN-only cache, its fitness calculator and genome."""

	def __init__(self, flow):
		p = H.flow_params(db, flow); p["ids_num_parts"] = p["ids_k_folds"] = p["ids_kfold_per_gen"] = PARTS   # the evaluator ties k_folds to num_parts; its evaluate_batch is never called
		H.apply_production_env(p); self.s = s = H.settings_for(p)
		assert (s.num_parts, s.memory_mode_name, s.write_rule) == (PARTS, "BINARY", "vote"), s
		self.ev = FACTORY._optimizer(train_only(FACTORY.load(s)), s)
		self.cache = self.ev._cache
		self.calc = FitnessCalculatorHarmonicRank(weight_ce=p["fitness_weight_ce"], weight_acc=p["fitness_weight_acc"],
			weight_f1=p["fitness_weight_f1"], weight_fpr=p["fitness_weight_fpr"], aggregation=p["fitness_aggregation"],
			ce_anchor=self.ev.desirability_ce_anchor(), f1_anchor=p.get("fitness_f1_anchor"))
		self.genome = e_genome(flow)
		self.call = (s.empty_value, s.neuron_sample_rate, 0)

	def probe(self, signal_part):
		b, n, c = self.genome
		eps, ka = zip(*ARMS.values())
		return A.ids_directed_probe(self.cache, b, n, c, WORLD, signal_part, MAX_ROWS, SEED, VICTIMS, 1, list(eps), list(ka), *self.call)

	def flat(self, conns_list):
		b, n, _ = self.genome
		return b * len(conns_list), n * len(conns_list), [x for c in conns_list for x in c]

	def kfold(self, conns_list):
		out = []
		for i in range(0, len(conns_list), CHUNK):
			part = conns_list[i:i + CHUNK]
			out += A.ids_world_kfold_mean(self.cache, *self.flat(part), len(part), WORLD, *self.call)
		return out

	def judge(self, conns_list):
		scores, labels = A.ids_world_judge_scores(self.cache, *self.flat(conns_list), len(conns_list), WORLD, JUDGE, *self.call)
		s = np.asarray(scores).reshape(len(conns_list), len(labels), 2)
		return s[:, :, 1] - s[:, :, 0], np.asarray(labels)

	def fitness(self, kf):
		return self.calc.fitness([IDSMetrics(ce=m[0], acc=m[1], f1=m[2], fpr=m[3]) for m in kf])


def macro_f1(pred, y):
	f = []
	for c in (0, 1):
		tp = int(((pred == c) & (y == c)).sum()); fp = int(((pred == c) & (y != c)).sum()); fn = int(((pred != c) & (y == c)).sum())
		f.append(2 * tp / max(2 * tp + fp + fn, 1))
	return float(np.mean(f))


def recall_at_fpr(m, y, max_fpr):
	"""Best attack recall over thresholds whose benign FPR <= max_fpr."""
	o = np.argsort(-m, kind="stable"); ms, ys = m[o], y[o]
	tp, fp = np.cumsum(ys == 1), np.cumsum(ys == 0); last = np.r_[ms[1:] != ms[:-1], True]
	ok = (fp[last] / max((y == 0).sum(), 1)) <= max_fpr
	return float(tp[last][ok].max() / max((y == 1).sum(), 1)) if ok.any() else 0.0


def judge_metrics(m, y, ref_fpr):
	"""The GA's decision (argmax: attack iff margin >= 0) on the judge rows, plus threshold-free margin quality."""
	pred = (m >= 0).astype(int)
	return dict(f1=macro_f1(pred, y) * 100, fpr=float(pred[y == 0].mean() * 100), auc=float(roc_auc_score(y, m) * 100),
		rec_at=recall_at_fpr(m, y, ref_fpr) * 100)


def run_flow(flow, idx, smoke):
	t0 = time.time(); F = Flow(flow); signal = idx % len(WORLD)
	log("probe", step="loaded", flow=flow, t=time.time() - t0)
	b, n, c = F.genome
	if smoke:
		return smoke_flow(F, flow, t0)
	credits, victims, children, directed, (srows, drows) = F.probe(signal)
	log("probe", step="plan", flow=flow, signal_part=signal, signal_rows=srows, decision_rows=drows, victims=victims,
		victim_credit=[credits[v] for v in victims], directed=sum(directed), t=time.time() - t0)
	genomes = [c] + children
	kf = F.kfold(genomes); fit = F.fitness(kf); t1 = time.time()
	margins, y = F.judge(genomes)
	log("probe", step="scored", flow=flow, t_kfold=t1 - t0, t_judge=time.time() - t1)
	base = judge_metrics(margins[0], y, 1.0)
	base = judge_metrics(margins[0], y, base["fpr"] / 100)
	log("children", flow=flow, arm="parent", i=-1, victim=-1, directed=False, cv_f1=kf[0][2] * 100, cv_fpr=kf[0][3] * 100,
		cv_acc=kf[0][1] * 100, cv_ce=kf[0][0], fit=fit[0], **{f"j_{k}": v for k, v in base.items()})
	for a, arm in enumerate(ARMS):
		for i, v in enumerate(victims):
			g = 1 + a * len(victims) + i; jm = judge_metrics(margins[g], y, base["fpr"] / 100)
			log("children", flow=flow, arm=arm, i=i, victim=v, directed=bool(directed[g - 1]),
				cv_f1=kf[g][2] * 100, cv_fpr=kf[g][3] * 100, cv_acc=kf[g][1] * 100, cv_ce=kf[g][0], fit=fit[g],
				d_cv_f1=(kf[g][2] - kf[0][2]) * 100, d_cv_fpr=(kf[g][3] - kf[0][3]) * 100, d_fit=fit[0] - fit[g],
				**{f"j_{k}": val for k, val in jm.items()}, **{f"d_j_{k}": jm[k] - base[k] for k in jm})
	del F; gc.collect()


def smoke_flow(F, flow, t0):
	b, n, c = F.genome
	kf = F.kfold([c]); t1 = time.time(); margins, y = F.judge([c]); t2 = time.time()
	credits, victims, children, directed, rows = F.probe(0); t3 = time.time()
	log("smoke", flow=flow, cv=kf[0], fit=F.fitness(kf)[0], judge=judge_metrics(margins[0], y, 0.05), judge_rows=len(y),
		t_kfold=t1 - t0, t_judge=t2 - t1, t_probe=t3 - t2, victims=victims[:5], signal=rows, directed=sum(directed),
		changed=[int(sum(x != z for x, z in zip(ch, c))) for ch in children[:3]])


if __name__ == "__main__":
	smoke = len(sys.argv) > 1 and sys.argv[1] == "smoke"
	done = set()
	if os.path.exists(f"{OUT}/probe.jsonl") and not smoke:
		done = {json.loads(l)["flow"] for l in open(f"{OUT}/probe.jsonl") if '"scored"' in l}
	for idx, flow in enumerate(E_FLOWS[:1] if smoke else E_FLOWS):
		if flow not in done:
			run_flow(flow, idx, smoke)
	print("done", flush=True)
