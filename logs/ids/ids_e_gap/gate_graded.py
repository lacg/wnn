"""E-vs-RF gap (30/11/2026): offline VAL gate for the per-neuron READOUT (TEST never scored; VAL in the report slot).
Same genome trained by Rust under several vote shares theta (full genome at every theta, NOT split as in IDS-77 G4),
per-row cluster scores exported (fraction of the cluster's neurons answering TRUE). Readouts combine them:
  prod     s1(.02) - s0(.02)                                    (production E)
  asym     s1(ta) - s0(tb)                                      (attack / benign cluster at different shares)
  grad     sum_theta [s1(theta) - s0(theta)]                    (graded per-address share, all neurons, 8 cuts per side)
  q4       sum_{theta in .02,.1,.5} [s1 - s0]                   (4-level cell = 2 bits/cell, the QUAD memory budget)
Plus sample-rate variants at theta .02 (rate .5, 1.0). Readout = F1-optimal VAL threshold (the margin_val_cal rule).
Genomes: 5 random 2x250x80 per-bit draws (IDS-77 seeds 1000-1004) + the 3 E GA best_f1 final genomes (7591-7593)."""
import sys, json, gc, sqlite3, time, os
sys.path.insert(0, "/Users/lacg/wnn/scripts")
import numpy as np
import ids57_abi_equivalence as H
from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
from wnn.ram.strategies.connectivity.adaptive_cluster import ClusterGenome

OUT = "/Users/lacg/wnn/logs/ids/ids_e_gap"
db = sqlite3.connect(H.DB_URI, uri=True)
base = H.flow_params(db, 7591)
factory = IdsEvaluatorFactory(log=lambda m: None)
dataset = factory.load(H.settings_for(base))
val = H.val_as_report(dataset)
yv = np.asarray(dataset.y_val_multi); yb = np.asarray(dataset.y_val_binary); names = list(dataset.category_names)
FUZ = names.index("Fuzzers"); P = int((yb == 1).sum()); N = int((yb == 0).sum()); T = 1104


def rand_genome(seed):
	c = np.random.default_rng(seed).integers(0, T, 2 * 250 * 80)
	return ClusterGenome(bits_per_neuron=[80] * 500, neurons_per_cluster=[250, 250], connections=[int(x) for x in c])


def e_genome(flow):
	gh = db.execute("select t.genome_hash from test_summaries t join experiments e on e.id=t.experiment_id where t.flow_id=? "
		"and e.phase_type='ga_neurons' and t.test_point='final' and t.genome_type='best_f1'", (flow,)).fetchone()[0]
	return H.stored_genome(db, gh)


GEN = {f"r{s}": rand_genome(s) for s in (1000, 1001, 1002, 1003, 1004)}
GEN.update({f"E{f}": e_genome(f) for f in (7591, 7592, 7593)})
THETAS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
VARIANTS = [(f"th{t}", dict(ids_vote_share=t)) for t in THETAS] + [("rate0.5", dict(neuron_sample_rate=0.5)), ("rate1.0", dict(neuron_sample_rate=1.0))]
scores = {}
for vname, over in VARIANTS:
	params = dict(base, **over); H.apply_production_env(params); s = H.settings_for(params)
	opt, ev = factory.flat(val, s); t0 = time.time()
	for gname, g in GEN.items():
		ex = ev.export_neuron_outputs(g, partition="val", packed=True)
		assert np.array_equal(np.asarray(ex.labels), yb)
		scores[(vname, gname)] = np.asarray(ex.scores, dtype=np.float32)
	print(vname, "done", round(time.time() - t0, 1), "s", flush=True)
	del opt, ev; gc.collect()
np.savez_compressed(f"{OUT}/gate_graded_scores.npz", **{f"{v}|{g}": a for (v, g), a in scores.items()})


def readout(m):
	o = np.argsort(-m, kind="stable"); ms = m[o]; ys = yb[o]
	tp = np.cumsum(ys == 1); fp = np.cumsum(ys == 0); last = np.r_[ms[1:] != ms[:-1], True]
	tp, fp = tp[last], fp[last]; fn = P - tp; tn = N - fp
	f1 = (2 * tp / np.maximum(2 * tp + fp + fn, 1) + 2 * tn / np.maximum(2 * tn + fn + fp, 1)) / 2
	i = int(np.argmax(f1)); pred = m >= ms[last][i]
	# matched-FPR recall (<=0.25 %)
	ok = fp / N <= 0.0025; r25 = float(tp[ok].max() / P * 100) if ok.any() else 0.0
	return dict(f1=float(f1[i] * 100), fpr=float(fp[i] / N * 100), rec=float(tp[i] / P * 100), fuz=float(pred[yv == FUZ].mean() * 100),
		rec_at_fpr25=r25, distinct=int(last.sum()))


S = lambda v, g, c: scores[(f"th{v}", g)][:, c].astype(np.float64)
out = open(f"{OUT}/gate_graded.jsonl", "w")
def emit(name, g, m):
	rec = dict(readout=name, genome=g, **readout(m)); out.write(json.dumps(rec) + "\n"); out.flush(); return rec
for g in GEN:
	emit("prod", g, S(0.02, g, 1) - S(0.02, g, 0))
	for v in ("rate0.5", "rate1.0"):
		sc = scores[(v, g)].astype(np.float64); emit(v, g, sc[:, 1] - sc[:, 0])
	for ta in THETAS:
		for tb in THETAS:
			emit(f"asym_a{ta}_b{tb}", g, S(ta, g, 1) - S(tb, g, 0))
	emit("grad", g, sum(S(t, g, 1) - S(t, g, 0) for t in THETAS))
	emit("grad_a_only", g, sum(S(t, g, 1) for t in THETAS) / len(THETAS) - S(0.02, g, 0))
	emit("grad_b_only", g, S(0.02, g, 1) - sum(S(t, g, 0) for t in THETAS) / len(THETAS))
	emit("q4", g, sum(S(t, g, 1) - S(t, g, 0) for t in (0.02, 0.1, 0.5)))
	print("readouts", g, flush=True)
