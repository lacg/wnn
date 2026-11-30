"""E-vs-RF gap (30/11/2026): offline VAL gate for WIDE neurons (exact/near-duplicate memory). TEST never scored.
Base = each E GA best_f1 final genome (7591-7593), production params (theta .02, rate .25, BINARY vote).
Add k neurons PER CLUSTER of width W (connections: random per-bit draw, or a random permutation of ALL 1104 bits = full
vector). Control = add k random 80b neurons per cluster (same count added). Readout = F1-optimal VAL threshold."""
import sys, json, gc, sqlite3, time
sys.path.insert(0, "/Users/lacg/wnn/scripts")
import numpy as np
import ids57_abi_equivalence as H
from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
from wnn.ram.strategies.connectivity.adaptive_cluster import ClusterGenome

OUT = "/Users/lacg/wnn/logs/ids/ids_e_gap"
db = sqlite3.connect(H.DB_URI, uri=True)
base = H.flow_params(db, 7591)
rate = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25
factory = IdsEvaluatorFactory(log=lambda m: None)
params = dict(base, neuron_sample_rate=rate); H.apply_production_env(params); s = H.settings_for(params)
dataset = factory.load(s); val = H.val_as_report(dataset)
yv = np.asarray(dataset.y_val_multi); yb = np.asarray(dataset.y_val_binary); names = list(dataset.category_names)
FUZ = names.index("Fuzzers"); P = int((yb == 1).sum()); N = int((yb == 0).sum()); T = 1104
twin_share = np.load(f"{OUT}/val_twin_share_top20.npy"); twin = ~np.isnan(twin_share)
opt, ev = factory.flat(val, s)


def e_genome(flow):
	gh = db.execute("select t.genome_hash from test_summaries t join experiments e on e.id=t.experiment_id where t.flow_id=? "
		"and e.phase_type='ga_neurons' and t.test_point='final' and t.genome_type='best_f1'", (flow,)).fetchone()[0]
	return H.stored_genome(db, gh)


def extend(g, k, width, scheme, seed):
	rng = np.random.default_rng(seed)
	bpn = list(g.bits_per_neuron); npc = list(g.neurons_per_cluster); conns = list(g.connections)
	nb, nc, cn = [], [], []
	pos_n = 0; pos_c = 0
	for ci, n in enumerate(npc):
		blk_b = bpn[pos_n:pos_n + n]; w = sum(blk_b)
		nb += blk_b; cn += conns[pos_c:pos_c + w]; pos_n += n; pos_c += w
		for _ in range(k):
			if scheme == "full":
				c = rng.permutation(T)
			else:
				c = rng.integers(0, T, width)
			nb.append(len(c)); cn += [int(x) for x in c]
		nc.append(n + k)
	return ClusterGenome(bits_per_neuron=nb, neurons_per_cluster=nc, connections=cn)


def readout(m):
	o = np.argsort(-m, kind="stable"); ms = m[o]; ys = yb[o]
	tp = np.cumsum(ys == 1); fp = np.cumsum(ys == 0); last = np.r_[ms[1:] != ms[:-1], True]
	tp, fp = tp[last], fp[last]; fn = P - tp; tn = N - fp
	f1 = (2 * tp / np.maximum(2 * tp + fp + fn, 1) + 2 * tn / np.maximum(2 * tn + fn + fp, 1)) / 2
	i = int(np.argmax(f1)); pred = m >= ms[last][i]
	A = yb == 1
	return dict(f1=float(f1[i] * 100), fpr=float(fp[i] / N * 100), rec=float(tp[i] / P * 100), fuz=float(pred[yv == FUZ].mean() * 100),
		rec_twin=float(pred[A & twin].mean() * 100), rec_notwin=float(pred[A & ~twin].mean() * 100),
		fp_twin=int((pred & ~A & twin).sum()), fp_notwin=int((pred & ~A & ~twin).sum()))


VARS = [("base", 0, 80, "bit"), ("ctrl_k8_80b", 8, 80, "bit"), ("k8_160b", 8, 160, "bit"), ("k8_320b", 8, 320, "bit"),
	("k8_full", 8, T, "full"), ("k32_80b", 32, 80, "bit"), ("k32_160b", 32, 160, "bit"), ("k32_320b", 32, 320, "bit"), ("k32_full", 32, T, "full")]
out = open(f"{OUT}/gate_wide.jsonl", "a")
for f in (7591, 7592, 7593):
	g0 = e_genome(f)
	for name, k, w, sch in VARS:
		t0 = time.time()
		g = g0 if k == 0 else extend(g0, k, w, sch, seed=f * 100 + k)
		ex = ev.export_neuron_outputs(g, partition="val", packed=True)
		sc = np.asarray(ex.scores, dtype=np.float64)
		rec = dict(rate=rate, flow=f, variant=name, k=k, width=w, secs=round(time.time() - t0, 1), **readout(sc[:, 1] - sc[:, 0]))
		print(json.dumps(rec), flush=True); out.write(json.dumps(rec) + "\n"); out.flush()
