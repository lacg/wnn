"""E-vs-RF gap (30/11/2026): WIDE 'duplicate-memory' neurons that ABSTAIN on unseen addresses (VAL only, TEST never scored).
The wide neurons are trained alone under TERNARY (so an unvisited address reads EMPTY = abstain; the vote rule still commits
visited addresses TRUE/FALSE at theta .02, rate .25 unless argv[1]), exported per neuron, and their votes are ADDED to the
production E margin with the weight of one ordinary neuron: margin' = margin_E + (#attack-TRUE - #benign-TRUE)/250.
k wide neurons per cluster; connections = random permutation of all 1104 bits (full vector) or random per-bit draw of W."""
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
params = dict(base, memory_mode="TERNARY", neuron_sample_rate=rate); H.apply_production_env(params); s = H.settings_for(params)
print("memory mode", s.memory_mode_name, "write rule", s.write_rule, flush=True)
dataset = factory.load(s); val = H.val_as_report(dataset)
yv = np.asarray(dataset.y_val_multi); yb = np.asarray(dataset.y_val_binary); names = list(dataset.category_names)
FUZ = names.index("Fuzzers"); P = int((yb == 1).sum()); N = int((yb == 0).sum()); T = 1104
twin = ~np.isnan(np.load(f"{OUT}/val_twin_share_top20.npy")); A = yb == 1
zs = np.load(f"{OUT}/gate_graded_scores.npz")
opt, ev = factory.flat(val, s)


def readout(m):
	o = np.argsort(-m, kind="stable"); ms = m[o]; ys = yb[o]
	tp = np.cumsum(ys == 1); fp = np.cumsum(ys == 0); last = np.r_[ms[1:] != ms[:-1], True]
	tp, fp = tp[last], fp[last]; fn = P - tp; tn = N - fp
	f1 = (2 * tp / np.maximum(2 * tp + fp + fn, 1) + 2 * tn / np.maximum(2 * tn + fn + fp, 1)) / 2
	i = int(np.argmax(f1)); pred = m >= ms[last][i]
	ok = fp / N <= 0.0025; r25 = float(tp[ok].max() / P * 100) if ok.any() else 0.0
	return dict(f1=float(f1[i] * 100), fpr=float(fp[i] / N * 100), rec=float(tp[i] / P * 100), fuz=float(pred[yv == FUZ].mean() * 100),
		rec_twin=float(pred[A & twin].mean() * 100), rec_notwin=float(pred[A & ~twin].mean() * 100), rec_at_fpr25=r25,
		fp_twin=int((pred & ~A & twin).sum()), fp_notwin=int((pred & ~A & ~twin).sum()))


out = open(f"{OUT}/gate_wide_abstain.jsonl", "a")
for f in (7591, 7592, 7593):
	sc = zs[f"th0.02|E{f}"].astype(np.float64); m0 = sc[:, 1] - sc[:, 0]
	rec = dict(rate=rate, flow=f, variant="base", **readout(m0)); print(json.dumps(rec), flush=True); out.write(json.dumps(rec) + "\n")
	for k, width, scheme in ((8, T, "full"), (32, T, "full"), (8, 320, "bit"), (32, 320, "bit"), (32, 160, "bit")):
		rng = np.random.default_rng(f * 1000 + k + width)
		conns = []
		for _ in range(2 * k):
			c = rng.permutation(T) if scheme == "full" else rng.integers(0, T, width)
			conns += [int(x) for x in c]
		g = ClusterGenome(bits_per_neuron=[width] * (2 * k), neurons_per_cluster=[k, k], connections=conns)
		ex = ev.export_neuron_outputs(g, partition="val", packed=False)
		cells = ex.unpacked_cells(); sl = ex.cluster_slices()
		codes = {int(c): int((cells == c).sum()) for c in np.unique(cells)}
		t1 = (cells[:, sl[1]] == 1).sum(axis=1); t0 = (cells[:, sl[0]] == 1).sum(axis=1)
		for alpha_name, alpha in (("1n", 1 / 250), ("4n", 4 / 250)):
			r = dict(rate=rate, flow=f, variant=f"k{k}_{'full' if scheme == 'full' else width}_{alpha_name}", codes=codes,
				**readout(m0 + alpha * (t1 - t0)))
			print(json.dumps(r), flush=True); out.write(json.dumps(r) + "\n"); out.flush()
		del ex, cells; gc.collect()
