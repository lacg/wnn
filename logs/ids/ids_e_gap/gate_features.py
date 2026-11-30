"""E-vs-RF gap (30/11/2026): offline VAL gate for the FEATURE LIST (TEST never scored).
Flow 7591 params (cut E, 80b, theta .02, rate .25) with only the feature list changed:
  legacy top20 (production) | train_only top20 (IDS-53 TRAIN-ranked list) | train_only top25.
5 random 2x250x80 per-bit draws per list (seeds 1000-1004; draws differ across lists because the bit count differs).
Readout = F1-optimal VAL threshold (margin_val_cal rule)."""
import sys, json, gc, sqlite3, time
sys.path.insert(0, "/Users/lacg/wnn/scripts")
import numpy as np
import ids57_abi_equivalence as H
from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
from wnn.ram.strategies.connectivity.adaptive_cluster import ClusterGenome

OUT = "/Users/lacg/wnn/logs/ids/ids_e_gap"
db = sqlite3.connect(H.DB_URI, uri=True)
base = H.flow_params(db, 7591)
ARMS = [("legacy_top20", {}), ("train_only_top20", dict(ids_feature_ranking="train_only")),
	("train_only_top25", dict(ids_feature_ranking="train_only", ids_feature_selection="top25"))]
which = sys.argv[1:] or [a for a, _ in ARMS]
out = open(f"{OUT}/gate_features.jsonl", "a")
for arm, over in ARMS:
	if arm not in which:
		continue
	params = dict(base, **over); H.apply_production_env(params); s = H.settings_for(params)
	factory = IdsEvaluatorFactory(log=lambda m: None)
	dataset = factory.load(s); val = H.val_as_report(dataset)
	yv = np.asarray(dataset.y_val_multi); yb = np.asarray(dataset.y_val_binary); names = list(dataset.category_names)
	FUZ = names.index("Fuzzers"); P = int((yb == 1).sum()); N = int((yb == 0).sum())
	enc = dataset.encoder; feats = list(dataset.feature_names)
	T = int(sum(int(enc.per_feature_bits_[f]) for f in feats))
	print(arm, "features", feats, "bits", T, {f: int(enc.per_feature_bits_[f]) for f in feats}, flush=True)
	opt, ev = factory.flat(val, s)
	for seed in (1000, 1001, 1002, 1003, 1004):
		c = np.random.default_rng(seed).integers(0, T, 2 * 250 * 80)
		g = ClusterGenome(bits_per_neuron=[80] * 500, neurons_per_cluster=[250, 250], connections=[int(x) for x in c])
		ex = ev.export_neuron_outputs(g, partition="val", packed=True)
		sc = np.asarray(ex.scores, dtype=np.float64); m = sc[:, 1] - sc[:, 0]
		o = np.argsort(-m, kind="stable"); ms = m[o]; ys = yb[o]
		tp = np.cumsum(ys == 1); fp = np.cumsum(ys == 0); last = np.r_[ms[1:] != ms[:-1], True]
		tp, fp = tp[last], fp[last]; fn = P - tp; tn = N - fp
		f1 = (2 * tp / np.maximum(2 * tp + fp + fn, 1) + 2 * tn / np.maximum(2 * tn + fn + fp, 1)) / 2
		i = int(np.argmax(f1)); pred = m >= ms[last][i]
		rec = dict(arm=arm, seed=seed, total_bits=T, f1=float(f1[i] * 100), fpr=float(fp[i] / N * 100), rec=float(tp[i] / P * 100),
			fuz=float(pred[yv == FUZ].mean() * 100))
		print(json.dumps(rec), flush=True); out.write(json.dumps(rec) + "\n"); out.flush()
	del opt, ev, dataset, val; gc.collect()
