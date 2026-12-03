"""PART B rule v2 (fixed before looking at its output): v1 + ONE recursive refinement. Any v1 stratum holding > 50 %
of the errors is re-split with the same tree (depth <= 3, balanced, min leaf 0.1 % of TRAIN) fitted on its own rows;
sub-strata = sub-leaves with >= 10 % of ALL errors and lift >= 1.5 over the parent stratum's error rate. TRAIN only.
argv: tag flow (settings flow). Reads auto_<tag>_oof.npz and auto_<tag>_tree.pkl."""
import sys, json, pickle, gc
sys.path.insert(0, "/Users/lacg/wnn/logs/ids/ids_abstain_gates")
import numpy as np
from common import H, db, FACTORY
from sklearn.tree import DecisionTreeClassifier
OUT = "/Users/lacg/wnn/logs/ids/ids_focused_fine"; TAG = sys.argv[1]; FLOW = int(sys.argv[2])
p = H.flow_params(db, FLOW); H.apply_production_env(p); s = H.settings_for(p); ds = FACTORY.load(s); enc = ds.encoder
tp = pickle.load(open(f"{OUT}/auto_{TAG}_tree.pkl", "rb")); feats, ranges, tree = tp["feats"], tp["ranges"], tp["tree"]
Xb = ds.X_train.to_numpy_bool(); B = np.column_stack([Xb[:, ranges[c][0]:ranges[c][1]].sum(1) for c in feats]).astype(np.int32); del Xb; gc.collect()
np.save(f"{OUT}/auto_{TAG}_buckets.npy", B)
ytr = np.asarray(ds.y_train_binary); ym = np.asarray(ds.y_train_multi); cats = list(ds.category_names)
cons = np.load(f"{OUT}/auto_{TAG}_oof.npz")["cons"]; n = len(cons); E = cons.sum(); leaf = tree.apply(B)
log = open(f"{OUT}/auto_{TAG}_v2.jsonl", "w")
def L(**kw):
	s_ = json.dumps(kw, default=float); print(s_, flush=True); log.write(s_ + "\n"); log.flush()
def thr_of(c, k):
	t = enc.thresholds_[c]; return float(t[k - 1]) if 1 <= k <= len(t) else None
raw = None
try:
	from datasets import load_dataset
	import verify_ids_baselines as V
	tr = load_dataset(V.HF_REPOS["unsw"], s.split)["train"].to_pandas(); assert np.array_equal(tr.label.values, ytr)
	raw = {"S": (tr.sttl.values == 254) & (tr.ct_state_ttl.values == 1), "T": (tr.sttl.values == 254) & (tr.ct_state_ttl.values == 2), "U": (tr.sttl.values == 62) & (tr.ct_state_ttl.values == 1)}
	del tr
except Exception as e: L(step="no_hand_regions", why=str(e)[:120])
out = {}
for lf in np.unique(leaf):
	m = leaf == lf
	if cons[m].sum() <= .5 * E: continue
	sub = DecisionTreeClassifier(max_depth=3, class_weight="balanced", min_samples_leaf=max(200, n // 1000), random_state=0).fit(B[m], cons[m])
	t = sub.tree_; sl = sub.apply(B[m]); prate = cons[m].mean()
	def paths(nd, cond):
		if t.children_left[nd] < 0: return {nd: cond}
		c = feats[t.feature[nd]]; k = int(np.floor(t.threshold[nd])) + 1
		o = paths(t.children_left[nd], cond + [(c, "<", k, thr_of(c, k))]); o.update(paths(t.children_right[nd], cond + [(c, ">=", k, thr_of(c, k))])); return o
	for sn, cond in sorted(paths(0, []).items(), key=lambda x: -cons[m][sl == x[0]].sum()):
		mm = np.zeros(n, bool); mm[np.flatnonzero(m)[sl == sn]] = True; e = int(cons[mm].sum())
		rec = dict(parent=int(lf), sub=int(sn), rows=int(mm.sum()), errors=e, err_share=e / E * 100, lift_parent=float(cons[mm].mean() / prate),
			attack_share=float(ytr[mm].mean() * 100), fn_cats={cats[k]: int(v) for k, v in zip(*np.unique(ym[mm & cons & (ytr == 1)], return_counts=True))}, fp=int((mm & cons & (ytr == 0)).sum()), path=cond)
		if raw: rec.update({f"{k}_jacc": float((mm & h).sum() / (mm | h).sum()) for k, h in raw.items()}, **{f"leaf_in_{k}": float((mm & h).sum() / mm.sum()) for k, h in raw.items()})
		rec["stratum"] = rec["err_share"] >= 10 and rec["lift_parent"] >= 1.5; L(step="subleaf", **rec)
		if rec["stratum"]: out[f"{lf}.{sn}"] = dict(path=tp_path if False else None, rec=rec)
		if rec["stratum"]: np.save(f"{OUT}/auto_{TAG}_v2_mask_{lf}_{sn}.npy", mm)
print("done", flush=True)
