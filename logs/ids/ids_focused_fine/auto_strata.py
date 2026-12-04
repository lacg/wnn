"""PART B: automatic strata on TRAIN only (no human, deterministic). argv: tag flow1,flow2,flow3 (E genomes; settings
of flow1). TEST and VAL are never read here (fold evaluators hold only TRAIN rows).
1. OOF: 5-fold stratified CV (seed 0, on y_train_multi) of each E genome in Rust (train 4 folds, export the 5th).
   Pooled OOF margin -> macro-F1-optimal tau on TRAIN -> error rows. Consensus error = wrong in >= 2 of 3 genomes.
2. Tree: depth <= 3, class_weight balanced, min_samples_leaf = 0.1 % of TRAIN, on the 20 encoded features as cut
   buckets (bucket = number of set thermometer bits, so splits are cut thresholds), target = consensus error.
3. Strata = leaves holding >= X % of the errors (X = 10) with error-rate lift >= 5 over TRAIN.
4. Per stratum: positive = attack categories covering >= 50 % of its error-FN (else all attacks), negative = normal.
   In-stratum RF (200 trees) on bucket features minus the path features -> top-3 features; bucket-RF split gain on
   those 3 -> bits carrying 80 % of each feature's gain (IDS-86 p1b rule). Anchor = every bit of the path features."""
import sys, json, gc, dataclasses, hashlib, time
sys.path.insert(0, "/Users/lacg/wnn/logs/ids/ids_abstain_gates")
import numpy as np, pandas as pd
from common import H, db, FACTORY
from wnn.ram.strategies.connectivity.adaptive_cluster import ClusterGenome
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
OUT = "/Users/lacg/wnn/logs/ids/ids_focused_fine"; TAG = sys.argv[1]; FLOWS = [int(x) for x in sys.argv[2].split(",")]
log = open(f"{OUT}/auto_{TAG}.jsonl", "w")
def L(**kw):
	s = json.dumps(kw, default=float); print(s, flush=True); log.write(s + "\n"); log.flush()
p = H.flow_params(db, FLOWS[0]); H.apply_production_env(p); s = H.settings_for(p)
ds = FACTORY.load(s); enc = ds.encoder; ranges = enc.feature_bit_ranges(); feats = list(enc.feature_names_)
ytr = np.asarray(ds.y_train_binary); ym = np.asarray(ds.y_train_multi); cats = list(ds.category_names); NORMAL = int(np.bincount(ym[ytr == 0]).argmax())
n = len(ytr); L(step="data", flow=FLOWS[0], split=s.split, n_train=n, attack=int(ytr.sum()), bits=int(ds.X_train.shape[1]), feats=feats)
Xb = ds.X_train.to_numpy_bool()
B = np.column_stack([Xb[:, ranges[c][0]:ranges[c][1]].sum(1) for c in feats]).astype(np.int32); del Xb; gc.collect()

def stored(f):
	gh = db.execute("select t.genome_hash from test_summaries t join experiments e on e.id=t.experiment_id where t.flow_id=? and e.phase_type='ga_neurons' "
		"and t.test_point='final' and t.genome_type='best_f1'", (f,)).fetchone()[0]
	return H.stored_genome(db, gh)
G = {f: stored(f) for f in FLOWS}
def f1opt(m, y):
	o = np.argsort(-m, kind="stable"); ms = m[o]; ys = y[o]; P = (y == 1).sum(); N = (y == 0).sum()
	tp = np.cumsum(ys == 1); fp = np.cumsum(ys == 0); last = np.r_[ms[1:] != ms[:-1], True]; tp, fp, thr = tp[last], fp[last], ms[last]; fn = P - tp; tn = N - fp
	f1 = (2 * tp / np.maximum(2 * tp + fp + fn, 1) + 2 * tn / np.maximum(2 * tn + fn + fp, 1)) / 2; i = int(np.argmax(f1))
	return float(thr[i]), float(f1[i] * 100), float(fp[i] / N * 100)
# 1. OOF
oof = {f: np.zeros(n) for f in FLOWS}; t0 = time.time()
for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(n), ym)):
	Xa = ds.X_train.row_subset(a); Xh = ds.X_train.row_subset(b)
	dsf = dataclasses.replace(ds, X_train=Xa, y_train_binary=ytr[a], y_train_multi=ym[a], X_test=Xh, y_test_binary=ytr[b], y_test_multi=ym[b],
		X_val=Xh, y_val_binary=ytr[b], y_val_multi=ym[b])
	ev = FACTORY._test(dsf, s, None)
	for f in FLOWS:
		sc = np.asarray(ev.export_neuron_outputs(G[f], partition="val", packed=True).scores, dtype=np.float64); assert len(sc) == len(b)
		oof[f][b] = sc[:, 1] - sc[:, 0]
	del ev, dsf, Xa, Xh; gc.collect(); L(step="fold", k=k, t=time.time() - t0)
err = {}
for f in FLOWS:
	tau, f1, fpr = f1opt(oof[f], ytr); pred = oof[f] >= tau; err[f] = pred != (ytr == 1)
	L(step="oof", flow=f, tau=tau, oof_f1=f1, oof_fpr=fpr, errors=int(err[f].sum()), fn=int((err[f] & (ytr == 1)).sum()), fp=int((err[f] & (ytr == 0)).sum()))
cons = (np.sum([err[f] for f in FLOWS], 0) >= 2); np.savez_compressed(f"{OUT}/auto_{TAG}_oof.npz", cons=cons, **{f"m{f}": oof[f] for f in FLOWS})
L(step="consensus", errors=int(cons.sum()), rate=float(cons.mean() * 100), fn=int((cons & (ytr == 1)).sum()), fp=int((cons & (ytr == 0)).sum()))

def thr_of(c, k):
	"""bucket >= k  <=>  raw >= thresholds[c][k-1]"""
	t = enc.thresholds_[c]; return float(t[k - 1]) if 1 <= k <= len(t) else None
def tree_strata(y_err, name, X_pct=10.0, lift_min=5.0):
	tr = DecisionTreeClassifier(max_depth=3, class_weight="balanced", min_samples_leaf=max(200, n // 1000), random_state=0).fit(B, y_err)
	t = tr.tree_; leaf = tr.apply(B); E = y_err.sum(); base = y_err.mean(); rows = []
	def paths(nd, cond):
		if t.children_left[nd] < 0: return {nd: cond}
		c = feats[t.feature[nd]]; k = int(np.floor(t.threshold[nd])) + 1   # bucket <= thr  <=> bucket < k
		out = paths(t.children_left[nd], cond + [(c, "<", k, thr_of(c, k))]); out.update(paths(t.children_right[nd], cond + [(c, ">=", k, thr_of(c, k))])); return out
	P = paths(0, [])
	for lf, cond in P.items():
		m = leaf == lf; e = int(y_err[m].sum())
		rows.append(dict(leaf=int(lf), rows=int(m.sum()), errors=e, err_share=e / E * 100, err_rate=float(y_err[m].mean() * 100), lift=float(y_err[m].mean() / base),
			attack_share=float(ytr[m].mean() * 100), path=cond))
	rows.sort(key=lambda r: -r["errors"])
	for r in rows: L(step="leaf", tree=name, **r)
	strata = [r for r in rows if r["err_share"] >= X_pct and r["lift"] >= lift_min]
	for x in (5.0, 10.0, 20.0): L(step="sensitivity", tree=name, X=x, strata=[r["leaf"] for r in rows if r["err_share"] >= x and r["lift"] >= lift_min])
	return tr, leaf, strata
tree, leaf, strata = tree_strata(cons, "consensus")
for f in FLOWS: tree_strata(err[f], f"genome{f}")
# hand S / T overlap when the dataset is UNSW (raw sttl / ct_state_ttl from the encoder buckets is exact only at cut
# points, so read the raw columns from HF TRAIN)
try:
	from datasets import load_dataset
	import verify_ids_baselines as V
	tr_raw = load_dataset(V.HF_REPOS["unsw"], s.split)["train"].to_pandas(); assert np.array_equal(tr_raw.label.values, ytr)
	HS = {"S": (tr_raw.sttl.values == 254) & (tr_raw.ct_state_ttl.values == 1), "T": (tr_raw.sttl.values == 254) & (tr_raw.ct_state_ttl.values == 2),
		"U": (tr_raw.sttl.values == 62) & (tr_raw.ct_state_ttl.values == 1)}
	for k, m in HS.items(): L(step="hand_region", region=k, rows=int(m.sum()), err_share=float(cons[m].sum() / cons.sum() * 100), err_rate=float(cons[m].mean() * 100))
	for r in strata:
		m = leaf == r["leaf"]
		L(step="overlap", leaf=r["leaf"], **{f"{k}_jaccard": float((m & h).sum() / (m | h).sum()) for k, h in HS.items()},
			**{f"{k}_in_leaf_share": float((m & h).sum() / max(h.sum(), 1)) for k, h in HS.items()}, **{f"leaf_in_{k}": float((m & h).sum() / m.sum()) for k, h in HS.items()})
	del tr_raw
except Exception as e:
	L(step="hand_region_skipped", why=str(e)[:200])
# 4. per-stratum pools
pools = {}
for r in strata:
	m = leaf == r["leaf"]; pathf = sorted(set(c for c, *_ in r["path"])); fn = cons & m & (ytr == 1)
	vc = pd.Series(ym[fn]).value_counts(); cum = vc.cumsum() / vc.sum(); hard = vc.index[: int((cum < .5).sum()) + 1].tolist() if len(vc) else []
	pos = m & np.isin(ym, hard) if hard else m & (ytr == 1); neg = m & (ytr == 0)
	if pos.sum() < 50 or neg.sum() < 50:
		L(step="stratum_skip", leaf=r["leaf"], pos=int(pos.sum()), neg=int(neg.sum())); continue
	mm = pos | neg; y = pos[mm].astype(int); cand = [j for j, c in enumerate(feats) if c not in pathf]
	rf = RandomForestClassifier(n_estimators=200, n_jobs=4, random_state=20421).fit(B[mm][:, cand], y)
	imp = sorted(zip([feats[j] for j in cand], rf.feature_importances_), key=lambda x: -x[1]); top3 = [c for c, _ in imp[:3]]
	Xs = np.column_stack([B[mm][:, feats.index(c)] for c in top3]); rf3 = RandomForestClassifier(n_estimators=200, n_jobs=4, random_state=20421).fit(Xs, y); acc = {}
	for est in rf3.estimators_:
		tt = est.tree_
		for nd in range(tt.node_count):
			fi = tt.feature[nd]
			if fi < 0: continue
			l, rr = tt.children_left[nd], tt.children_right[nd]
			gain = tt.weighted_n_node_samples[nd] * tt.impurity[nd] - tt.weighted_n_node_samples[l] * tt.impurity[l] - tt.weighted_n_node_samples[rr] * tt.impurity[rr]
			k = int(np.floor(tt.threshold[nd])) + 1; c = top3[fi]; bit = ranges[c][0] + k - 1; acc[(c, bit)] = acc.get((c, bit), 0) + gain
	sep = {}
	for c in top3:
		d = sorted([(b_, g) for (cc, b_), g in acc.items() if cc == c], key=lambda x: -x[1]); tot = sum(g for _, g in d); cum = 0; keep = []
		for b_, g in d:
			keep.append(int(b_)); cum += g
			if cum >= .8 * tot: break
		sep[c] = keep
	anchor = sorted(b_ for c in pathf for b_ in range(*ranges[c])); pool = sorted(set(b_ for v in sep.values() for b_ in v) | set(anchor))
	h = hashlib.sha256(",".join(map(str, pool)).encode()).hexdigest()[:16]
	pools[str(r["leaf"])] = dict(path=r["path"], err_share=r["err_share"], hard=[cats[i] for i in hard], pos=int(pos.sum()), neg=int(neg.sum()),
		imp_top6=[(c, round(float(v), 3)) for c, v in imp[:6]], top3=top3, sep=sep, anchor=anchor, pool=pool, pool_hash=h)
	L(step="stratum_pool", leaf=r["leaf"], **{k: v for k, v in pools[str(r["leaf"])].items() if k not in ("pool",)}, pool_size=len(pool))
json.dump(pools, open(f"{OUT}/auto_{TAG}_pools.json", "w"), indent=1, default=float)
import pickle; pickle.dump(dict(tree=tree, feats=feats, ranges=ranges), open(f"{OUT}/auto_{TAG}_tree.pkl", "wb"))
print("done", flush=True)
