"""PART B graft (VAL read; pools from TRAIN only). argv: var:W:q (the frozen S point). Auto strata from rule v1 (coarse
tree leaf) and v2 (one refinement). Per stratum, rule rfgain80_v1 on TRAIN: positive = attack categories covering
>= 50 % of the stratum's OOF FN, negative = normal; RF (200 trees, seed 20421) on cut buckets minus the path features
-> top-3 features; bucket-RF split gain -> bits holding 80 % of each feature's gain. Anchor = the path-cut bits (the
bit encoding each path condition bucket>=k); every auto neuron holds ALL anchor bits + W - |anchor| distinct pool bits.
Grafted exactly like the hand S graft (keyed Rust columns, same E drop order, same variants)."""
import sys, json, pickle, hashlib
sys.path.insert(0, "/Users/lacg/wnn/logs/ids/ids_focused_fine")
import numpy as np, pandas as pd
from lib_fine import *
from sklearn.ensemble import RandomForestClassifier
OUT = "/Users/lacg/wnn/logs/ids/ids_focused_fine"; V_, W_, Q_ = sys.argv[1].split(":"); W_, Q_ = int(W_), int(Q_)
log = open(f"{OUT}/graft_auto.jsonl", "a")
def L(**kw):
	s = json.dumps(kw, default=float); print(s, flush=True); log.write(s + "\n"); log.flush()
D = Data(); ds = D.dataset; ytr = np.asarray(ds.y_train_binary); ym = np.asarray(ds.y_train_multi); cats = list(ds.category_names)
tp = pickle.load(open(f"{OUT}/auto_unswr_tree.pkl", "rb")); feats, ranges, tree = tp["feats"], tp["ranges"], tp["tree"]
B = np.load(f"{OUT}/auto_unswr_buckets.npy"); cons = np.load(f"{OUT}/auto_unswr_oof.npz")["cons"]
v2 = [json.loads(l) for l in open(f"{OUT}/auto_unswr_v2.jsonl") if '"stratum": true' in l]
v1 = [json.loads(l) for l in open(f"{OUT}/auto_unswr.jsonl") if '"stratum_pool"' in l]
STRATA = {f"v1_leaf{r['leaf']}": (tree.apply(B) == r["leaf"], r["path"]) for r in v1}
for r in v2: STRATA[f"v2_{r['parent']}.{r['sub']}"] = (np.load(f"{OUT}/auto_unswr_v2_mask_{r['parent']}_{r['sub']}.npy"), v1[0]["path"] + r["path"])
def rfgain80(m, path):
	pathf = sorted(set(c for c, *_ in path)); fn = cons & m & (ytr == 1); vc = pd.Series(ym[fn]).value_counts(); cum = vc.cumsum() / vc.sum()
	hard = vc.index[: int((cum < .5).sum()) + 1].tolist(); pos = m & np.isin(ym, hard); neg = m & (ytr == 0); mm = pos | neg; y = pos[mm].astype(int)
	cand = [j for j, c in enumerate(feats) if c not in pathf]
	imp = RandomForestClassifier(n_estimators=200, n_jobs=4, random_state=20421).fit(B[mm][:, cand], y).feature_importances_
	top3 = [feats[cand[j]] for j in np.argsort(-imp)[:3]]
	rf = RandomForestClassifier(n_estimators=200, n_jobs=4, random_state=20421).fit(np.column_stack([B[mm][:, feats.index(c)] for c in top3]), y); acc = {}
	for est in rf.estimators_:
		t = est.tree_
		for nd in range(t.node_count):
			fi = t.feature[nd]
			if fi < 0: continue
			l, r = t.children_left[nd], t.children_right[nd]
			g = t.weighted_n_node_samples[nd] * t.impurity[nd] - t.weighted_n_node_samples[l] * t.impurity[l] - t.weighted_n_node_samples[r] * t.impurity[r]
			k = int(np.floor(t.threshold[nd])) + 1; acc[(top3[fi], ranges[top3[fi]][0] + k - 1)] = acc.get((top3[fi], ranges[top3[fi]][0] + k - 1), 0) + g
	sep = []
	for c in top3:
		d = sorted([(b, g) for (cc, b), g in acc.items() if cc == c], key=lambda x: -x[1]); tot = sum(g for _, g in d); cum = 0
		for b, g in d:
			sep.append(int(b)); cum += g
			if cum >= .8 * tot: break
	anchor = sorted(set(ranges[c][0] + k - 1 for c, _, k, _ in path))
	return dict(hard=[cats[h] for h in hard], top3=top3, sep=sorted(set(sep)), anchor=anchor, pos=int(pos.sum()), neg=int(neg.sum()))
POOLS = {}
for name, (m, path) in STRATA.items():
	r = rfgain80(m, path); pool = np.array(sorted(set(r["sep"]) | set(r["anchor"])))
	h = hashlib.sha256(",".join(map(str, pool.tolist())).encode()).hexdigest()[:16]
	POOLS[name] = (pool, np.array(r["anchor"]))
	L(step="auto_pool", stratum=name, rows=int(m.sum()), err_share=float(cons[m].sum() / cons.sum() * 100), path=path, **{k: v for k, v in r.items() if k != "sep"},
		n_sep=len(r["sep"]), pool_size=len(pool), pool_hash=h, overlap_hand_S=len(set(pool.tolist()) & set(POOL_S.tolist())), overlap_hand_T=len(set(pool.tolist()) & set(POOL_T.tolist())),
		sep_by_feat={c: int(sum((b >= ranges[c][0]) & (b < ranges[c][1]) for b in r["sep"])) for c in r["top3"]})
def draw_anchor_all(rng, pool, anchor, n, W):
	C = np.empty((n, W), np.int64)
	for i in range(n): C[i] = np.r_[anchor, rng.permutation(np.setdiff1d(pool, anchor))[: W - len(anchor)]]
	return C
ev = D.evaluator(); qset = sorted({Q_, Q_ + KT})
GA = {(nm, d): Group(ev, draw_anchor_all(np.random.default_rng(900000 + 10 * i + d), *POOLS[nm], 2 * (Q_ + KT), W_), Q_ + KT, W_, qset) for i, nm in enumerate(POOLS) for d in DRAWS}
GS = {d: Group(ev, s_draw(d), QMAX, W_, [Q_]) for d in DRAWS}; GT = {d: Group(ev, t_draw(d), KT, 80, [KT]) for d in DRAWS}
for f in E_FLOWS:
	E = EFull(ev, f); mb = combine([(np.column_stack([E.W[:, :E.npc[0]].sum(1, dtype=np.float64), E.W[:, E.npc[0]:].sum(1, dtype=np.float64)]), E.npc)]); rb = readout(D, mb)
	for d in DRAWS:
		o = E.order(f, d)
		arms = {"hand_S": [(GS[d], Q_)], "hand_S+T80": [(GS[d], Q_), (GT[d], KT)]}
		for nm in POOLS: arms[f"{nm}_q{Q_}"] = [(GA[(nm, d)], Q_)]; arms[f"{nm}_q{Q_ + KT}"] = [(GA[(nm, d)], Q_ + KT)]
		for arm, gl in arms.items():
			parts = [(g.sum[q], [q, q]) for g, q in gl]; cadd = sum(g.cells[q] for g, q in gl); kadd = sum(q for _, q in gl)
			keep = keep_equal_count(E, o, kadd) if V_ == "a" else keep_equal_cells(E, o, cadd); p = E.part(keep); m = combine([p] + parts); r = readout(D, m)
			L(step="point", flow=f, d=d, arm=arm, var=V_, W=W_, q=Q_, cells=int(p[2].sum() + cadd.sum()), f1=r["f1"], fpr=r["fpr"], r25=r["r25"], fuz_S=r["fuz_S"],
				dF1=r["f1"] - rb["f1"], dFPR=r["fpr"] - rb["fpr"])
print("done", flush=True)
