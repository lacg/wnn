"""Re-derive the S and T separating-bit pools with rfgain80_v1 (bucket-RF split gain on TRAIN-stratum rows, Fuzzers vs
normal, 200 trees seed 20421; per feature the bits holding 80 % of its gain + the crossing bit) on the IDS-85/86 feature
sets, compare to the stored pools, print sha256[:16] hashes. TRAIN only."""
import sys, json, hashlib
sys.path.insert(0, "/Users/lacg/wnn/scripts")
import numpy as np, pandas as pd
import verify_ids_baselines as V
from datasets import load_dataset
from sklearn.ensemble import RandomForestClassifier
FZ = "/Users/lacg/wnn/logs/ids/ids_fuzzers"; FS = "/Users/lacg/wnn/logs/ids/ids_fuzzers_s"; OS = "/Users/lacg/wnn/logs/ids/ids_outside_s"
E = json.load(open(f"{FZ}/cutE_encoder.json"))
tr = load_dataset(V.HF_REPOS["unsw"], "random_3way")["train"].to_pandas(); cat = tr["attack_cat"].fillna("Normal").astype(str).str.strip().values
def cv(c):
	if c in E["rank_maps"]:
		rm = E["rank_maps"][c]; return tr[c].astype(str).map(rm["ranks"]).astype(float).fillna(rm["unseen"]).values
	return np.nan_to_num(tr[c].values.astype(np.float64), nan=-1)
def rfgain80(M, feats):
	F = M & (cat == "Fuzzers"); N = M & (tr.label.values == 0); m = F | N; y = F[m].astype(int)
	Xb = np.column_stack([np.searchsorted(np.asarray(E["thresholds"][c]), cv(c)[m], side="right") for c in feats])
	rf = RandomForestClassifier(n_estimators=200, n_jobs=4, random_state=20421).fit(Xb, y); acc = {}
	for t in rf.estimators_:
		tt = t.tree_
		for nd in range(tt.node_count):
			f = tt.feature[nd]
			if f < 0: continue
			l, r = tt.children_left[nd], tt.children_right[nd]
			g = tt.weighted_n_node_samples[nd] * tt.impurity[nd] - tt.weighted_n_node_samples[l] * tt.impurity[l] - tt.weighted_n_node_samples[r] * tt.impurity[r]
			k = int(np.floor(tt.threshold[nd])) + 1; c = feats[f]; acc[(c, E["ranges"][c][0] + k - 1)] = acc.get((c, E["ranges"][c][0] + k - 1), 0) + g
	df = pd.DataFrame([dict(feat=a[0], bit=a[1], g=g) for a, g in sorted(acc.items(), key=lambda x: -x[1])]); keep = {}
	for c in feats:
		d = df[df.feat == c].copy(); d["cumf"] = d.g.cumsum() / d.g.sum(); keep[c] = d[d.cumf <= .8].bit.tolist() + [int(d[d.cumf > .8].bit.iloc[0])]
	return keep
H = lambda b: hashlib.sha256(",".join(map(str, sorted(b))).encode()).hexdigest()[:16]
TTL = [b for c in ("sttl", "ct_state_ttl", "dttl") for b in range(*E["ranges"][c])]
flat = lambda js: sorted(set(b for s in js.values() for c in s.values() for b in c))
for name, M, sets, stored in (("S", (tr.sttl.values == 254) & (tr.ct_state_ttl.values == 1), {"raw_k3": ["sbytes", "Spkts", "ct_srv_dst"], "cutE_k3": ["sbytes", "ct_srv_dst", "smeansz"]}, f"{FS}/p1d_sepbits.json"),
		("T", (tr.sttl.values == 254) & (tr.ct_state_ttl.values == 2), json.load(open(f"{OS}/p1b_T_sepbits.json")), f"{OS}/p1b_T_sepbits.json")):
	if name == "T": sets = {k: list(v.keys()) for k, v in sets.items()}
	new = {k: rfgain80(M, v) for k, v in sets.items()}; nb = flat(new); ob = flat(json.load(open(stored)))
	print(json.dumps(dict(pool=name, feature_sets=sets, rederived=len(nb), stored=len(ob), identical=nb == ob, sep_hash=H(ob),
		with_ttl=len(set(ob) | set(TTL)), with_ttl_hash=H(set(ob) | set(TTL)))), flush=True)
