"""RF raw on VAL with the IDS-53 train_only top-20 / top-25 lists (same protocol as data_probe (c)). TEST never read."""
import sys, json, time
sys.path.insert(0, "/Users/lacg/wnn/scripts"); sys.path.insert(0, "/Users/lacg/wnn/src/wnn")
import numpy as np, pandas as pd
import verify_ids_baselines as V
from datasets import load_dataset
from sklearn.ensemble import RandomForestClassifier
rk = json.load(open("/Users/lacg/wnn/src/wnn/ids/feature_rankings/train_only_v1/unsw-nb15_random_3way.json"))
order = [r["feature"] for r in rk["ranking"]]
lab = np.load("/Users/lacg/wnn/logs/ids/ids77/val_labels.npz"); yb = lab["y_bin"]; yv = lab["y_multi"]
names = json.load(open("/Users/lacg/wnn/logs/ids/ids77/meta.json"))["names"]; FUZ = names.index("Fuzzers")
ds = load_dataset(V.HF_REPOS["unsw"], "random_3way"); tr = ds["train"].to_pandas(); va = ds["validation"].to_pandas()
out = open("/Users/lacg/wnn/logs/ids/ids_e_gap/rf_lists.jsonl", "a")
for tag, cols in (("train_only_top20", order[:20]), ("train_only_top25", order[:25])):
	cats = {c: pd.Categorical(tr[c]).categories for c in cols if not pd.api.types.is_numeric_dtype(tr[c])}
	def mat(df):
		d = df[cols].copy()
		for c, lv in cats.items(): d[c] = pd.Categorical(d[c], categories=lv).codes
		return np.nan_to_num(d.values.astype(np.float32), nan=-1)
	Xtr, Xva = mat(tr), mat(va)
	for seed in (20421, 20422, 20423):
		m = RandomForestClassifier(n_estimators=100, n_jobs=3, random_state=seed).fit(Xtr, tr["label"].values)
		pv = m.predict_proba(Xva)[:, 1]; thr = V._val_threshold(yb, pv); f1, fpr, acc, cm = V._score(yb, pv, thr)
		r = dict(model=f"rf_{tag}", seed=seed, val_f1=f1 * 100, val_fpr=fpr * 100, fuz_rec=float((pv >= thr)[yv == FUZ].mean() * 100))
		print(json.dumps(r), flush=True); out.write(json.dumps(r) + "\n"); out.flush()
