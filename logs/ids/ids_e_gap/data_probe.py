"""E-vs-RF gap (30/11/2026): VAL-only data probes. TEST is never read.
(a) per-row error overlap WNN E GA (IDS-77 VAL margins) vs RF raw (IDS-77 VAL probabilities)
(b) exact-duplicate structure: VAL rows whose raw top-20 vector also occurs in TRAIN; recall per model on twin vs no-twin rows
(c) RF on all non-identifier features vs top-20 (same TRAIN, VAL F1 at the F1-optimal VAL threshold)"""
import sys, json, time
sys.path.insert(0, "/Users/lacg/wnn/scripts")
import numpy as np, pandas as pd
import verify_ids_baselines as V
from datasets import load_dataset
from sklearn.ensemble import RandomForestClassifier

I77 = "/Users/lacg/wnn/logs/ids/ids77"; OUT = "/Users/lacg/wnn/logs/ids/ids_e_gap"
lab = np.load(f"{I77}/val_labels.npz"); meta = json.load(open(f"{I77}/meta.json")); names = meta["names"]
yv = lab["y_multi"]; yb = lab["y_bin"]; FUZ = names.index("Fuzzers")
recs = {(r["flow"], r["phase"]): r for r in map(json.loads, open(f"{I77}/wnn_val_diag.jsonl"))}
rf_thr = {json.loads(l)["seed"]: json.loads(l)["thr"] for l in open(f"{I77}/rf_val_cat.jsonl") if '"rf_raw"' in l}
res = {}

# (a) overlap
wpred = {}
for f in (7591, 7592, 7593):
	z = np.load(f"{I77}/val_{f}_ga_neurons.npz"); wpred[f] = z["margin"] >= recs[(f, "ga_neurons")]["tau"]
rpred = {s: np.load(f"{I77}/pv_rf_raw_{s}.npy") >= rf_thr[s] for s in (20421, 20422, 20423)}
A = yb == 1; Nn = yb == 0
ov = []
for (f, s) in zip((7591, 7592, 7593), (20421, 20422, 20423)):
	w, r = wpred[f], rpred[s]
	row = dict(flow=f, rf_seed=s,
		fn_both=int((A & ~w & ~r).sum()), fn_wnn_only=int((A & ~w & r).sum()), fn_rf_only=int((A & w & ~r).sum()),
		fp_both=int((Nn & w & r).sum()), fp_wnn_only=int((Nn & w & ~r).sum()), fp_rf_only=int((Nn & ~w & r).sum()))
	row["wnn_only_by_cat"] = {names[c]: int((A & ~w & r & (yv == c)).sum()) for c in np.unique(yv[A])}
	row["rf_only_by_cat"] = {names[c]: int((A & w & ~r & (yv == c)).sum()) for c in np.unique(yv[A])}
	ov.append(row); print(json.dumps(row), flush=True)
# consensus: rows missed by all 3 WNN vs all 3 RF
w_all = ~wpred[7591] & ~wpred[7592] & ~wpred[7593]; r_all = ~rpred[20421] & ~rpred[20422] & ~rpred[20423]
w_any = ~wpred[7591] | ~wpred[7592] | ~wpred[7593]; r_any = ~rpred[20421] | ~rpred[20422] | ~rpred[20423]
res["overlap"] = ov
res["consensus"] = dict(fn_all3_wnn=int((A & w_all).sum()), fn_all3_rf=int((A & r_all).sum()),
	fn_all3_both=int((A & w_all & r_all).sum()), fn_wnn_all3_rf_none=int((A & w_all & ~r_any).sum()),
	fn_rf_all3_wnn_none=int((A & r_all & ~w_any).sum()))
print(json.dumps(res["consensus"]), flush=True)

# (b) duplicates on raw top-20
ds = load_dataset(V.HF_REPOS["unsw"], "random_3way")
tr = ds["train"].to_pandas(); va = ds["validation"].to_pandas()
assert np.array_equal(va["label"].values, yb)
top = list(V.TOP20["unsw"])
def keys(df, cols):
	return pd.util.hash_pandas_object(df[cols].astype(str), index=False).values
for tag, cols in (("top20", top),):
	kt = keys(tr, cols); kv = keys(va, cols)
	g = pd.DataFrame({"k": kt, "y": tr["label"].values}).groupby("k")["y"].agg(["sum", "count"])
	m = pd.DataFrame({"k": kv}).join(g, on="k")
	cnt = m["count"].fillna(0).values; att = m["sum"].fillna(0).values
	twin = cnt > 0; share = np.where(twin, att / np.maximum(cnt, 1), np.nan)
	out = dict(cols=tag, val_rows_with_train_twin=float(twin.mean()), attack_rows_with_twin=float(twin[A].mean()),
		benign_rows_with_twin=float(twin[Nn].mean()), fuzzers_with_twin=float(twin[yv == FUZ].mean()))
	# label-conflict floor: attack VAL rows whose TRAIN twins are majority benign; benign VAL rows with majority-attack twins
	out["attack_twin_majority_benign"] = int((A & twin & (share < 0.5)).sum())
	out["fuzzers_twin_majority_benign"] = int(((yv == FUZ) & twin & (share < 0.5)).sum())
	out["benign_twin_majority_attack"] = int((Nn & twin & (share >= 0.5)).sum())
	# recall per model on twin vs no-twin attack rows, Fuzzers
	for lbl, mask in (("attack", A), ("fuzzers", yv == FUZ)):
		for tw, tm in (("twin", twin), ("notwin", ~twin)):
			mm = mask & tm
			out[f"{lbl}_{tw}_n"] = int(mm.sum())
			out[f"{lbl}_{tw}_recall_wnn"] = float(np.mean([wpred[f][mm].mean() for f in wpred]) * 100)
			out[f"{lbl}_{tw}_recall_rf"] = float(np.mean([rpred[s][mm].mean() for s in rpred]) * 100)
	# FP on benign by twin
	for tw, tm in (("twin", twin), ("notwin", ~twin)):
		mm = Nn & tm
		out[f"benign_{tw}_n"] = int(mm.sum())
		out[f"benign_{tw}_fp_wnn"] = float(np.mean([wpred[f][mm].sum() for f in wpred]))
		out[f"benign_{tw}_fp_rf"] = float(np.mean([rpred[s][mm].sum() for s in rpred]))
	# Bayes-on-twins: predict attack iff TRAIN twin share >= 0.5 (twins only)
	out["fuzzers_twin_share_q"] = np.nanquantile(share[(yv == FUZ) & twin], [.1, .25, .5, .75, .9]).round(3).tolist()
	res[f"dups_{tag}"] = out; print(json.dumps(out), flush=True)
	np.save(f"{OUT}/val_twin_share_{tag}.npy", share.astype(np.float32)); np.save(f"{OUT}/val_twin_count_{tag}.npy", cnt.astype(np.int32))

# (c) RF on all non-identifier features
drop = {"srcip", "dstip", "sport", "dsport", "Stime", "Ltime", "attack_cat", "label"}
allf = [c for c in tr.columns if c not in drop]
def mat(df, cols, cats):
	d = df[cols].copy()
	for c, lv in cats.items():
		d[c] = pd.Categorical(d[c], categories=lv).codes
	return np.nan_to_num(d.values.astype(np.float32), nan=-1, posinf=-1, neginf=-1)
for tag, cols in (("all%d" % len(allf), allf), ("top20", top)):
	cats = {c: pd.Categorical(tr[c]).categories for c in cols if not pd.api.types.is_numeric_dtype(tr[c])}
	Xtr = mat(tr, cols, cats); Xva = mat(va, cols, cats)
	for seed in (20421, 20422, 20423):
		t0 = time.time(); m = RandomForestClassifier(n_estimators=100, n_jobs=3, random_state=seed).fit(Xtr, tr["label"].values)
		pv = m.predict_proba(Xva)[:, 1]; thr = V._val_threshold(yb, pv); f1, fpr, acc, cm = V._score(yb, pv, thr)
		pred = pv >= thr
		r = dict(model=f"rf_{tag}", seed=seed, thr=thr, val_f1=f1 * 100, val_fpr=fpr * 100, fuz_rec=float(pred[yv == FUZ].mean() * 100),
			cm=[int(c) for c in cm], fit_s=round(time.time() - t0, 1))
		if tag != "top20":
			r["top_imp"] = sorted(zip(cols, map(float, m.feature_importances_)), key=lambda x: -x[1])[:12]
		res.setdefault("rf_features", []).append(r); print(json.dumps(r), flush=True)
		del m
json.dump(res, open(f"{OUT}/data_probe.json", "w"), indent=1)
