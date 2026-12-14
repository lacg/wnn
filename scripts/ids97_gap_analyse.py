"""IDS-97 analysis of an ids97_gap_dump.py npz (counting / curve statistics only; no RAM lookup).

	python scripts/ids97_gap_analyse.py /tmp/ids97/7741.npz
"""

import sys

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve


def macro_f1(y, pred):
	return f1_score(y, pred, average="macro")


def cell(y, pred):
	fp = int(np.sum((y == 0) & (pred == 1)))
	fn = int(np.sum((y == 1) & (pred == 0)))
	return 100 * macro_f1(y, pred), 100 * fp / max(1, np.sum(y == 0)), fp, fn


def val_threshold_f1(y, p, grid):
	best = max(grid, key=lambda t: macro_f1(y, (p >= t).astype(int)))
	return best


def tpr_at(y, s, fprs):
	f, t, _ = roc_curve(y, s)
	return [100 * float(np.interp(x / 100, f, t)) for x in fprs]


def main():
	d = np.load(sys.argv[1], allow_pickle=True)
	y, yv = d["y_test"], d["y_val"]
	st, sv = d["scores_test"], d["scores_val"]
	m_t, m_v = st[:, 1] - st[:, 0], sv[:, 1] - sv[:, 0]
	tau = float(d["tau_val_cal"])
	# The Rust benign-margin decode: attack iff s_attack - s_benign > tau (reproduces the stored confusion)
	pred_w = (m_t > tau).astype(int)
	pred_w2 = (m_t >= tau).astype(int)
	print(f"tau {tau:.5f}; WNN val_cal reproduce: {cell(y, pred_w)} alt {cell(y, pred_w2)}")
	pred_w0 = (m_t >= 0).astype(int)
	print(f"WNN fixed0 (m>=0): {cell(y, pred_w0)}")
	have_rf = "rf_test" in d
	if have_rf:
		pt, pv = d["rf_test"], d["rf_val"]
		thr = val_threshold_f1(yv, pv, np.arange(0.05, 0.96, 0.01))
		pred_r = (pt >= thr).astype(int)
		print(f"RF val thr {thr:.2f}: TEST {cell(y, pred_r)}")

	print("\n== curves on TEST (diagnostic) ==")
	fprs = [0.5, 1, 2, 3, 5, 7, 9.5, 15]
	rows = [("WNN margin", m_t)] + ([("RF prob", d["rf_test"])] if have_rf else [])
	print("model      | ROC-AUC | AP(attack) | AP(benign) | TPR % at FPR " + " ".join(f"{x}%" for x in fprs))
	for name, s in rows:
		print(f"{name:<10} | {roc_auc_score(y, s):.5f} | {average_precision_score(y, s):.5f} | "
			f"{average_precision_score(1 - y, -s):.5f} | " + " ".join(f"{v:.2f}" for v in tpr_at(y, s, fprs)))
	# best achievable macro F1 on TEST over all thresholds (oracle, diagnostic only)
	for name, s in rows:
		qs = np.unique(np.quantile(s, np.linspace(0.005, 0.5, 400)))
		best = max(((macro_f1(y, (s >= q).astype(int)), q) for q in qs))
		print(f"{name:<10} oracle-threshold TEST macro F1 {100 * best[0]:.3f} -> {cell(y, (s >= best[1]).astype(int))}")

	print("\n== WNN score granularity / evidence ==")
	print(f"distinct TEST margins {len(np.unique(m_t))}; ties at the val_cal cut {int(np.sum(np.isclose(m_t, -tau)))}")
	both0 = (st[:, 0] == 0) & (st[:, 1] == 0)
	for c, nm in ((0, "benign"), (1, "attack")):
		mask = y == c
		print(f"{nm:>6} rows: mean s_benign {st[mask, 0].mean():.4f} s_attack {st[mask, 1].mean():.4f}; "
			f"both scores 0: {100 * both0[mask].mean():.3f}% ; s_attack==0 {100 * (st[mask, 1] == 0).mean():.2f}% "
			f"s_benign==0 {100 * (st[mask, 0] == 0).mean():.2f}%")
	npc = d["npc"]
	cells = d["cells_test"]
	tb = cells[:, :npc[0]] == 1
	ta = cells[:, npc[0]:] == 1
	print(f"per-row TRUE fraction (TEST): benign-cluster neurons {tb.mean():.4f}, attack-cluster {ta.mean():.4f}")
	for c, nm in ((0, "benign"), (1, "attack")):
		mask = y == c
		print(f"  {nm} rows: benign-cluster TRUE frac {tb[mask].mean():.4f}, attack-cluster TRUE frac {ta[mask].mean():.4f}")

	print("\n== occupancy (trained units) ==")
	uk, uc, uh = d["unit_keys"], d["unit_cluster"], d["unit_hist"]
	ntr = d["y_train"]
	for c, nm in ((0, "benign"), (1, "attack")):
		k = uk[uc == c]
		print(f"{nm} cluster: {len(k)} units, keys/unit mean {k.mean():.0f} median {np.median(k):.0f} "
			f"min {k.min()} max {k.max()}; class train rows {int(np.sum(ntr == c))}; cell hist {uh[uc == c].sum(axis=0).tolist()}")

	print("\n== per attack family (TEST) ==")
	names = list(d["category_names"])
	ymc = d["ymc_test"]
	hdr = "family        | support | WNN valcal recall | WNN fixed0 recall | RF recall | WNN FN | RF FN | AUC(fam vs benign) WNN / RF"
	print(hdr)
	ben = y == 0
	for k, nm in enumerate(names):
		mask = ymc == k
		if not mask.any():
			continue
		r_w = 100 * pred_w[mask].mean() if k else 100 * (1 - pred_w[mask].mean())
		r_w0 = 100 * pred_w0[mask].mean() if k else 100 * (1 - pred_w0[mask].mean())
		r_r = (100 * pred_r[mask].mean() if k else 100 * (1 - pred_r[mask].mean())) if have_rf else float("nan")
		fn_w = int(np.sum(pred_w[mask] == 0)) if k else int(np.sum(pred_w[mask] == 1))
		fn_r = (int(np.sum(pred_r[mask] == 0)) if k else int(np.sum(pred_r[mask] == 1))) if have_rf else -1
		auc = ""
		if k:
			sel = mask | ben
			yy = (ymc[sel] == k).astype(int)
			auc = f"{roc_auc_score(yy, m_t[sel]):.4f}" + (f" / {roc_auc_score(yy, d['rf_test'][sel]):.4f}" if have_rf else "")
		print(f"{nm[:13]:<13} | {int(mask.sum()):>7} | {r_w:7.2f} | {r_w0:7.2f} | {r_r:7.2f} | {fn_w:>6} | {fn_r:>6} | {auc}")

	print("\n== connectivity vs RF importance (per feature) ==")
	bf, fn_ = d["bit_feature"], list(d["feat_names"])
	conn = d["connections"]
	conn = conn[conn >= 0]
	use = np.bincount(bf[conn], minlength=len(fn_)) / len(conn)
	width = np.bincount(bf, minlength=len(fn_))
	imp = np.bincount(bf, weights=d["rf_importance"], minlength=len(fn_)) if have_rf else np.zeros(len(fn_))
	order = np.argsort(-imp)
	print("feature          | bits | WNN conn share % | RF importance % | WNN share / bit-share")
	for i in order:
		print(f"{fn_[i][:16]:<16} | {width[i]:>4} | {100 * use[i]:6.2f} | {100 * imp[i]:6.2f} | {use[i] / (width[i] / len(bf)):.2f}")
	# Which bits RF leans on, within the top features
	if have_rf:
		top = np.argsort(-d["rf_importance"])[:25]
		cnt = np.bincount(conn, minlength=len(bf))
		print("top-25 RF bits: (feature, bit-in-feature, RF imp %, #WNN connections)")
		starts = {i: int(np.where(bf == i)[0][0]) for i in range(len(fn_))}
		print("; ".join(f"({fn_[bf[b]]},{b - starts[bf[b]]},{100 * d['rf_importance'][b]:.2f},{cnt[b]})" for b in top))
		print(f"WNN connections on RF top-25 bits: {cnt[top].sum()} of {len(conn)} ({100 * cnt[top].sum() / len(conn):.2f}%); "
			f"uniform expectation {100 * 25 / len(bf):.2f}%")


if __name__ == "__main__":
	main()
