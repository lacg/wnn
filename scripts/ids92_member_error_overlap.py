"""Plane IDS-92: error diversity of the fixed-rule seed-ensemble members (read-only; no flow, no DB write).

Question (Luiz 04/12): the E1 ensemble (AB members 7675..7683, mean_score) does not beat its best member;
are the members' errors so correlated that averaging has nothing to cancel?

Members are loaded and retrained EXACTLY as the ensemble flow does (EnsembleMemberLoader.select with the
ensemble flow's own stored params, EnsembleScorer.train_members -> IdsEvaluatorFactory.create, Rust
score_multiclass_sets, the FIDELITY GATE: every stored TEST decode mode reproduced bit-for-bit).
Per-example labels at each member's OWN margin_val_cal operating point (τ fitted on VAL, as published):
ram_accelerator.multiclass_margin_predictions (Rust, ABI 29). Second gate: those predictions, scored by
Rust multiclass_metrics_from_predictions, reproduce the stored TEST margin_val_cal cell (and the VAL twin)
exactly. The all-member ensemble (mean_score, Rust decode) must reproduce flow 7691 / 7692's stored row.

Overlap statistics (error indicators, pairwise counts, Yule's Q / phi) are plain counting over those
Rust-made predictions. TEST is the read; VAL is printed for consistency only. No subset is selected.

	RAYON_NUM_THREADS=4 nice -n 15 python scripts/ids92_member_error_overlap.py --out /tmp/ids92_overlap.json
"""

import argparse
import gc
import json
import sqlite3
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from wnn.io import research_yaml as ry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ids57_abi_equivalence import apply_production_env  # noqa: E402

DB = "file:/Users/lacg/wnn/db/wnn.db?mode=ro"
API_BASE = "https://localhost:3000"
CHECKPOINTS = Path("/Users/lacg/wnn/checkpoints")
ENSEMBLE_FLOWS = {"E1": 7691, "GW1": 7692}
PARTS = ("test", "val")
CELL_KEYS = ("macro_f1", "benign_fpr", "acc")
TUPLE_FIELDS = ("mode", "tau", "ce", "acc", "macro_f1", "weighted_f1", "benign_fpr", "confusion", "precision",
	"recall", "f1s", "support")


def log(msg: str) -> None:
	print(msg, flush=True)


def ensemble_flow(db, flow_id: int) -> tuple[dict, dict]:
	"""(the ensemble flow's stored params, its stored all-member row's threshold_metadata)."""
	params = ry.loads(db.execute("select config_json from flows where id=?", (flow_id,)).fetchone()[0])["params"]
	row = db.execute("select threshold_metadata from test_summaries where flow_id=? and genome_type like 'ens_m5_%'",
		(flow_id,)).fetchall()
	if len(row) != 1:
		raise SystemExit(f"flow {flow_id}: {len(row)} ens_m5 rows (expected 1)")
	return params, ry.loads(row[0][0])


def entry(t) -> dict:
	return dict(zip(TUPLE_FIELDS, t))


def rust_metrics(accel, scores: np.ndarray, preds: np.ndarray, labels: np.ndarray, k: int, normal: int) -> dict:
	return entry(accel.multiclass_metrics_from_predictions(scores.ravel().tolist(), preds.astype(np.uint32).tolist(),
		labels.tolist(), k, normal, "predictions"))


def rust_predictions(accel, scores: np.ndarray, k: int, tau: float, normal: int) -> np.ndarray:
	return np.asarray(accel.multiclass_margin_predictions(scores.ravel().tolist(), k, tau, normal), dtype=np.int64)


def assert_cell(name: str, got: dict, want: dict) -> None:
	bad = [f"{k}: {got[k]!r} vs {want[k]!r}" for k in CELL_KEYS if got[k] != want[k]]
	if bad:
		raise SystemExit(f"PREDICTION GATE FAIL {name}: {bad}")


def member_predictions(accel, evaluator, member, ms, k: int, normal: int) -> dict:
	"""The member's own margin_val_cal labels on TEST and VAL, gated against its stored cells."""
	decoded = evaluator.decode_multiclass_scores(ms.scores["test"], ms.scores["train"], ms.scores["val"],
		ms.labels["test"], ms.labels["train"], ms.labels["val"])
	tau = decoded["modes"]["margin_val_cal"]["tau"]
	if tau != member.stored_modes["margin_val_cal"]["tau"]:
		raise SystemExit(f"flow {member.flow_id}: τ {tau!r} vs stored {member.stored_modes['margin_val_cal']['tau']!r}")
	preds = {p: rust_predictions(accel, ms.scores[p], k, tau, normal) for p in PARTS}
	assert_cell(f"{member.flow_id} TEST", rust_metrics(accel, ms.scores["test"], preds["test"], ms.labels["test"], k, normal),
		member.stored_modes["margin_val_cal"])
	assert_cell(f"{member.flow_id} VAL", rust_metrics(accel, ms.scores["val"], preds["val"], ms.labels["val"], k, normal),
		member.stored_modes["val_partition"]["margin_val_cal"])
	log(f"[gate] flow {member.flow_id}: per-example margin_val_cal labels reproduce stored TEST + VAL cells (τ {tau!r})")
	return {"flow": member.flow_id, "seed": member.seed, "tau": tau, "preds": preds,
		"test_cell": {k2: member.stored_modes["margin_val_cal"][k2] for k2 in CELL_KEYS}}


def ensemble_predictions(accel, evaluator, scores_list: list, labels: dict, k: int, normal: int, stored=None) -> dict:
	"""mean_score combine (EnsembleScorer.combine) + Rust decode; labels at the ensemble's VAL τ."""
	from wnn.ram.experiments.ensemble_scorer import EnsembleScorer
	mean = EnsembleScorer.combine(scores_list, "mean_score")
	decoded = evaluator.decode_multiclass_scores(mean["test"], mean["train"], mean["val"], labels["test"],
		labels["train"], labels["val"])
	cell = decoded["modes"]["margin_val_cal"]
	if stored is not None:
		assert_cell("ensemble TEST vs stored row", cell, stored["margin_val_cal"])
		if cell["tau"] != stored["margin_val_cal"]["tau"]:
			raise SystemExit("ensemble τ differs from the stored row")
	preds = {p: rust_predictions(accel, mean[p], k, cell["tau"], normal) for p in PARTS}
	assert_cell("ensemble TEST preds", rust_metrics(accel, mean["test"], preds["test"], labels["test"], k, normal), cell)
	return {"tau": cell["tau"], "preds": preds, "test_cell": {x: cell[x] for x in CELL_KEYS}, "mean": mean,
		"per_class_f1": {int(c): v["f1"] for c, v in cell["per_class"].items()}}   # stored keys are class indices ('0','1',...)


def class_names(evaluator, k: int, normal: int) -> list[str]:
	"""Names indexed by label. A binary evaluator still carries the dataset's multiclass category_names, so for
	k=2 those would mislabel the attack class (index 1 -> 'Analysis'); use Normal/Attack there."""
	names = list(evaluator._class_names) if evaluator._class_names else []
	if len(names) == k:
		return names
	if k == 2:
		return ["Normal" if c == normal else "Attack" for c in range(2)]
	return [str(c) for c in range(k)]


def train_set(accel, db, tag: str) -> tuple[dict, object]:
	"""Load + retrain one ensemble flow's members exactly as the worker does; per-example labels.
	-> (set, its last member's evaluator: the caller releases it before the next set is trained)."""
	from wnn.ram.experiments.dashboard_client import DashboardClient, DashboardClientConfig
	from wnn.ram.experiments.ensemble_member_loader import EnsembleMemberLoader
	from wnn.ram.experiments.ensemble_scorer import EnsembleScorer
	from wnn.ram.experiments.ensemble_settings import EnsembleSettings
	params, stored = ensemble_flow(db, ENSEMBLE_FLOWS[tag])
	apply_production_env(params)
	client = DashboardClient(DashboardClientConfig(base_url=API_BASE, verify_ssl=False), logger=lambda m: None)
	members = EnsembleMemberLoader(client, CHECKPOINTS, log).select(EnsembleSettings.from_params(params), params)
	evaluator, exported = EnsembleScorer(log).train_members(members)
	k, normal = exported[0].scores["test"].shape[1], int(evaluator._normal_class)
	names = class_names(evaluator, k, normal)
	out = {"tag": tag, "k": k, "normal": normal, "class_names": names, "labels": exported[0].labels,
		"members": [member_predictions(accel, evaluator, m, e, k, normal) for m, e in zip(members, exported)],
		"scores": exported}
	out["ensemble"] = ensemble_predictions(accel, evaluator, exported, out["labels"], k, normal, stored)
	log(f"[gate] {tag}: all-member ensemble reproduces flow {ENSEMBLE_FLOWS[tag]}'s stored margin_val_cal row")
	out["ensemble_scores"] = out["ensemble"].pop("mean")
	return out, evaluator


# ---------------------------------------------------------------- overlap statistics (counting only)

def pair_stats(a: np.ndarray, b: np.ndarray) -> dict:
	"""a, b: bool 'wrong' indicators. Yule's Q and phi on the 2x2 table (symmetric in wrong/correct)."""
	n11, n00 = float(np.sum(a & b)), float(np.sum(~a & ~b))
	n10, n01 = float(np.sum(a & ~b)), float(np.sum(~a & b))
	q_den = n11 * n00 + n10 * n01
	phi_den = np.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
	n = n11 + n00 + n10 + n01
	return {"double_fault": n11 / n, "q": (n11 * n00 - n10 * n01) / q_den if q_den else float("nan"),
		"phi": (n11 * n00 - n10 * n01) / phi_den if phi_den else float("nan"),
		"cond": n11 / (n11 + n10) if n11 + n10 else float("nan")}


def summarize_pairs(wrong: np.ndarray, preds: np.ndarray, idx_pairs) -> dict:
	rows = []
	for i, j in idx_pairs:
		s = pair_stats(wrong[i], wrong[j])
		s["disagree"] = float(np.mean(preds[i] != preds[j]))
		rows.append(s)
	return {key: (float(np.nanmean([r[key] for r in rows])), float(np.nanmin([r[key] for r in rows])),
		float(np.nanmax([r[key] for r in rows]))) for key in rows[0]}


def decision_view(preds: np.ndarray, y: np.ndarray, normal: int, kind: str) -> tuple[np.ndarray, np.ndarray]:
	"""(wrong indicators [m, n], decisions [m, n]) for 'class' (multiclass label) or 'binary' (attack?)."""
	if kind == "class":
		return preds != y[None, :], preds
	dec = preds != normal
	return dec != (y != normal)[None, :], dec


def overlap(preds: np.ndarray, ens: np.ndarray, y: np.ndarray, normal: int, kind: str, pairs) -> dict:
	wrong, dec = decision_view(preds, y, normal, kind)
	ens_wrong, _ = decision_view(ens[None, :], y, normal, kind)
	ens_wrong = ens_wrong[0]
	n_wrong = wrong.sum(axis=0)
	m = wrong.shape[0]
	shared = [float(np.sum(ens_wrong & wrong[i]) / max(1, ens_wrong.sum())) for i in range(m)]
	return {"n": int(y.size), "member_err": [float(w.mean()) for w in wrong], "ens_err": float(ens_wrong.mean()),
		"pairs": summarize_pairs(wrong, dec, pairs),
		"hist": [float(np.mean(n_wrong == c)) for c in range(m + 1)],
		"all_wrong": float(np.mean(n_wrong == m)), "any_wrong": float(np.mean(n_wrong >= 1)),
		"oracle_acc": float(np.mean(n_wrong < m)), "majority_wrong": float(np.mean(2 * n_wrong > m)),
		"ens_err_shared_with_member": shared,
		"ens_err_count": int(ens_wrong.sum()),
		"ens_fixed_vs_member": [int(np.sum(wrong[i] & ~ens_wrong)) for i in range(m)],
		"ens_new_vs_member": [int(np.sum(~wrong[i] & ens_wrong)) for i in range(m)]}


def benign_fp_overlap(preds: np.ndarray, ens: np.ndarray, y: np.ndarray, normal: int) -> dict:
	"""On BENIGN rows only: the false-positive indicator (flagged as attack) — what drives FPR."""
	mask = y == normal
	fp = preds[:, mask] != normal
	efp = ens[mask] != normal
	m, nfp = fp.shape[0], fp.sum(axis=0)
	return {"n_benign": int(mask.sum()), "member_fpr": [float(r.mean()) for r in fp], "ens_fpr": float(efp.mean()),
		"pairs": summarize_pairs(fp, fp, list(combinations(range(m), 2))),
		"all_fp": float(np.mean(nfp == m)), "any_fp": float(np.mean(nfp >= 1)), "hist": [float(np.mean(nfp == c)) for c in range(m + 1)]}


def per_class(preds: np.ndarray, ens: np.ndarray, y: np.ndarray, names: list, f1: dict, pairs) -> list:
	rows = []
	for c, name in enumerate(names):
		mask = y == c
		if not mask.any():
			continue
		w = preds[:, mask] != c
		ew = ens[mask] != c
		nw = w.sum(axis=0)
		ps = summarize_pairs(w, preds[:, mask], pairs)
		rows.append({"class": name, "support": int(mask.sum()), "ens_f1": f1.get(c), "mean_member_err": float(w.mean()),
			"ens_err": float(ew.mean()), "all_wrong": float(np.mean(nw == w.shape[0])), "any_wrong": float(np.mean(nw >= 1)),
			"cond": ps["cond"][0], "phi": ps["phi"][0]})
	return sorted(rows, key=lambda r: (r["ens_f1"] if r["ens_f1"] is not None else 1.0))


def oracle_cells(accel, s: dict, preds: np.ndarray, ens: np.ndarray, part: str) -> dict:
	"""Rust metrics of (a) the oracle 'any member right' labels, (b) the majority vote of own-τ labels."""
	y, k, normal = s["labels"][part], s["k"], s["normal"]
	right = (preds == y[None, :]).any(axis=0)
	oracle = np.where(right, y, ens)
	counts = np.stack([(preds == c).sum(axis=0) for c in range(k)], axis=1)
	vote = counts.argmax(axis=1)
	scores = s["ensemble_scores"][part]
	cells = {"oracle_any_right": rust_metrics(accel, scores, oracle, y, k, normal),
		"vote_own_tau": rust_metrics(accel, scores, vote, y, k, normal)}
	return {name: {x: c[x] for x in CELL_KEYS} for name, c in cells.items()}


def analyse(accel, s: dict) -> dict:
	m = len(s["members"])
	pairs = list(combinations(range(m), 2))
	res = {"tag": s["tag"], "flows": [x["flow"] for x in s["members"]], "member_cells": [x["test_cell"] for x in s["members"]],
		"ensemble_cell": s["ensemble"]["test_cell"], "parts": {}}
	for part in PARTS:
		y = s["labels"][part]
		preds = np.stack([x["preds"][part] for x in s["members"]])
		ens = s["ensemble"]["preds"][part]
		res["parts"][part] = {"class": overlap(preds, ens, y, s["normal"], "class", pairs),
			"binary": overlap(preds, ens, y, s["normal"], "binary", pairs),
			"benign_fp": benign_fp_overlap(preds, ens, y, s["normal"]),
			"per_class": per_class(preds, ens, y, s["class_names"], s["ensemble"]["per_class_f1"] if part == "test" else {}, pairs),
			"oracle": oracle_cells(accel, s, preds, ens, part)}
	return res


def cross_pairs(a_n: int, b_n: int) -> dict:
	return {"within_a": list(combinations(range(a_n), 2)),
		"within_b": [(a_n + i, a_n + j) for i, j in combinations(range(b_n), 2)],
		"cross": [(i, a_n + j) for i in range(a_n) for j in range(b_n)]}


def mixed(accel, evaluator, a: dict, b: dict) -> dict:
	"""AB+GW, information only: pairwise overlap within / across recipes, and the 10-member mean_score decode."""
	for p in ("test", "train", "val"):
		if not np.array_equal(a["labels"][p], b["labels"][p]):
			raise SystemExit(f"E1 and GW1 {p} labels differ: not the same partition")
	k, normal = a["k"], a["normal"]
	scores = a["scores"] + b["scores"]
	ens = ensemble_predictions(accel, evaluator, scores, a["labels"], k, normal)
	out = {"ensemble_cell": ens["test_cell"], "parts": {}}
	groups = cross_pairs(len(a["members"]), len(b["members"]))
	for part in PARTS:
		y = a["labels"][part]
		preds = np.stack([x["preds"][part] for x in a["members"] + b["members"]])
		wrong = preds != y[None, :]
		bwrong = (preds != normal) != (y != normal)[None, :]
		out["parts"][part] = {g: {"class": summarize_pairs(wrong, preds, ps), "binary": summarize_pairs(bwrong, preds != normal, ps)}
			for g, ps in groups.items()}
		nw = wrong.sum(axis=0)
		out["parts"][part]["all10_wrong"] = float(np.mean(nw == wrong.shape[0]))
		out["parts"][part]["any_wrong"] = float(np.mean(nw >= 1))
		ew = ens["preds"][part] != y
		out["parts"][part]["ens10_err"] = float(ew.mean())
	return out


# ---------------------------------------------------------------- rendering (plain-text tables for the doc)

def pct(x: float, nd: int = 3) -> str:
	return f"{100 * x:.{nd}f}"


def mmm(t, nd: int = 3, scale: float = 100.0) -> str:
	return f"{t[0] * scale:.{nd}f} [{t[1] * scale:.{nd}f}, {t[2] * scale:.{nd}f}]"


def render_cells(r: dict) -> list[str]:
	lines = ["member flow | TEST F1 | TEST FPR | TEST acc   (stored margin_val_cal, reproduced bit-exact)"]
	for f, c in zip(r["flows"], r["member_cells"]):
		lines.append(f"{f:>11} | {pct(c['macro_f1'])} | {pct(c['benign_fpr'])} | {pct(c['acc'])}")
	c = r["ensemble_cell"]
	lines.append(f"{'ensemble':>11} | {pct(c['macro_f1'])} | {pct(c['benign_fpr'])} | {pct(c['acc'])}")
	return lines


def render_overlap(r: dict, part: str) -> list[str]:
	lines = [f"view    | member err % (each)                 | ens err % | disagree %          | double-fault %      "
		f"| P(j wrong|i wrong) % | Yule Q             | phi"]
	for kind in ("class", "binary"):
		o = r["parts"][part][kind]
		errs = " ".join(f"{pct(e)}" for e in o["member_err"])
		p = o["pairs"]
		lines.append(f"{kind:<7} | {errs} | {pct(o['ens_err'])} | {mmm(p['disagree'])} | {mmm(p['double_fault'])} "
			f"| {mmm(p['cond'], 1)} | {mmm(p['q'], 3, 1.0)} | {mmm(p['phi'], 3, 1.0)}")
	return lines


def render_hist(r: dict, part: str) -> list[str]:
	lines = ["view      | #members wrong: 0 / 1 / 2 / 3 / 4 / 5 (% of rows)          | any wrong % | ALL wrong % "
		"| oracle acc % | majority wrong %"]
	for kind in ("class", "binary"):
		o = r["parts"][part][kind]
		h = " / ".join(pct(x) for x in o["hist"])
		lines.append(f"{kind:<9} | {h} | {pct(o['any_wrong'])} | {pct(o['all_wrong'])} | {pct(o['oracle_acc'])} "
			f"| {pct(o['majority_wrong'])}")
	b = r["parts"][part]["benign_fp"]
	h = " / ".join(pct(x) for x in b["hist"])
	lines.append(f"benign_fp | {h} | {pct(b['any_fp'])} | {pct(b['all_fp'])} | (benign rows n={b['n_benign']}; "
		f"member FPR {' '.join(pct(x) for x in b['member_fpr'])}; ens FPR {pct(b['ens_fpr'])}; "
		f"FP pair phi {mmm(b['pairs']['phi'], 3, 1.0)}; P(j FP|i FP) {mmm(b['pairs']['cond'], 1)})")
	return lines


def render_shared(r: dict, part: str) -> list[str]:
	o = r["parts"][part]["class"]
	lines = [f"ensemble errors on {part.upper()}: {o['ens_err_count']} rows (class view)",
		"member flow | share of ensemble errors this member also makes % | member errors the ensemble fixes | new ensemble errors"]
	for f, sh, fx, nw in zip(r["flows"], o["ens_err_shared_with_member"], o["ens_fixed_vs_member"], o["ens_new_vs_member"]):
		lines.append(f"{f:>11} | {pct(sh, 2)} | {fx} | {nw}")
	return lines


def render_classes(r: dict, part: str) -> list[str]:
	lines = ["class            | support | ens F1 % | mean member err % | ens err % | any wrong % | ALL wrong % "
		"| P(j wrong|i wrong) % | phi"]
	for c in r["parts"][part]["per_class"]:
		f1 = "   -  " if c["ens_f1"] is None else pct(c["ens_f1"], 2)
		lines.append(f"{c['class'][:16]:<16} | {c['support']:>7} | {f1} | {pct(c['mean_member_err'])} | {pct(c['ens_err'])} "
			f"| {pct(c['any_wrong'])} | {pct(c['all_wrong'])} | {pct(c['cond'], 1)} | {c['phi']:.3f}")
	return lines


def render_oracle(r: dict, part: str) -> list[str]:
	lines = ["decode                         | F1 % | FPR % | acc %"]
	for name, c in r["parts"][part]["oracle"].items():
		lines.append(f"{name:<30} | {pct(c['macro_f1'])} | {pct(c['benign_fpr'])} | {pct(c['acc'])}")
	return lines


def render_mixed(mx: dict, part: str) -> list[str]:
	lines = [f"pair group | class: disagree % | class: P(j wrong|i wrong) % | class: phi | binary: phi"]
	for g in ("within_a", "within_b", "cross"):
		v = mx["parts"][part][g]
		lines.append(f"{g:<10} | {mmm(v['class']['disagree'])} | {mmm(v['class']['cond'], 1)} | "
			f"{mmm(v['class']['phi'], 3, 1.0)} | {mmm(v['binary']['phi'], 3, 1.0)}")
	p = mx["parts"][part]
	lines.append(f"all 10 wrong % {pct(p['all10_wrong'])} | any wrong % {pct(p['any_wrong'])} | 10-member mean_score err % {pct(p['ens10_err'])}")
	return lines


def render(report: dict) -> str:
	out = []
	for tag in ENSEMBLE_FLOWS:
		r = report[tag]
		out += [f"## {tag}", "", "```", *render_cells(r), "```", ""]
		for part in ("test", "val"):
			label = "TEST (the read)" if part == "test" else "VAL (consistency only - a tuning partition, never a result)"
			out += [f"### {tag} {label}", "", "```", *render_overlap(r, part), "", *render_hist(r, part), "",
				*render_shared(r, part), "", *render_oracle(r, part), "", *render_classes(r, part), "```", ""]
	if "mixed" in report:
		mx = report["mixed"]
		c = mx["ensemble_cell"]
		out += ["## AB+GW mixed (information only; within_a = AB pairs, within_b = GW pairs)", "", "```",
			f"10-member mean_score TEST margin_val_cal: F1 {pct(c['macro_f1'])} FPR {pct(c['benign_fpr'])} acc {pct(c['acc'])}"]
		for part in ("test", "val"):
			out += [f"-- {part.upper()}", *render_mixed(mx, part)]
		out += ["```", ""]
	return "\n".join(out)


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--out", required=True)
	ap.add_argument("--no-mixed", action="store_true")
	ap.add_argument("--render", action="store_true", help="print the doc tables from an existing --out JSON")
	a = ap.parse_args()
	if a.render:
		print(render(json.loads(Path(a.out).read_text())))
		return
	from wnn.accel import require_accel
	accel = require_accel()
	log(f"[accel] ABI {accel.ABI_VERSION} {accel.__file__}")
	db = sqlite3.connect(DB, uri=True)
	sets, evaluator = {}, None
	for tag in ENSEMBLE_FLOWS:   # one evaluator alive at a time; the last one decodes the mixed view
		evaluator = None
		gc.collect()
		sets[tag], evaluator = train_set(accel, db, tag)
	report = {tag: analyse(accel, s) for tag, s in sets.items()}
	if not a.no_mixed:
		report["mixed"] = mixed(accel, evaluator, sets["E1"], sets["GW1"])
	del evaluator
	Path(a.out).write_text(json.dumps(report, indent=1))
	log(f"[done] wrote {a.out}")


if __name__ == "__main__":
	main()
