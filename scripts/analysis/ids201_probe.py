"""IDS-201 development probe: out-of-fold scores of hosts with and without a graft (TRAIN of random_3way only).

Fold k trains on the other four TRAIN folds and scores fold k; the graft's bit pools are fitted on those four folds,
as in the flow. One fixed graft size (S 104 bits x 100, T 80 bits x 32 neurons per class), so nothing is searched.
Hosts: the stored E networks (legacy list) or random 2 x 250 x 80-bit networks (no search), three of each.

	PYTHONPATH=src nice -n 15 <python> scripts/analysis/ids201_probe.py legacy_e|legacy_random|new|new_<variant> <fold> [fold ...]
	PYTHONPATH=src <python> scripts/analysis/ids201_probe.py read
"""
import sqlite3
import sys
import time

import numpy as np

import ids201_common as C
import ids57_abi_equivalence as H

WIDTHS, QS = (104, 80), (100, 32)
SEEDS = (20421, 20422, 20423)
FOLDS = (0, 1, 2)                               # folds read (the machine was shared; 3 of the 5)
COUNTERS = ("ct_srv_src", "ct_dst_src_ltm")
S_NEW = ("sbytes", "smeansz", "dmeansz", "ct_srv_dst", "dur") + COUNTERS
T_NEW = ("sbytes", "smeansz", "ct_srv_dst", "dur") + COUNTERS
SURVIVORS = (S_NEW[:5], T_NEW[:4])
QUOTA = {"ct_srv_src": 4, "ct_dst_src_ltm": 4}
# name -> (S features, T features, per-neuron quota, pool)
VARIANTS = {
	"counters": (S_NEW, T_NEW, None, "focused"),
	"counters_quota": (S_NEW, T_NEW, (QUOTA, QUOTA), "focused"),
	"survivors": (*SURVIVORS, None, "focused"),
	"any_bits": (S_NEW, T_NEW, None, "anchored_random"),
}


def variant_map(s_set, t_set):
	from pathlib import Path
	from wnn.ids.graft_strata_map import GraftStrataMap, GraftStratum
	base = GraftStrataMap.load("strata_v2wide", "unsw-nb15")
	S, T = base.strata
	return GraftStrataMap("probe", "unsw-nb15", base.anchor_features, (GraftStratum("S", S.rule, S.positive, S.negative, (s_set,)),
		GraftStratum("T", T.rule, T.positive, T.negative, (t_set,))), Path("probe"))


def grafter(dataset, name: str, seed: int):
	from wnn.ids.graft_strata_map import GraftStrataMap
	from wnn.ids.separating_bit_selector import SeparatingBitSelector
	from wnn.ram.strategies.connectivity.focused_graft import FocusedGraft, GraftPool, GraftReplaceRule
	if name == "GW":
		m, quota, pool = GraftStrataMap.load("strata_v2wide", "unsw-nb15"), None, "focused"
	else:
		s, t, quota, pool = VARIANTS[name]
		m = variant_map(s, t)
	q = m.quota_groups(dataset.encoder, None if quota is None else tuple(tuple(sorted(d.items())) for d in quota))
	return SeparatingBitSelector(m, dataset), FocusedGraft(m.names, m.anchor_bits(dataset.encoder), dataset.X_train.total_bits,
		2, GraftPool(pool), GraftReplaceRule.RANDOM_LASTCOPY_V1, seed, q)


def hosts(kind: str, dataset) -> list:
	if kind != "legacy_e":
		return [(s, C.random_genome(s, dataset.X_train.total_bits)) for s in SEEDS]
	from ids201_gw_role import final_genome
	db = sqlite3.connect(H.DB_URI, uri=True)
	return [(s, final_genome(db, ef, "ga_neurons")) for s, (ef, _) in zip(SEEDS, C.GW_PAIRS)]


def names_of(kind: str) -> list:
	if kind.startswith("legacy"):
		return ["GW"]
	return list(VARIANTS) if kind == "new" else [kind[4:]]


def run(kind: str, folds: list) -> None:
	import ids_graft_gap_common as L
	from wnn.ram.strategies.connectivity.graft_candidate import GraftCandidate
	fac, s, d = C.load("legacy" if kind.startswith("legacy") else "train_only")
	opt = fac._optimizer(d, s)
	F = [np.sort(opt.train_fold_rows(k)) for k in range(5)]
	del opt
	hs, cand = hosts(kind, d), GraftCandidate.of(WIDTHS, QS)
	tag = "legacy_e" if kind == "legacy_e" else ("legacy_random" if kind == "legacy_random" else "new")
	for k in folds:
		train = np.sort(np.concatenate([F[j] for j in range(5) if j != k]))
		todo = [(f"{h}__base", g) for h, g in hs]
		for name in names_of(kind):
			sel, _ = grafter(d, name, 0)
			pools = sel.pools(train)
			print(kind, "fold", k, name, "pool sizes", [len(p) for p in pools], flush=True)
			todo += [(f"{h}__{name}", grafter(d, name, h)[1].graft(g, cand, pools)) for h, g in hs]
		ev = L.report_evaluator(fac, L.fold_dataset(d, train, F[k]), s)
		for label, g in todo:
			path = C.OUT / f"oof__{tag}__{label}__f{k}.npy"
			if path.exists():
				continue
			t0 = time.time()
			np.save(path, L.margins(ev, g).astype(np.float32))
			print(path.name, round(time.time() - t0, 1), "s", flush=True)
		del ev


# ------------------------------------------------------------------ readout

def rows(kind: str, label: str) -> np.ndarray:
	return np.concatenate([np.load(C.OUT / f"oof__{kind}__{label}__f{k}.npy") for k in FOLDS]).astype(float)


def at_fpr(m, y, fpr: float) -> np.ndarray:
	"""Predictions at the lowest threshold whose false-alarm rate stays <= fpr (percent)."""
	neg = np.sort(m[y == 0])[::-1]
	return m > neg[int(len(neg) * fpr / 100)]


def read() -> None:
	from ids_graft_gap_common import f1_opt_tau, macro_f1
	fac, s, d = C.load("train_only")
	opt = fac._optimizer(d, s)
	order = np.concatenate([np.sort(opt.train_fold_rows(k)) for k in FOLDS])
	y, ym = np.asarray(d.y_train_binary)[order], np.asarray(d.y_train_multi)[order]
	reg = {k: v[order] for k, v in C.regions(d).items()}
	fuzz = ym == list(d.category_names).index("Fuzzers")
	print("development evidence, TRAIN out-of-fold; caught = Fuzzers caught at 0.26 % false alarms")
	for kind in ("legacy_e", "legacy_random", "new"):
		labels = sorted({p.name.split("__")[2] + "__" + p.name.split("__")[3] for p in C.OUT.glob(f"oof__{kind}__*__f{FOLDS[-1]}.npy")})
		for label in labels:
			m = rows(kind, label)
			f1, fpr = macro_f1(m >= f1_opt_tau(m, y), y)
			p = at_fpr(m, y, 0.26)
			print(f"{kind:<14} {label:<24} F1 {f1:.3f} FPR {fpr:.3f} | at 0.26: F1 {macro_f1(p, y)[0]:.3f} "
				f"S {p[fuzz & reg['S']].mean() * 100:.1f} T {p[fuzz & reg['T']].mean() * 100:.1f} "
				f"false alarms S {int((p & (y == 0) & reg['S']).sum())} T {int((p & (y == 0) & reg['T']).sum())}", flush=True)


if __name__ == "__main__":
	read() if sys.argv[1] == "read" else run(sys.argv[1], [int(x) for x in sys.argv[2:]])
