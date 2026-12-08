"""IDS-95 check C (READ-ONLY, TRAIN only): on unswt TRAIN (host 7600's IDS-87b G body, VAL dropped and TEST
replaced by two TRAIN rows), strata_t1 written with range rules ([v, v + 1) per exact value; the rule columns are
integers) selects the same rows and gives the same full-TRAIN and per-fold separating pools as strata_t1 itself.

	PYTHONPATH=<branch>/src wnn/bin/python scripts/ids95_range_equivalence.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/Users/lacg/wnn/scripts")


def main() -> None:
	from ids94_quota_derive import g_params, load
	from wnn.ids.graft_strata_map import GraftRangeRule, GraftStrataMap, GraftStratum
	from wnn.ids.separating_bit_selector import SeparatingBitSelector
	ds = load(g_params(7600))
	base = GraftStrataMap.load("strata_t1", "unsw-nb15", ("S", "T", "U"))
	for _, vals in (r for s in base.strata for r in s.rule):
		assert all(float(v).is_integer() for v in vals)
	ranged = GraftStrataMap(base.version, base.dataset_name, base.anchor_features, tuple(GraftStratum(s.name,
		tuple((c, GraftRangeRule(tuple((float(v), float(v) + 1) for v in sorted(vals)))) for c, vals in s.rule),
		s.positive, s.negative, s.feature_sets) for s in base.strata), base.path)
	ok = True
	for k, s in enumerate(base.strata):
		same = np.array_equal(base.member_mask(ds, k), ranged.member_mask(ds, k))
		print(f"stratum {s.name}: {int(base.member_mask(ds, k).sum())} rows, ranged mask {'IDENTICAL' if same else 'DIFFERS'}")
		ok &= same
	anchors = set(base.anchor_bits(ds.encoder))
	sb, sr = SeparatingBitSelector(base, ds), SeparatingBitSelector(ranged, ds)
	n = len(ds.y_train_binary)
	folds = np.array_split(np.random.default_rng(20421).permutation(n), 5)
	for label, rows in [("full TRAIN", np.arange(n))] + [(f"fold-out {i}", np.setdiff1d(np.arange(n), f)) for i, f in enumerate(folds)]:
		pb, pr = sb.pools(rows), sr.pools(rows)
		same = pb == pr
		print(f"{label:<11} pools " + " ".join(f"{s.name}:{sb.pool_hash(p | anchors)}" for s, p in zip(base.strata, pb)) + f" {'IDENTICAL' if same else 'DIFFERS'}")
		ok &= same
	print(f"\nCHECK C (range form == value form on unswt TRAIN): {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
	main()
