"""IDS-88 pre-TEST check 1 (READ-ONLY, CPU, TRAIN only): the strata_v2wide full-TRAIN refit pools
reproduce the pins of docs/ids88_gwide_prereg.md §2, through the production path the flow uses
(IdsEvaluatorFactory.load with the GW body's params -> GraftStrataMap.load -> SeparatingBitSelector
rfgain80_v1 on every TRAIN row; hash = SeparatingBitSelector.pool_hash(pool ∪ anchors), the IDS-86
convention). strata_v1 is re-derived on the same dataset as the convention control (its IDS-86 pins).
Prints per-feature composition and the widest feasible focused W per stratum. No Rust cache, no
K-fold, VAL and TEST never touched.

	PYTHONPATH=<ids88 tree>/src python scripts/ids88_pool_hash_check.py
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids88_queue_gwide_flows import batch_now  # noqa: E402

PINS = {
	"strata_v1": ("1180d782c0bca6f9", "a6f74fe963453ab5"),       # IDS-86 prereg §2 (control)
	"strata_v2wide": ("f28c719bf1e21277", "efd86e1d1f59903b"),   # IDS-88 prereg §2 (wide7, ids_graft_gap_to_rf_raw.md §2a)
}
MAX_W = 160  # the frozen ladder's widest S width (T is 80)


def composition(pool, ranges: dict) -> str:
	owner = Counter(next(f for f, (a, b) in ranges.items() if a <= bit < b) for bit in pool)
	return ", ".join(f"{f} {n}" for f, n in owner.most_common())


def main() -> None:
	from wnn.ids.graft_strata_map import GraftStrataMap
	from wnn.ids.separating_bit_selector import SeparatingBitSelector
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	params = batch_now(False)[0][0]["config"]["params"]
	s = IdsEvaluatorSettings.from_params(params)
	ds = IdsEvaluatorFactory(log=print).load(s)
	ranges = ds.encoder.feature_bit_ranges()
	rows = np.arange(len(ds.y_train_binary))
	fails = []
	for version, pins in PINS.items():
		smap = GraftStrataMap.load(version, s.dataset_name, ("S", "T"))
		anchors = set(smap.anchor_bits(ds.encoder))
		pools = SeparatingBitSelector(smap, ds).pools(rows)
		for st, pool, pin in zip(smap.strata, pools, pins):
			h = SeparatingBitSelector.pool_hash(set(pool) | anchors)
			ok = h == pin
			src = len(set(pool) | anchors)
			print(f"{version} {st.name}: {len(pool)} separating + {len(anchors)} anchor = {src} source bits; "
				f"hash {h} pin {pin} {'MATCH' if ok else 'MISMATCH'}; widest feasible W {src} (ladder max "
				f"{MAX_W if st.name == 'S' else 80}); composition: {composition(pool, ranges)}")
			if not ok:
				fails.append(f"{version} {st.name}")
			if src < (MAX_W if st.name == "S" else 80):
				fails.append(f"{version} {st.name}: source {src} < ladder max")
	print("\nCHECK 1 (pool hashes): " + ("PASS" if not fails else "FAIL " + "; ".join(fails)))


if __name__ == "__main__":
	main()
