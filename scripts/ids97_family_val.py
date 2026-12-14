"""IDS-97: per-attack-family recall on VAL (the tuning partition) of one host genome under
write-rule overrides, at each arm's own val_cal tau (Rust decode); counting only. TEST unread.

	RAYON_NUM_THREADS=4 nice -n 15 python scripts/ids97_family_val.py 7741 host vs15 vs10r50
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ids57_abi_equivalence import apply_production_env  # noqa: E402
from ids97_gap_dump import genome_from_checkpoint, host  # noqa: E402
from ids97_lever_probe import ARMS  # noqa: E402


def main():
	flow_id, arms = int(sys.argv[1]), sys.argv[2:]
	name, params, seq, ghash, _ = host(flow_id)
	apply_production_env(params)
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	fac = IdsEvaluatorFactory(lambda m: None)
	ds = fac.load(IdsEvaluatorSettings.from_params(params))
	g = genome_from_checkpoint(name, seq, ghash)
	names, ymc = list(ds.category_names), np.asarray(ds.y_val_multi)
	rows = {}
	for arm in arms:
		over, _ = ARMS[arm]
		p = {k: v for k, v in {**params, **over}.items() if v is not None}
		apply_production_env(p)
		_opt, ev = fac.flat(ds, IdsEvaluatorSettings.from_params(p))
		test, train, val, yt, ytr, yv = ev.score_multiclass_sets(g)
		vc = ev.decode_multiclass_scores(test, train, val, yt, ytr, yv)["val_partition"]["margin_val_cal"]
		val = np.asarray(val)
		pred = (val[:, 1] - val[:, 0] > vc["tau"]).astype(int)
		b = (ymc == 0)
		rows[arm] = [100 * (1 - pred[b].mean())] + [100 * pred[ymc == k].mean() for k in range(1, len(names))]
		rows[arm] += [int(np.sum(pred[b] == 1)), int(sum(np.sum(pred[ymc == k] == 0) for k in range(1, len(names))))]
		del _opt, ev
	print("family        | " + " | ".join(f"{a:>8}" for a in arms))
	for i, nm in enumerate(names + ["#FP", "#FN"]):
		print(f"{nm[:13]:<13} | " + " | ".join(f"{rows[a][i]:8.2f}" if i < len(names) else f"{rows[a][i]:8d}" for a in arms))


if __name__ == "__main__":
	main()
