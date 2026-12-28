"""IDS-199: one hash per encoded partition, to prove that a code change leaves the existing splits bit-identical.

Loads a split the way a flow does (IdsEvaluatorFactory.load) and hashes the packed bits, labels and feature names.
Run it under two source trees (PYTHONPATH) and compare the lines. No model, no score.

  PYTHONPATH=<tree>/src nice -n 15 python scripts/ids199_encoding_digest.py unsw-nb15 random_3way 64 legacy info_gain_mc
"""

import hashlib
import sys

import numpy as np

from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings


def digest(array) -> str:
	return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]


def main():
	dataset, split, bits, ranking, cut = sys.argv[1:6]
	params = {"ids_dataset": dataset, "ids_split": split, "ids_n_bits": int(bits), "ids_feature_selection": "top20",
		"ids_feature_ranking": ranking, "ids_cut_method": cut, "seed": 20421}
	ds = IdsEvaluatorFactory(log=lambda m: None).load(IdsEvaluatorSettings.from_params(params))
	out = [f"features={hashlib.sha256(' '.join(ds.feature_names).encode()).hexdigest()[:16]}"]
	for part in ("train", "test", "val"):
		x, yb, ym = (getattr(ds, f"{n}_{part}{s}") for n, s in (("X", ""), ("y", "_binary"), ("y", "_multi")))
		out.append(f"{part}={len(yb)}x{x.total_bits}:{digest(x.as_packed_uint8())}:{digest(yb)}:{digest(ym)}")
	print("DIGEST", dataset, split, bits, ranking, cut, *out)


if __name__ == "__main__":
	main()
