"""IDS-87b: summarise the check-D dry-run logs (TRAIN 5-fold CV) for every host's best_f1 source: baseline CV F1/FPR,
the pick, the best candidate by CV F1, how many candidates beat baseline, and how many beat it by more than one SE
(SE = SD of the 5 per-fold F1 differences candidate - baseline / sqrt(5), paired on folds).

	python scripts/analysis/ids87b_check_d_table.py logs/ids/ids87b/check_d_dry_run_t1_G_{7600,7601,7602}.txt
"""
import re
import sys

import numpy as np


def parse(path):
	lines = open(path).read().splitlines()
	src = {}
	for i, l in enumerate(lines):
		m = re.match(r"\[(\w+)\] source (\w+) -> chosen (.+?) \(refit (\w+)\)", l)
		if m:
			rows = {}
			for r in lines[i + 2:]:
				if not r.startswith("  "):
					break
				parts = r.split()
				k = len(parts) - (6 if parts[-1] == "chosen" else 0)
				toks = r.replace("<== chosen", "").split()
				nums = [t for t in toks if re.match(r"^-?\d+\.\d+$", t)]
				label = " ".join(toks[:len(toks) - len(nums)])
				rows[label] = [float(x) for x in nums]
			src[m.group(1)] = (m.group(2), m.group(3), rows)
		m = re.match(r"\[(\w+)\] = source (\w+)", l)
		if m:
			src[m.group(1)] = next(v for v in src.values() if v[0] == m.group(2))
	return src


def main():
	print("host | best_f1 source | CV F1 base (FPR) | pick: CV F1 (FPR), dF1, paired SE | best by CV F1: (FPR), dF1 | n cand | > base | > base + 1 SE")
	for p in sys.argv[1:]:
		h = re.search(r"_(\d{4})\.txt", p).group(1)
		gh, pick, rows = parse(p)["best_f1"]
		base = rows["base"]; bf = np.array(base[4:9])
		def d(lbl):
			f = np.array(rows[lbl][4:9]) - bf
			return rows[lbl][0] - base[0], f.std(ddof=1) / np.sqrt(5)
		cands = [k for k in rows if k != "base"]
		ds = {k: d(k) for k in cands}
		best = max(cands, key=lambda k: rows[k][0])
		above = sum(1 for k in cands if ds[k][0] > 0)
		above_se = sum(1 for k in cands if ds[k][0] > ds[k][1])
		pk = rows[pick]
		pd_, pse = d(pick) if pick != "base" else (0.0, 0.0)
		print(f"{h} | {gh} | {base[0]:.3f} ({base[1]:.3f}) | {pick}: {pk[0]:.3f} ({pk[1]:.3f}), {pd_:+.3f}, SE {pse:.3f} | "
			f"{best}: {rows[best][0]:.3f} ({rows[best][1]:.3f}), {ds[best][0]:+.3f} SE {ds[best][1]:.3f} | {len(cands)} | {above} | {above_se}")


if __name__ == "__main__":
	main()
