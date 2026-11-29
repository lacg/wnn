"""CTRL-97 Amendment 3 auto-continue rule (Luiz 29/11/2026: "if it goes well and closer to the others, line up an n=5").

PASS (-> fly l2bnmpiz s4, s5) iff over s1-s3 on all-in 10 s (ctrl83/data/<k>__all__10s.json) l2bnmpiz is no worse than
the WORSE of its two parents (l2bnmiz, l2bnmpi) on every column mean — err, steady, pos (all eps), pos (non-failed eps) —
and its total fails are <= the worse parent's total + 1 (both parents: 0/10500). Exit 0 = PASS, 1 = STOP, 2 = data missing.
"""
import json
import os
import sys

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ctrl83", "data")
ARM, PARENTS, SEEDS = "l2bnmpiz", ("l2bnmiz", "l2bnmpi"), (1, 2, 3)
COLS = ("err", "steady", "pos", "pos_ok")


def load(arm):
	rows = []
	for s in SEEDS:
		p = os.path.join(D, f"{arm}_s{s}__all__10s.json")
		if not os.path.exists(p):
			print(f"MISSING {p}")
			sys.exit(2)
		rows.append(json.load(open(p)))
	return rows


def summary(rows):
	out = {c: sum(r[c] for r in rows) / len(rows) for c in COLS}
	out["fails"] = sum(r["fails"] for r in rows)
	return out


def main():
	arm = summary(load(ARM))
	par = {p: summary(load(p)) for p in PARENTS}
	bar = {c: max(par[p][c] for p in PARENTS) for c in COLS}
	bar["fails"] = max(par[p]["fails"] for p in PARENTS) + 1
	ok = all(arm[c] <= bar[c] for c in COLS) and arm["fails"] <= bar["fails"]
	cells = " ".join(f"{c} {arm[c]:.3f}<= {bar[c]:.3f}{'' if arm[c] <= bar[c] else ' X'}" for c in COLS)
	print(f"{'PASS' if ok else 'STOP'} {ARM} n=3 vs worse parent: {cells} fails {arm['fails']}<= {bar['fails']}")
	sys.exit(0 if ok else 1)


if __name__ == "__main__":
	main()
