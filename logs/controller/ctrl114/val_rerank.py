"""CTRL-114 §4 step 1 (Luiz 04/12/2026 "free VAL re-rank: go"): re-rank each run's STORED stage-select candidate pool by
VAL pos alone and report whether the headline changes. READ-ONLY: parses the STAGE TABLE block of the run's .out (the
VAL rows = mean over the run's 20 disjoint val units); never reads a TEST number.

  val_rerank.py <tag-regex-with-{s}> <seeds> [<tag-regex> <seeds> ...]

Per run: the logged headline (min R = rank(fit) + rank(p99 tail)), the pos-only winner (min VAL pos; a tie at the
printed 3 decimals is broken by the run's own fitness, lower = better, and reported), and both genomes' VAL rows.
A candidate printed twice (the same genome carried into the next stage) counts as one genome.
"""
import re
import sys
from pathlib import Path

LOGDIR = Path("/Users/lacg/wnn/logs/controller/ctrl48")
ROW = re.compile(r"^\s{4}(\S+)\s+val ([\d.]+)%/([\d.]+)°/([\d.]+|n/a)°?\s+rw \S+ jrk \S+ mono \S+(?: alt ([\d.]+)m)? pos ([\d.]+)m "
                 r"fit=(\S+)(?: p99=(\S+)° R=([\d.]+))?(\s+<- HEADLINE)?")


def pool(path: Path):
	txt = path.read_text(errors="replace")
	i = txt.rfind("STAGE TABLE — every stage published")
	if i < 0:
		return None
	rows = []
	for line in txt[i:].splitlines()[3:]:
		if "[stage-select] HEADLINE" in line:
			break
		m = ROW.match(line)
		if m:
			rows.append(dict(key=m.group(1), stable=float(m.group(2)), err=float(m.group(3)), steady=m.group(4),
			                 pos=float(m.group(6)), fit=float(m.group(7)), p99=m.group(8), R=m.group(9), head=bool(m.group(10))))
	return rows


def fmt(r):
	return "%-10s val stable %5.1f%% err %.2f° steady %s° pos %.3f m fit %+.4f p99 %s° R %s" % (
		r["key"], r["stable"], r["err"], r["steady"], r["pos"], r["fit"], r["p99"], r["R"])


def same_genome(a, b):
	return a["key"] == b["key"] or (a["pos"], a["err"], a["stable"], a["fit"]) == (b["pos"], b["err"], b["stable"], b["fit"])


def report(path: Path):
	rows = pool(path)
	if not rows:
		print(f"{path.name}: no STAGE TABLE")
		return
	head = [r for r in rows if r["head"]][0]
	best = min(r["pos"] for r in rows)
	ties = [r for r in rows if r["pos"] == best]
	pw = min(ties, key=lambda r: r["fit"])
	same = same_genome(pw, head)
	tie = f"   [tie at {best:.3f} m: {', '.join(r['key'] for r in ties)}]" if len(ties) > 1 else ""
	print(f"{path.name}  ({len(rows)} candidates)")
	print(f"  headline  {fmt(head)}")
	print(f"  pos-only  {fmt(pw)}{tie}")
	delta = "  Δ(pos-only − headline) VAL: stable %+.1f pp, err %+.2f°, pos %+.3f m" % (
		pw["stable"] - head["stable"], pw["err"] - head["err"], pw["pos"] - head["pos"])
	print(f"  -> {'SAME' if same else 'CHANGES'}" + ("" if same else delta))


def main():
	args = sys.argv[1:]
	for pat, seeds in zip(args[::2], args[1::2]):
		lo, _, hi = seeds.partition("-")
		for s in range(int(lo), int(hi or lo) + 1):
			rx = re.compile(pat.replace("{s}", str(s)) + r"\.out$")
			hits = sorted(p for p in LOGDIR.glob("*.out") if rx.search(p.name))
			if hits:
				report(hits[-1])
			else:
				print(f"{pat} s{s}: no .out")


if __name__ == "__main__":
	main()
