"""CTRL-118 probe (REPORT-ONLY, pure log arithmetic): replay a flown run's stage-select from
the STAGE TABLE of its .out — full pool as flown vs duplicates collapsed.

Identity of a candidate = its whole logged VAL row (stable/err/steady/rw/jrk/mono/alt/pos/p99
over the val units). Verified 05/12/2026 to equal the genome.fingerprint() twins on all 23
runs (stage_select_fingerprints). Uses the REAL calculator (_stage_select_calculator ->
ram_controller fitness_combine) on the run's own argv and the real tail_rank_winner.

The table is rounded (stable 0.1 pp, deg/reward 0.01, m 0.001, p99 0.01), so:
  default   point replay: prints max|dfit| / max|dR| vs the logged values (the fidelity check)
  --mc      draws 'true' values uniformly inside each rounding interval (twins kept equal),
            keeps the draws whose full-pool replay reproduces the logged headline AND every
            logged R, and counts how often the de-duplicated headline differs.

  python -m wnn.control_bench.probes.stage_select_dedupe_replay [--mc] <run.out> [...]"""
import random
import re
import shlex
import sys
from types import SimpleNamespace
from wnn.control.phased_ga import build_arg_parser, _stage_select_calculator
from wnn.control.select_tail import tail_rank_winner

CAND = re.compile(r"^    (\S+)\s+val ([\d.]+)%/([\d.]+)°/(n/a|[\d.]+)°?\s+rw (\S+) jrk (\S+) mono (\S+)"
                  r"(?: alt ([\d.]+)m)?(?: pos ([\d.]+)m)?\s+fit=(\S+)(?: (?:p99=([\d.inf]+)°|tail=(\d+)) R=([\d.]+))?(\s+<- HEADLINE)?")


def num(s):
	return None if s in (None, "n/a") else float(s)


def parse(path):
	lines = open(path, errors="replace").read().splitlines()
	argv = next(l[len("[argv] "):] for l in lines if l.startswith("[argv] "))
	i = max(k for k, l in enumerate(lines) if "STAGE TABLE" in l)
	cands = []
	for l in lines[i:i + 40]:
		m = CAND.match(l)
		if m:
			g = m.groups()
			cands.append(dict(key=g[0], stable=float(g[1]) / 100, err=float(g[2]), steady=num(g[3]),
			                  rw=float(g[4]), jrk=num(g[5]), mono=num(g[6]), alt=num(g[7]), pos=num(g[8]),
			                  fit=float(g[9]), tail=num(g[10] or g[11]), R=num(g[12]), head=bool(g[13])))
	return argv, cands


def metric(c):
	return SimpleNamespace(reward=c["rw"], stable_rate=c["stable"], acc=c["stable"],
		mean_attitude_error_deg=c["err"], mean_steady_error_deg=c["steady"], motor_jerk_mean=c["jrk"],
		mono_violations_total=c["mono"], mean_effort=None, mean_altitude_error_m=c["alt"],
		mean_position_error_m=c["pos"], mean_dx_m=None, mean_dy_m=None, mean_position_hold_m=None,
		mean_dz_hold_m=None, mean_mid_error_deg=None)


def select(args, cands):
	calc = _stage_select_calculator(args)
	labels = [c["key"] for c in cands]
	fits = dict(zip(labels, calc.fitness([metric(c) for c in cands])))
	tails = {c["key"]: c["tail"] for c in cands if c["tail"] is not None}
	if tails:
		w, comb = tail_rank_winner(labels, fits, tails)
	else:
		w, comb = min(fits, key=lambda l: fits[l]), {}
	return w, fits, comb


def ident(c):
	return tuple(c[k] for k in ("stable", "err", "steady", "rw", "jrk", "mono", "alt", "pos", "tail"))


def main(path):
	argv, cands = parse(path)
	args = build_arg_parser().parse_args(shlex.split(argv))
	assert getattr(args, "fit_pos_metric", None) in (None, "pos", "mean"), args.fit_pos_metric
	logged = next(c["key"] for c in cands if c["head"])
	w, fits, comb = select(args, cands)
	maxdf = max(abs(fits[c["key"]] - c["fit"]) for c in cands)
	maxdR = max((abs(comb[c["key"]] - c["R"]) for c in cands if c["R"] is not None), default=0)
	seen, dedup, twins = {}, [], []
	for c in cands:
		k = ident(c)
		if k in seen:
			twins.append(f"{c['key']}={seen[k]}")
		else:
			seen[k] = c["key"]
			dedup.append(c)
	w2, fits2, comb2 = select(args, dedup)
	cls = {c["key"]: seen[ident(c)] for c in cands}
	change = cls[logged] != w2
	name = path.split("gt_")[-1][:-4]
	print(f"{name:<28} n={len(cands)} uniq={len(dedup)} twins=[{' '.join(twins)}]")
	print(f"   logged={logged} replay_full={w} (max|dfit|={maxdf:.4f} max|dR|={maxdR:.1f})  "
	      f"dedup={w2}  CHANGE={'YES' if change else 'no'}")
	for c in dedup:
		k = c["key"]
		print(f"     {k:<11} fit full {fits[k]:+.4f} R {comb.get(k, float('nan')):4.1f} | "
		      f"dedup fit {fits2[k]:+.4f} R {comb2.get(k, float('nan')):4.1f}")


# ---- Monte Carlo over the logs' rounding (each logged value is only known to +-half its last digit)
HALF = dict(stable=0.0005, err=0.005, steady=0.005, rw=0.005, pos=0.0005, alt=0.0005, tail=0.005)


def jitter(cands, rng):
	"""One draw of 'true' values consistent with the rounded log; twins (same logged row) stay identical."""
	draws, out = {}, []
	for c in cands:
		k = ident(c)
		if k not in draws:
			draws[k] = {f: (c[f] + rng.uniform(-h, h) if c[f] is not None and c[f] != float("inf") else c[f])
			            for f, h in HALF.items()}
		out.append({**c, **draws[k]})
	return out


def mc(path, n=4000, seed=118):
	argv, cands = parse(path)
	args = build_arg_parser().parse_args(shlex.split(argv))
	logged = next(c["key"] for c in cands if c["head"])
	seen, keep = {}, set()
	for c in cands:
		if ident(c) not in seen:
			seen[ident(c)] = c["key"]
			keep.add(c["key"])
	cls = {c["key"]: seen[ident(c)] for c in cands}
	rng = random.Random(seed)
	acc = chg = 0
	alts = {}
	for _ in range(n):
		j = jitter(cands, rng)
		w, fits, comb = select(args, j)
		ok_R = all(c["R"] is None or abs(comb[c["key"]] - c["R"]) < 1e-9 for c in j)
		if w != logged or not ok_R:
			continue
		acc += 1
		w2, _f, _c = select(args, [x for x in j if x["key"] in keep])
		if w2 != cls[logged]:
			chg += 1
			alts[w2] = alts.get(w2, 0) + 1
	name = path.split("gt_")[-1][:-4]
	print(f"MC {name:<28} accepted {acc}/{n}  dedup changes headline in {chg}/{acc} = "
	      f"{100.0 * chg / max(acc, 1):.1f}%  -> {alts}")


if __name__ == "__main__":
	fn = mc if sys.argv[1] == "--mc" else main
	for p in [a for a in sys.argv[1:] if a != "--mc"]:
		fn(p)
