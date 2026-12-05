"""CTRL-116 #0 (c) selection probe (REPORT-ONLY, Luiz 05/12/2026): would the stage-select have picked a better TRACKER
had VAL flown the fast figure? (VAL flies the T=5.5 figure for 2 s; TEST reads T=3.5 for ramp + 4 laps.)

For one flown run: the stage-select candidates (the top-K of every stage, from the run's stage checkpoints — the same
pop[:K] phased_ga ranks, _stage_entries_from_checkpoints) are each flown through scoring/track.py's own scorer path
(score_pc, unchanged) on the run's 20 VAL units (run_log.val_units: checked disjoint from the 35 TEST units — this is
a SELECTION question, the TEST units are never touched), at each --T and --cell, under the train-seed thresholds of the
candidate's own spec (published.load_candidate). The published winner is scored the same way; GATE: the headline
candidate's rows == the published winner's (the checkpoint genome IS the published one).

  python -m wnn.control_bench.probes.val_candidates <k> [--T 3.5,5.5] [--cell all,nom]
  -> <logs>/ctrl116/diag/valcand/<k>__<key>__<cell>_T<T>.json (resumable) + a '[valcand]' table
"""
import argparse
import json
import os
import sys

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.probes import stage_table as ST
from wnn.control_bench.registry.run_log import val_units
from wnn.control_bench.scoring import track as TK
from wnn.control_bench.scoring.published import load_candidate, load_published, load_run

PUBLISHED = "PUBLISHED"


def cache_dir():
	return os.path.join(str(BenchPaths.from_env().logs), "ctrl116", "diag", "valcand")


def candidates(k):
	"""[(key, spec, genome)] in stage order, keyed as the stage table keys them (LABEL#i)."""
	from wnn.control.ckpt_cells import arch_only_indices
	from wnn.control.phased_ga import _stage_entries_from_checkpoints, _stage_select_top_k
	_, _, a, _ = load_run(k)
	d = BenchPaths.from_env().runs / os.path.basename(str(a.save_stage_checkpoints).rstrip("/"))
	out = []
	for label, spec, res in _stage_entries_from_checkpoints(str(d), top_k=_stage_select_top_k(a), allow_arch_only=True):
		pop = list(res.final_population)
		if arch_only_indices(pop):
			sys.exit(f"{k} {label}: arch-only candidates need the train-seed retrain the live stage-select does — not built here")
		out += [(f"{label}#{i}" if len(pop) > 1 else label, spec, g) for i, g in enumerate(pop)]
	return out


def scored(k, key, pc, cell, t, laps, units):
	"""One candidate's VAL-unit track summary, cached."""
	p = os.path.join(cache_dir(), f"{k}__{key.replace('#', '')}__{cell}{TK.C.pos_sensor_tag()}_T{t:g}.json")
	if os.path.exists(p):
		return json.load(open(p))
	u, m, _ = TK.score_pc(pc, cell, t, laps, units)
	s = TK.summary(k, pc.tag, cell, t, u, m, laps)
	s.update(candidate=key, units_kind="VAL", unit_seeds=list(units))
	json.dump(s, open(p + ".tmp", "w"))
	os.replace(p + ".tmp", p)
	return s


def run(k, cells, periods, laps):
	units = val_units(TK.ids.wnn_tag(k))
	rows = {PUBLISHED: {}}
	pub = load_published(k)
	for cell in cells:
		for t in periods:
			rows[PUBLISHED][(cell, t)] = scored(k, PUBLISHED, pub, cell, t, laps, units)
	for key, spec, genome in candidates(k):
		pc = load_candidate(k, spec, genome)
		rows[key] = {(cell, t): scored(k, key, pc, cell, t, laps, units) for cell in cells for t in periods}
	return pub, rows


def gate(rows, head):
	"""The headline candidate reproduces the published winner on every (cell, T) — else the checkpoint is not it."""
	if head not in rows:
		return f"GATE n/a: headline {head!r} is not a checkpoint candidate key {sorted(rows)}"
	bad =[ct for ct, s in rows[PUBLISHED].items() if (rows[head][ct]["fails"], rows[head][ct]["rmse_xy"]) != (s["fails"], s["rmse_xy"])]
	return "gate ok (headline == published on every cell/T)" if not bad else f"GATE FAIL: headline {head} != published on {bad}"


def table(k, pub, rows, cols):
	sel = ST.parse(pub.txt)
	head = ST.headline(pub.txt)
	lines = [f"[valcand] {k}  stage-select headline {head}  (20 VAL units x 100 eps; succ % / RMSExy m / fails)",
	         f"  {'candidate':11s} {'VAL sel (stb/err/stdy  R)':27s} " + " ".join(f"{c}@T{t:g}".rjust(24) for c, t in cols)]
	for key, r in rows.items():
		v = sel.get(key, {})
		vs = f"{v['val_stable']:5.1f}/{v['val_err']:4.2f}/{v['val_steady'] or 0:4.2f} R={v['R'] or 0:4.1f}" if v else "-"
		mark = " <-H" if key == head else ""
		lines.append(f"  {key + mark:11s} {vs:27s} " + " ".join(
			f"{r[ct]['success_pct']:5.1f} {r[ct]['rmse_xy']:.4f} {r[ct]['fails']:4d}".rjust(24) for ct in cols))
	return lines + ["  " + gate(rows, head)]


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("controllers", nargs="+")
	ap.add_argument("--T", default="3.5")
	ap.add_argument("--cell", default="all")
	ap.add_argument("--laps", type=float, default=4.0)
	o = ap.parse_args()
	os.makedirs(cache_dir(), exist_ok=True)
	cells, periods = o.cell.split(","), [float(x) for x in o.T.split(",")]
	for k in o.controllers:
		pub, rows = run(k, cells, periods, o.laps)
		print("\n".join(table(k, pub, rows, [(c, t) for c in cells for t in periods])), flush=True)


if __name__ == "__main__":
	main()
