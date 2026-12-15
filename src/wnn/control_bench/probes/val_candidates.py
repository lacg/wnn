"""CTRL-116 #0 (c) selection probe (REPORT-ONLY, Luiz 05/12/2026): would the stage-select have picked a better TRACKER
had VAL flown the fast figure? (VAL flies the T=5.5 figure for 2 s; TEST reads T=3.5 for ramp + 4 laps.)

For one flown run: the stage-select candidates (the top-K of every stage, from the run's stage checkpoints — the same
pop[:K] phased_ga ranks, _stage_entries_from_checkpoints) are each flown through scoring/track.py's own scorer path
(score_pc, unchanged) on the run's 20 VAL units (run_log.val_units: checked disjoint from the 35 TEST units — this is
a SELECTION question, the TEST units are never touched), at each --T and --cell, under the train-seed thresholds of the
candidate's own spec (published.load_candidate). The published winner is scored the same way; GATE: the headline
candidate's rows == the published winner's (the checkpoint genome IS the published one).

  python -m wnn.control_bench.probes.val_candidates <k> [--T 3.5,5.5] [--cell all,nom]
  -> <logs>/ctrl116/diag/valcand/<k>__<key>__<cell>_T<T>.yaml (resumable) + a '[valcand]' table

CTRL-154 P4 (--population --hold-wobble [--units-max N]): is a low-wobble HOVER genome already IN the population
(selection) or nowhere (training)? Every member of the run's FINAL stage population (its stage checkpoint, whole) and
the published winner fly the stage-select VAL HOLD read (phased_ga._val_hold_term's own call: hold_select's 10 s zero
reference table, threshold_ec = the run's config, the Rust scorer's tilt_wobble_out) on the run's first N VAL units:
per candidate the VAL hold stable / err / steady and (n_diverged, mean 1-10 Hz wobble). VAL units only.
  -> <logs>/ctrl154/data/p4/<k>__<key>__u<N>.yaml (resumable) + a '[holdpop]' table

CTRL-159 A2 (--population --hold-wobble --batched [--solo-check N]): the batched VAL hold read
(phased_ga._val_hold_terms_batched, the A2 stage-select's own call) over the same final population and units, timed;
then N members flown solo through _val_hold_term on the SAME device and compared bit for bit, and every member compared
with the P4 cache above when it exists. GATE: batched == solo for every checked member.
  -> <logs>/ctrl159/data/batched/<k>__u<N>.yaml + a '[batched]' line per member and a '[batched-gate]' line
"""
import argparse
import os
import sys

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.probes import stage_table as ST
from wnn.control_bench.registry.run_log import val_units
from wnn.control_bench.scoring import track as TK
from wnn.control_bench.scoring.published import load_candidate, load_published, load_run
from wnn.io import research_yaml as ry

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
	p = os.path.join(cache_dir(), f"{k}__{key.replace('#', '')}__{cell}{TK.C.pos_sensor_tag()}_T{t:g}.yaml")
	if ry.exists(p):
		return ry.load(p)
	u, m, _ = TK.score_pc(pc, cell, t, laps, units)
	s = TK.summary(k, pc.tag, cell, t, u, m, laps)
	s.update(candidate=key, units_kind="VAL", unit_seeds=list(units))
	ry.dump(s, p)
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


def final_population(k):
	"""[(key, spec, genome)] of the run's LAST stage checkpoint, the whole carried population."""
	from wnn.control.phased_ga import _stage_entries_from_checkpoints
	_, _, a, _ = load_run(k)
	d = BenchPaths.from_env().runs / os.path.basename(str(a.save_stage_checkpoints).rstrip("/"))
	label, spec, res = _stage_entries_from_checkpoints(str(d), top_k=None, allow_arch_only=True)[-1]
	return [(f"{label}#{i}", spec, g) for i, g in enumerate(res.final_population)]


def hold_read(a, ec, spec, genome, units, train_seed, key):
	"""One candidate on the VAL HOLD read, unit by unit: the scorer's (stable, err, steady) per unit + every episode's
	wobble (rad), through phased_ga._holdout_report exactly as _val_hold_term calls it."""
	from wnn.control.hold_select import hold_value, val_hold_episode_config
	from wnn.control.phased_ga import _holdout_report
	if getattr(genome, "cells", None) is None:
		sys.exit(f"{key}: arch-only candidate (no cells) — the hold read would train on the hold episodes")
	hec, rows, pool = val_hold_episode_config(ec), [], []
	for vs in units:
		sink = []
		ds = _holdout_report(a, hec, spec, genome, None, vs, train_seed, stage_label=f"{key}-C154HOLD{vs}",
		                     wobble_sink=sink, threshold_ec=ec)
		rows.append((ds.acc * 100.0, ds.mean_attitude_error_deg, ds.mean_steady_error_deg))
		pool.extend(sink)
	n_div, wob = hold_value(pool, key)
	m = [sum(r[i] for r in rows) / len(rows) for i in range(3)]
	return dict(candidate=key, units=list(units), stable=m[0], err=m[1], steady=m[2], n_diverged=n_div, wobble_deg=wob)


def hold_population(k, n_units, max_new):
	"""Every candidate's VAL hold row (cached per candidate); at most max_new uncached ones flown per call, so a
	caller can release the scoring slot between chunks. Returns the rows read so far."""
	from wnn.seeds import resolve_seed_set
	_, _, a, ec = load_run(k)
	seeds = resolve_seed_set(base=a.base_seed, run_index=0, train=a.train_seed, test=a.test_seed, val=a.val_seed)
	units = val_units(TK.ids.wnn_tag(k))[:n_units]
	pub = load_published(k)
	d = os.path.join(str(BenchPaths.from_env().story_dir("CTRL-154")), "data", "p4")
	os.makedirs(d, exist_ok=True)
	out, new = [], 0
	for key, spec, g in [(PUBLISHED, pub.spec, pub.genome)] + final_population(k):
		p = os.path.join(d, f"{k}__{key.replace('#', '')}__u{n_units}.yaml")
		if not ry.exists(p):
			if new >= max_new:
				continue
			ry.dump(hold_read(a, ec, spec, g, units, seeds.train, key), p)
			new += 1
		out.append(ry.load(p))
		print("[holdpop]", k, ry.dumps_line(out[-1]), flush=True)
	return out


def batched_population(k, n_units, solo_check):
	"""CTRL-159 A2: the batched hold read vs the per-candidate read (timing + bitwise parity)."""
	import time
	from wnn.seeds import resolve_seed_set
	from wnn.control.phased_ga import _val_hold_term, _val_hold_terms_batched
	_, _, a, ec = load_run(k)
	seeds = resolve_seed_set(base=a.base_seed, run_index=0, train=a.train_seed, test=a.test_seed, val=a.val_seed)
	units = val_units(TK.ids.wnn_tag(k))[:n_units]
	pop = final_population(k)
	t0 = time.monotonic()
	print(f"[batched] {k}: population loaded ({len(pop)} members), batched read starts", flush=True)
	got = _val_hold_terms_batched(a, ec, pop[0][1], [(key, g) for key, _s, g in pop], units, seeds.train)
	t_batch = time.monotonic() - t0
	p4 = os.path.join(str(BenchPaths.from_env().story_dir("CTRL-154")), "data", "p4")
	rows, bad = [], []
	for key, _s, _g in pop:
		c = os.path.join(p4, f"{k}__{key.replace('#', '')}__u{n_units}.yaml")
		ref = ry.load(c) if ry.exists(c) else None
		r = dict(candidate=key, n_diverged=got[key][0], wobble_deg=got[key][1],
		         p4_equal=None if ref is None else (ref["n_diverged"], ref["wobble_deg"]) == tuple(got[key]))
		rows.append(r)
		print("[batched]", k, ry.dumps_line(r), flush=True)
	import copy
	ah = copy.copy(a)
	ah.select_hold = "gate"   # the run's own args carry the hold read OFF: _val_hold_term needs it armed (its sink)
	t0 = time.monotonic()
	for key, spec, g in pop[:solo_check]:
		solo = _val_hold_term(ah, ec, spec, g, units, seeds.train, key)
		if tuple(solo) != tuple(got[key]):
			bad.append((key, tuple(solo), tuple(got[key])))
	t_solo = (time.monotonic() - t0) / max(solo_check, 1)
	out = dict(run=k, units=list(units), members=len(pop), batched_s=t_batch, solo_s_per_member=t_solo,
	           solo_checked=solo_check, solo_mismatch=[list(b) for b in bad], rows=rows)
	d = os.path.join(str(BenchPaths.from_env().story_dir("CTRL-159")), "data", "batched")
	os.makedirs(d, exist_ok=True)
	ry.dump(out, os.path.join(d, f"{k}__u{n_units}.yaml"))
	p4n = [r["p4_equal"] for r in rows if r["p4_equal"] is not None]
	print(f"[batched-gate] {k}: {len(pop)} members x {len(units)} units batched in {t_batch:.1f} s "
	      f"(solo {t_solo:.1f} s/member -> {t_solo * len(pop):.1f} s); solo-checked {solo_check}: "
	      f"{'PASS' if not bad else 'FAIL ' + repr(bad)}; P4 cache equal {sum(p4n)}/{len(p4n)}", flush=True)
	return not bad


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("controllers", nargs="+")
	ap.add_argument("--population", action="store_true", help="CTRL-154 P4: the whole final-stage population")
	ap.add_argument("--hold-wobble", action="store_true", help="CTRL-154 P4: the VAL HOLD read + 1-10 Hz wobble")
	ap.add_argument("--units-max", type=int, default=20, help="CTRL-154 P4: the first N VAL units")
	ap.add_argument("--max-new", type=int, default=1000, help="CTRL-154 P4: fly at most this many uncached candidates")
	ap.add_argument("--batched", action="store_true", help="CTRL-159 A2: the batched hold read vs solo (timing + parity)")
	ap.add_argument("--solo-check", type=int, default=3, help="CTRL-159 A2: members re-flown solo for the bitwise check")
	ap.add_argument("--T", default="3.5")
	ap.add_argument("--cell", default="all")
	ap.add_argument("--laps", type=float, default=4.0)
	o = ap.parse_args()
	if o.population or o.hold_wobble:
		if not (o.population and o.hold_wobble):
			sys.exit("--population and --hold-wobble go together (CTRL-154 P4)")
		if o.batched:
			ok = all([batched_population(k, o.units_max, o.solo_check) for k in o.controllers])
			sys.exit(0 if ok else 1)
		for k in o.controllers:
			hold_population(k, o.units_max, o.max_new)
		return
	os.makedirs(cache_dir(), exist_ok=True)
	cells, periods = o.cell.split(","), [float(x) for x in o.T.split(",")]
	for k in o.controllers:
		pub, rows = run(k, cells, periods, o.laps)
		print("\n".join(table(k, pub, rows, [(c, t) for c in cells for t in periods])), flush=True)


if __name__ == "__main__":
	main()
