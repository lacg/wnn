"""WNN-11 P1b: per-bank feature-unit dependence tables from a published genome's own training records, the physics
validation, and the combined FSN prior.

  measure <k>   records (probes/fsn_records.py) on the figure-8 at each --periods (and 'hold' if listed), then per
                regime and pooled: NMI, label-aware synergy per bank (y = the teacher's bank label), |Spearman|
                (ram_controller.feature_dependence_tables, ABI 87) -> <logs>/wnn11/dep_<k>.json (+ records_<k>.npz)
  validate DEP.json ...   where the physics pairs (fsn_tables/physics_v1.json) rank, per bank and measure
  combine DEP.json ...    trace table (mean data rank over the given seeds, pooled regime) + the P1b table
                          (fsn_combine.py rule) -> --trace-out / --out. --measure synergy (default, p1b_v1) | nmi
                          (the NMI mix, p1b_nmi_v1: coll_cmd excluded from the rank, fsn_combine.DATA_EXCLUDED_UNITS)

  nice -n 15 python -m wnn.control_bench.probes.fsn_dependence measure l2bnmp_mocap_trpl2h5otb10_s1 --eps 24
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from wnn.control.fsn_combine import DATA_EXCLUDED_UNITS, DEFAULT_ALPHA, combine, nmi_rank, synergy_rank
from wnn.control.fsn_coupling import BANKS, CouplingTable, load_json, strong_pairs
from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.probes import fsn_records as FR

PHYSICS = "physics_v1"
MEASURES = ("NMI", "synergy", "joint MI", "Spearman")


def out_dir(override: str | None) -> Path:
	"""--out-dir, else <logs>/wnn11 (output only)."""
	d = Path(override) if override else BenchPaths.from_env().logs / "wnn11"
	d.mkdir(parents=True, exist_ok=True)
	return d


def units_for(names: list[str], physics: dict) -> dict[str, list[str]]:
	"""The physics unit list restricted to this layout (twins merged); a row the table does not name is its own unit."""
	units = {u: [m for m in ms if m in names] for u, ms in physics["units"].items()}
	units = {u: ms for u, ms in units.items() if ms}
	covered = {m for ms in units.values() for m in ms}
	units.update({n: [n] for n in names if n not in covered})
	return units


def laps_for(t, laps, max_s):
	return laps if t is None else min(float(laps), float(max_s) / float(t))


def collect(pc, periods, o):
	"""{regime label: (features, labels)} of the kept rows per regime."""
	from wnn.control_bench.probes.sat_probe import period_label
	from wnn.control.feature_layout import feature_names
	names, out = feature_names(pc.spec), {}
	for t in periods:
		f, y, ep, steps = FR.sample(pc, t, laps_for(t, o.laps, o.max_s), o.eps, o.seed)
		keep = FR.keep_rows(f, ep, names, FR.ramp_rows(t, ep, steps, float(pc.ec0.dt)))
		out[period_label(t)] = (f[keep], y[keep])
		print(f"[fsn-dep] {period_label(t)}: {int(keep.sum())}/{len(keep)} rows kept ({o.eps} eps)", flush=True)
	return names, out


def tables(features, labels, names, cuts, units, bins):
	"""One regime's tables as JSON-ready lists."""
	from wnn.control import _accel as ra
	idx = [[names.index(m) for m in ms] for ms in units.values()]
	t = ra.feature_dependence_tables(np.ascontiguousarray(features, dtype=np.float32), np.ascontiguousarray(labels, dtype=np.float32),
	                                 [list(map(float, cuts[n])) for n in names], idx, int(bins))
	syn, jmi, lmi = np.asarray(t["synergy"]), np.asarray(t["joint_mi"]), np.asarray(t["label_mi"])
	return dict(rows=int(len(features)), nmi=np.round(t["nmi"], 6).tolist(), spearman=np.round(t["spearman"], 6).tolist(),
	            synergy={b: np.round(syn[k], 6).tolist() for k, b in enumerate(BANKS)},
	            joint_mi={b: np.round(jmi[k], 6).tolist() for k, b in enumerate(BANKS)},
	            label_mi={b: np.round(lmi[k], 6).tolist() for k, b in enumerate(BANKS)},
	            unit_entropy=np.round(t["unit_entropy"], 6).tolist(), label_entropy=np.round(t["label_entropy"], 6).tolist())


def cached(path: Path):
	"""(names, {regime: (features, labels)}) of a records_<k>.npz."""
	z = np.load(path)
	return [str(n) for n in z["names"]], {k[:-2]: (z[k], z[k[:-2] + "_y"]) for k in z.files if k.endswith("_x")}


def records(o, pc):
	"""Fly (and cache) the records, or read the cache with --from-records."""
	from wnn.control_bench.probes.sat_probe import parse_periods
	path = out_dir(o.out_dir) / f"records_{o.k}.npz"
	if o.from_records:
		return cached(path)
	names, regimes = collect(pc, parse_periods(o.periods), o)
	np.savez_compressed(path, names=np.array(names), **{f"{r}_{part}": arr for r, (f, y) in regimes.items() for part, arr in (("x", f), ("y", y))})
	return names, regimes


def measure(o):
	from wnn.control_bench.probes.sat_probe import all_cuts
	from wnn.control_bench.scoring.published import load_published
	pc = load_published(o.k)
	(names, regimes), cuts = records(o, pc), all_cuts(pc)
	units = units_for(names, load_json(PHYSICS))
	pooled = (np.concatenate([f for f, _ in regimes.values()]), np.concatenate([y for _, y in regimes.values()]))
	res = {r: tables(f, y, names, cuts, units, o.label_bins) for r, (f, y) in {**regimes, "pooled": pooled}.items()}
	dep = dict(version=f"dep_{o.k}", controller=o.k, tag=pc.tag, periods=o.periods, eps=o.eps, seed=o.seed, laps=o.laps,
	           max_s=o.max_s, label_bins=o.label_bins, units=units, banks=list(BANKS), regimes=res)
	path = out_dir(o.out_dir) / f"dep_{o.k}.json"
	path.write_text(json.dumps(dep))
	print(f"[fsn-dep] {o.k} -> {path}")
	print("\n".join(validation_lines([dep], "pooled")))


def pair_pct(m: np.ndarray, i: int, j: int) -> float:
	"""Percentile (0-100, mid-rank ties) of pair (i, j) among the unordered off-diagonal pairs of `m`."""
	iu = np.triu_indices(m.shape[0], 1)
	vals, v = m[iu], m[i, j]
	return 100.0 * (np.sum(vals < v) + 0.5 * (np.sum(vals == v) - 1)) / max(len(vals) - 1, 1)


def measures(reg: dict, bank: str) -> dict[str, np.ndarray]:
	return {"NMI": np.asarray(reg["nmi"]), "synergy": np.asarray(reg["synergy"][bank]), "joint MI": np.asarray(reg["joint_mi"][bank]),
	        "Spearman": np.asarray(reg["spearman"])}


def pair_rows(deps: list[dict], regime: str, bank: str, physics: dict):
	"""[(a, b, group, strength, {measure: (mean pct over seeds, mean value)})] for the bank's physics pairs."""
	names = list(deps[0]["units"])
	rows = []
	for p in physics["pairs"].get(bank, []):
		i, j = names.index(p["a"]), names.index(p["b"])
		per = [measures(d["regimes"][regime], bank) for d in deps]
		stats = {m: (float(np.mean([pair_pct(x[m], i, j) for x in per])), float(np.mean([x[m][i, j] for x in per]))) for m in per[0]}
		rows.append((p["a"], p["b"], p["group"], p["s"], stats))
	return rows


def validation_lines(deps: list[dict], regime: str) -> list[str]:
	physics, lines = load_json(PHYSICS), []
	for bank in BANKS:
		rows = pair_rows(deps, regime, bank, physics)
		lines.append(f"| bank {bank} ({regime}) | group | s | NMI pct (val) | synergy pct (bits) | joint MI pct (bits) | Spearman pct (val) |")
		lines.append("|---|---|---|---|---|---|---|")
		lines += [f"| {a}-{b} | {g} | {s} | " + " | ".join(f"{st[m][0]:.0f} ({st[m][1]:.3f})" for m in MEASURES) + " |"
		          for a, b, g, s, st in rows]
		lines.append(verdict_line(bank, rows))
		lines.append("")
	return lines


def verdict_line(bank, rows) -> str:
	h = [r for r in rows if r[3] == "H"]
	frac = {m: sum(r[4][m][0] >= 75.0 for r in h) for m in MEASURES}
	return f"bank {bank}: H pairs in the top quartile — " + ", ".join(f"{m} {frac[m]}/{len(h)}" for m in frac)


def trace_table(deps: list[dict], version: str, measure: str = "synergy") -> CouplingTable:
	"""Mean data rank over the seeds (pooled regime), per bank: the label-aware synergy rank, or the (bank-free) NMI
	rank with DATA_EXCLUDED_UNITS out of the population."""
	names = list(deps[0]["units"])
	if measure == "synergy":
		tabs = {b: np.mean([synergy_rank(np.asarray(d["regimes"]["pooled"]["synergy"][b])) for d in deps], axis=0) for b in BANKS}
	elif measure == "nmi":
		n = np.mean([nmi_rank(np.asarray(d["regimes"]["pooled"]["nmi"]), names) for d in deps], axis=0)
		tabs = {b: n for b in BANKS}
	else:
		raise ValueError(f"fsn combine: measure {measure!r} not in (synergy, nmi)")
	return CouplingTable(units=deps[0]["units"], tables=tabs, version=version)


TRACE_MEASURE = {"synergy": "synergy_rank (pooled, mean over seeds)",
                 "nmi": f"nmi_rank (pooled, mean over seeds; excluded units {list(DATA_EXCLUDED_UNITS)})"}
COMBINE_RULE = {"synergy": "C_b = alpha*P_b + (1-alpha)*D_b; co-groups forced to 1 (fsn_combine.py)",
                "nmi": f"C_b = alpha*P_b + (1-alpha)*N, N = NMI rank without {list(DATA_EXCLUDED_UNITS)}; co-groups forced to 1 (fsn_combine.py)"}


def combine_main(o):
	deps = [json.loads(Path(p).read_text()) for p in o.dep]
	tr = trace_table(deps, o.trace_version, o.measure)
	_write(o.trace_out, dict(tr.to_json(), measure=TRACE_MEASURE[o.measure], sources=[d["version"] for d in deps]))
	physics = load_json(PHYSICS)
	c = combine(physics, None if o.alpha == 1.0 else tr, o.alpha)
	meta = {k: physics[k] for k in ("quanta", "level_masks", "co_groups", "not_sign_symmetric", "strength")}
	_write(o.out, dict(c.to_json(), alpha=o.alpha, rule=COMBINE_RULE[o.measure], **meta))


def _write(path, obj):
	Path(path).write_text(json.dumps(obj, indent=1))
	print(f"[fsn-dep] -> {path}")


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	sub = ap.add_subparsers(dest="cmd", required=True)
	m = sub.add_parser("measure")
	m.add_argument("k")
	m.add_argument("--periods", default="3.5,5.5,15", help="comma list of figure periods (s); 'hold' = hover")
	m.add_argument("--eps", type=int, default=24)
	m.add_argument("--laps", type=float, default=4.0)
	m.add_argument("--max-s", type=float, default=30.0, help="cap on laps * T (s) per episode")
	m.add_argument("--seed", type=int, default=111)
	m.add_argument("--label-bins", type=int, default=8)
	m.add_argument("--out-dir", default=None, help="default <logs>/wnn11")
	m.add_argument("--from-records", action="store_true", help="re-table the cached records_<k>.npz (no flight)")
	v = sub.add_parser("validate")
	v.add_argument("dep", nargs="+")
	v.add_argument("--regime", default="pooled")
	c = sub.add_parser("combine")
	c.add_argument("dep", nargs="+")
	c.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
	c.add_argument("--measure", choices=("synergy", "nmi"), default="synergy",
	               help="data term: label-aware synergy rank (p1b_v1) or the NMI rank without coll_cmd (p1b_nmi_v1)")
	c.add_argument("--trace-version", default="trace_otb10_v1")
	c.add_argument("--trace-out", required=True)
	c.add_argument("--out", required=True)
	o = ap.parse_args()
	if o.cmd == "measure":
		measure(o)
	elif o.cmd == "validate":
		print("\n".join(validation_lines([json.loads(Path(p).read_text()) for p in o.dep], o.regime)))
	else:
		combine_main(o)


if __name__ == "__main__":
	main()
