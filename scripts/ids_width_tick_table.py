#!/usr/bin/env python3
"""unswr width table for the hourly tick (Luiz 18/11/2026): C (64b) | 80 (IDS62) | 96 (IDS63), per seed.

Cell = the flow's LAST GA phase (ga_neurons, or ga_connections for IDS-78), best_f1, test_point final, margin_val_cal, TEST (test_summaries.threshold_metadata).
Classical rows on top = Luiz's target rows (same random_3way TEST): untuned RF/XGB defaults, VAL-calibrated threshold,
mean±SD over 5 seeds r20419-23, from docs/baselines/unsw_3way/bl_random_3way_{thermo64,thermo64_cutE,raw}.yaml. Classical source story = Plane IDS-10 (rs=42 single fit + this 5-seed update, 18/11).
"""
import sqlite3
import sys
from datetime import datetime, timezone
import os as _os
from pathlib import Path as _Path


def _bootstrap() -> None:
	"""WNN-12: wnn.io needs libyaml + the wnn package; the tick runs this with the system python3 -> re-run under the wnn
	venv, with this checkout's src first on sys.path (same as scripts/ctrl_seed_table.py)."""
	sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
	try:
		import yaml  # noqa: F401
	except ImportError:
		venv = "/Users/lacg/wnn/wnn/bin/python"
		_os.execv(venv, [venv, *sys.argv])


_bootstrap()
from wnn.io import research_yaml as ry

DB = "file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"
SEEDS = (20421, 20422, 20423, 20424, 20425, 20426, 20427, 20428, 20429, 20430)
# 01/12 (Luiz: show the flying experiment): s4/s5 = IDS-86 FRESH seeds. Their E and G live in ONE flow
# (IDS86-G-...-r2042x: grid -> GA Neurons = E cell, graft = G cell); RA/RW are later graft-only flows sourced from it.
FRESH = (20424, 20425, 20426, 20427, 20428, 20429, 20430)  # 03/12: r20426-30 = n=10 hosts (IDS-89 AB confirmation)
CONTROLS = {20421: 7567, 20422: 7568, 20423: 7569}
ARMS = ("E", "G", "GW")  # 08/12 (Luiz): discarded arms dropped from the tick (RA/RW controls, A, AB reverted 06/12); was ("E", "G", "RA", "RW", "GW", "A", "AB"). 02/12 late: + A / AB = IDS-89 T-graft (narrow T ladder / + feature quota), paired vs GW (prereg docs/ids89_t_graft_prereg.md). 02/12: + GW = IDS-88 G-wide (strata_v2wide) graft-only on the same sources (prereg docs/ids88_gwide_prereg.md). 01/12 (Luiz): swapped to IDS-86 graft arms (G focused | RA anchored-random | RW random, all on E's GA winners; prereg docs/ids86_focused_graft_prereg.md). Before: ("E", "E+conn", "E+rot", "E500")  # 25/11 (Luiz): IDS-71 closed (C+E adopted <=64b); now E (IDS-70, control) | IDS-78 GA Connections | IDS-76 fold rotation | IDS-79 max_neurons 500. Was ("C", "C+E", "E") 24/11 (Luiz): contenders only. 80 (IDS-68) + B (IDS-70, not adopted) dropped; C+E = IDS-71 (cut E on config C, <=64b)
ARM_NAME = {"80": "IDS62-unswr-%-fixb80-encoff-r{seed}", "96": "IDS63-unswr-%-fixb96-encoff-r{seed}",
	"E": "IDS70-unswr-%-fixb80-encoff-cutE-r{seed}", "C+E": "IDS71-unswr-%-b64-encoff-cutE-r{seed}", "B": "IDS70-unswr-%-fixb80-encoff-cutB-r{seed}",
	"E+conn": "IDS78-unswr-%-cutE-gaconn-r{seed}", "E+rot": "IDS76-unswr-%-cutE-foldrot-r{seed}", "E500": "IDS79-unswr-%-max500-%-cutE-r{seed}",
	"G": "IDS86-G-%-r{seed}-src%", "RA": "IDS86-RA-%-r{seed}-src%", "RW": "IDS86-RW-%-r{seed}-src%", "GW": "IDS88-GW-%-r{seed}-src%", "A": "IDS89-A-%-r{seed}-src%", "AB": "IDS89-AB-%-r{seed}-src%"}
CLASSICAL = (
	("XGB 64b", "95.53±0.00", "0.417±0.000", "99.33±0.00", "6K nodes"),
	("RF 64b", "95.32±0.07", "0.380±0.064", "99.31±0.00", "1.78M nodes"),
	# 17/12 (Luiz): same 64b input as E / G / GW (cut E, legacy top-20), bl_random_3way_thermo64_cutE.yaml = the like-for-like rows.
	("XGB 64b cut E", "95.64±0.00", "0.434±0.000", "99.35±0.00", "5K nodes"),
	("RF 64b cut E", "95.59±0.04", "0.329±0.021", "99.35±0.00", "1.97M nodes"),
	("XGB raw top-20", "95.60±0.00", "0.427±0.000", "99.34±0.00", "6K nodes"),
	("RF raw top-20", "95.81±0.07", "0.288±0.027", "99.39±0.01", "1.16M nodes"),
)
# 29/11 (Luiz): ARMS ON ROWS, seeds inside each cell ("E500   s1 | s2 | s3"), then the arm's own mean over its finished seeds.
HEADER = ("arm", "F1 % (s1..s10  μ)", "FPR % (s1..s10  μ)", "acc % (s1..s10  μ)",
	"cells/neurons (s1..s10)", "bits (s1..s10)", "hours (s1..s10)")


def flow_for(db, arm: str, seed: int):
	if seed in FRESH and arm in ("E", "G"):
		return db.execute("select id, status, started_at, completed_at from flows where name like ? and name not like '%-src%' "
			"and status != 'cancelled' order by id desc limit 1", ("IDS86-G-%%-r%d" % seed,)).fetchone()
	if arm == "C":
		return db.execute("select id, status, started_at, completed_at from flows where id=?", (CONTROLS[seed],)).fetchone()
	return db.execute("select id, status, started_at, completed_at from flows where name like ? and status != 'cancelled' "
		"order by id desc limit 1", (ARM_NAME[arm].format(seed=seed),)).fetchone()


def hours(start: str, end: str | None) -> float:
	t0 = datetime.fromisoformat(start)
	t1 = datetime.fromisoformat(end) if end else datetime.now(timezone.utc)
	return (t1 - t0).total_seconds() / 3600


PHASES = {"E": ("ga_neurons", "ga_connections"), "G": ("graft",), "RA": ("graft",), "RW": ("graft",), "GW": ("graft",), "A": ("graft",), "AB": ("graft",)}


def result(db, flow_id: int, arm: str = "") -> dict | None:
	phases = PHASES.get(arm, ("ga_neurons", "ga_connections", "graft"))
	row = db.execute("select t.threshold_metadata, t.logical_cells, t.genome_hash, t.logical_neurons from test_summaries t "
		"join experiments e on e.id=t.experiment_id where t.flow_id=? and e.phase_type in (%s) "
		"and t.test_point='final' and t.genome_type='best_f1' order by e.id desc limit 1" % ",".join("?" * len(phases)),
		(flow_id, *phases)).fetchone()
	if not row:
		return None
	m = ry.loads(row[0])["margin_val_cal"]
	tiers = db.execute("select g.tiers_json from genomes g join experiments e on e.id=g.experiment_id "
		"where e.flow_id=? and g.genome_hash=?", (flow_id, row[2])).fetchone()
	bits = ry.loads(tiers[0])["bits_per_neuron"] if tiers else []
	# 29/11: a winner whose /api/best-genomes upload failed (HTTP 413, E500) has no genome row: neurons fall back to
	# test_summaries.logical_neurons; bits stay unknown ("?") rather than a fake 0.
	return {"f1": m["macro_f1"] * 100, "fpr": m["fpr"] * 100, "acc": m["acc"] * 100, "cells": row[1],
		"neurons": len(bits) if bits else (row[3] or 0), "bits": (min(bits), max(bits)) if bits else None}


def cell_values(db, arm: str, seed: int) -> dict:
	"""Formatted per-column strings for one arm/seed, or a status word in every column."""
	f = flow_for(db, arm, seed)
	if not f:
		return {"state": "–"}
	fid, status, started, completed = f
	if seed in FRESH and status == "running":
		# ONE flow holds both cells (E = its GA phase, G = its graft phase): show which phase is live, not "f" twice.
		ph = dict(db.execute("select phase_type, status from experiments where flow_id=?", (fid,)).fetchall())
		live = ph.get("graft") == "running" if arm == "G" else ph.get("graft") in (None, "pending")
		if arm == "G" and not live:
			return {"state": "w"}
		if arm == "E" and not live:
			r = result(db, fid, arm)
			if r:
				lo, hi = r["bits"] or ("?", "?")
				return {"f1": "%.2f" % r["f1"], "fpr": "%.3f" % r["fpr"], "acc": "%.2f" % r["acc"],
					"size": "%.2fM/%d" % (r["cells"] / 1e6, r["neurons"]), "bits": str(lo) if lo == hi else "%d-%d" % (lo, hi),
					"hours": "—", "raw": r}
	if status != "completed":
		word = STATE_WORD.get(status, status)
		extra = "%.1f" % hours(started, None) if status == "running" and started else word
		return {"state": word, "hours": extra}
	r = result(db, fid, arm)
	if not r:
		return {"state": "no-row"}
	lo, hi = r["bits"] or ("?", "?")
	return {"f1": "%.2f" % r["f1"], "fpr": "%.3f" % r["fpr"], "acc": "%.2f" % r["acc"],
		"size": "%.2fM/%d" % (r["cells"] / 1e6, r["neurons"]), "bits": str(lo) if lo == hi else "%d-%d" % (lo, hi),
		"hours": "%.1f" % hours(started, completed), "raw": r}


KEYS = ("f1", "fpr", "acc", "size", "bits", "hours")
# 29/11 (Luiz): IDS-78 GA Connections ran 60 gens on every seed but never beat its seeded elite -> the published genome
# IS E's genome (same hash), so its numbers equal E's by construction. Label it so it is not read as an independent result.
ARM_LABEL = {"E+conn": "E+conn (no gain: = E genome)", "G": "G focused graft", "RA": "RA anchored-random graft", "RW": "RW random graft", "GW": "GW G-wide graft (IDS-88)", "A": "A T-ladder 32-80 (IDS-89)", "AB": "AB A + T quota (IDS-89)"}
STATE_WORD = {"running": "f", "queued": "q", "paused": "p"}  # short words keep the table narrow (Luiz 24/11)


def seed_row(cells: list[dict], label: str) -> tuple:
	return (label,) + tuple(" | ".join(c.get(k, c.get("state", "–")) for c in cells) for k in KEYS)


def mean_row(per_seed: list[list[dict]]) -> tuple:
	"""PAIRED means: over the seeds where every arm that has any result is done; arms with none show '–'."""
	active = [a for a in range(len(ARMS)) if any("raw" in s[a] for s in per_seed)]
	common = [i for i, s in enumerate(per_seed) if all("raw" in s[a] for a in active)]
	cols = {k: [] for k in KEYS}
	for a in range(len(ARMS)):
		done = [per_seed[i][a] for i in common] if a in active else []
		if not done:
			for k in KEYS:
				cols[k].append("–")
			continue
		mean = lambda key: sum(d["raw"][key] for d in done) / len(done)  # noqa: E731
		bb = [d["raw"]["bits"] for d in done if d["raw"].get("bits")]
		lo = min(b[0] for b in bb) if bb else None
		hi = max(b[1] for b in bb) if bb else None
		cols["f1"].append("%.3f" % mean("f1"))
		cols["fpr"].append("%.3f" % mean("fpr"))
		cols["acc"].append("%.2f" % mean("acc"))
		cols["size"].append("%.2fM/%d" % (mean("cells") / 1e6, round(mean("neurons"))))
		cols["bits"].append("?" if lo is None else (str(lo) if lo == hi else "%d-%d" % (lo, hi)))
		cols["hours"].append("%.1f" % (sum(float(d["hours"]) for d in done) / len(done)))
	label = "mean s%s (paired)" % ",".join(str(i + 1) for i in common) if common else "mean (none)"
	return (label,) + tuple(" | ".join(cols[k]) for k in KEYS)


def arm_row(per_seed: list[list[dict]], a: int) -> tuple:
	"""One ROW per arm: each cell = the seeds in order (s1..s10), then the arm's own mean μ over its finished seeds."""
	cells = [per_seed[i][a] for i in range(len(per_seed))]
	done = [c for c in cells if "raw" in c]
	out = [ARM_LABEL.get(ARMS[a], ARMS[a])]
	for k in KEYS:
		vals = " | ".join(c.get(k, c.get("state", "–")) for c in cells)
		if len(done) >= 2 and k in ("f1", "fpr", "acc"):
			fmt = {"f1": "%.3f", "fpr": "%.3f", "acc": "%.2f"}[k]
			vals += "  μ" + fmt % (sum(d["raw"][k] for d in done) / len(done))
		out.append(vals)
	return tuple(out)


# 03/12 (Luiz): the per-seed cells were too wide to follow. DEFAULT = one compact row per arm: n finished seeds,
# mean±SD, and a 'live' column naming the seed(s) in flight. The per-seed view stays behind --seeds.
COMPACT_HEADER = ("arm", "n", "F1 % μ±SD", "FPR % μ±SD", "acc % μ", "cells/neurons μ", "bits", "h/seed μ", "live")
LIVE_WORD = {"f": "flying", "w": "waits for GA", "q": "queued", "p": "paused"}


def mean_sd(vals: list[float], fmt: str) -> str:
	m = sum(vals) / len(vals)
	sd = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else 0.0
	return (fmt + "±" + fmt) % (m, sd)


def live_cell(cells: list[dict]) -> str:
	"""Seeds not finished and not absent: 's6 flying 3.7h', 's6 waits for GA', ..."""
	out = []
	for i, c in enumerate(cells):
		st = c.get("state")
		if st in LIVE_WORD:
			h = " %sh" % c["hours"] if st == "f" and c.get("hours") not in (None, "f") else ""
			out.append("s%d %s%s" % (i + 1, LIVE_WORD[st], h))
	return ", ".join(out) or "—"


def compact_row(per_seed: list[list[dict]], a: int) -> tuple:
	cells = [per_seed[i][a] for i in range(len(per_seed))]
	done = [c["raw"] for c in cells if "raw" in c]
	label = ARM_LABEL.get(ARMS[a], ARMS[a])
	if not done:
		return (label, "0", "–", "–", "–", "–", "–", "–", live_cell(cells))
	bb = [d["bits"] for d in done if d.get("bits")]
	lo, hi = (min(b[0] for b in bb), max(b[1] for b in bb)) if bb else (None, None)
	bits = "?" if lo is None else (str(lo) if lo == hi else "%d-%d" % (lo, hi))
	hrs = [float(c["hours"]) for c in cells if "raw" in c and c.get("hours") not in (None, "—")]
	return (label, str(len(done)), mean_sd([d["f1"] for d in done], "%.3f"), mean_sd([d["fpr"] for d in done], "%.3f"),
		"%.2f" % (sum(d["acc"] for d in done) / len(done)),
		"%.2fM/%d" % (sum(d["cells"] for d in done) / len(done) / 1e6, round(sum(d["neurons"] for d in done) / len(done))),
		bits, "%.1f" % (sum(hrs) / len(hrs)) if hrs else "—", live_cell(cells))


def render(classical: list[tuple], seeds: list[tuple], mean: tuple | None = None, header: tuple = HEADER) -> str:
	allrows = classical + seeds + ([mean] if mean else []) + [header]
	widths = [max(len(r[i]) for r in allrows) + 2 for i in range(len(header))]

	def rule(left, mid, right, ch="─"):
		return left + mid.join(ch * w for w in widths) + right

	def line(r):
		return "│" + "│".join((" " + r[i]).ljust(widths[i]) if i == 0 else r[i].center(widths[i])
			for i in range(len(header))) + "│"

	out = [rule("┌", "┬", "┐"), line(header), rule("├", "┼", "┤")]
	out += [line(r) for r in classical]
	out += [rule("╞", "╪", "╡", "═")] + [line(r) for r in seeds]
	if mean:
		out += [rule("├", "┼", "┤"), line(mean)]
	out += [rule("└", "┴", "┘")]
	return "\n".join(out)


def main():
	db = sqlite3.connect(DB, uri=True)
	classical = [(name, f1, fpr, acc, size, "—", "—") for name, f1, fpr, acc, size in CLASSICAL]
	per_seed = [[cell_values(db, a, s) for a in ARMS] for s in SEEDS]
	seeds_line = "seeds: " + " | ".join("s%d (r%d)" % (i + 1, s) for i, s in enumerate(SEEDS))
	if "--seeds" in sys.argv:
		print(seeds_line + "   (every arm cell lists the seeds in this order, then the arm's own mean μ over its finished seeds)")
		print(render(classical, [arm_row(per_seed, a) for a in range(len(ARMS))]))
		print("f = flying (running; hours column = elapsed) · q = queued · p = paused · – = no flow · w = waits for its own flow's GA (fresh seeds: E and G are ONE flow; E = its GA phase, G = its graft phase)")
		return
	compact_classical = [(name, "—", f1, fpr, acc, size, "—", "—", "—") for name, f1, fpr, acc, size in CLASSICAL]
	print(seeds_line + "   (n = finished seeds; μ±SD over them; live = seeds in flight; --seeds for the per-seed view)")
	print(render(compact_classical, [compact_row(per_seed, a) for a in range(len(ARMS))], header=COMPACT_HEADER))
	print("live: flying = running (elapsed h) · waits for GA = the graft cell of a fresh-seed host whose E (GA) phase is still running (ONE flow) · queued · paused")


if __name__ == "__main__":
	main()
