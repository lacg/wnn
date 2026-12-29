"""Cell formatting of the controller tables: the floored stable %, the ceiled att-fail %, the track-fail %, the
per-seed cell dicts (moved verbatim from scripts/ctrl_seed_table.py, CTRL-124)."""
import math
import statistics
from pathlib import Path

from wnn.control_bench.scoring.level_attitude import out_path as level_path
from wnn.control_bench.tables.constants import UNITS_EPS
from wnn.io import research_yaml as ry


def track_fail_pct(lost, episodes) -> str:
	"""CTRL-110: the column's cell ('?' when the cache predates it)."""
	return "?" if lost is None or not episodes else "%.2f" % (100.0 * lost / episodes)


def succ_pct(lost, episodes) -> str:
	"""Luiz 21/12: 100 - the PRINTED track-fail %, so the two columns always add up to 100 ('?' when the cache predates it)."""
	return "?" if lost is None or not episodes else "%.2f" % (100.0 - float(track_fail_pct(lost, episodes)))


def att_fail_pct(fails, episodes, digits=2) -> float:
	"""CTRL-114: the old stable % as a FAIL rate, CEILED (the mirror of stable's floor: one fail never prints 0)."""
	f = 10 ** digits
	return math.ceil(100.0 * fails / episodes * f - 1e-9) / f


def opt(v, fmt) -> str:
	return "?" if v is None else fmt % v


def raw_of(d) -> tuple:
	"""The per-row raw tuple: (err, steady, pos, fails, pos_ok, track_fail, n_succ, tilt_succ, pos_succ), then the CTRL-193 level
	attitude (fails, err, tilt, heading; None = not flown). An ordinary-day read has no steady. The first four are the classical-law read (runs.log, --wide)."""
	level = d.get("level") or {}
	return (d["err"], d.get("steady"), d["pos"], d["fails"], d.get("pos_ok"), d.get("track_fail"), d.get("n_succ"),
		d.get("tilt_succ"), d.get("pos_succ"), *(level.get(k) for k in ("fails", "err", "tilt", "heading")))


def with_level(d: dict, stored: Path) -> dict:
	"""A stored hold read + its level attitude (scoring/level_attitude.py), when that was flown."""
	p = level_path(stored)
	return {**d, "level": ry.load(p)} if ry.exists(p) else d


def pooled_succ(raws, i):
	"""A success-only mean over several seeds, weighted by each seed's n_succ (None if any seed lacks it)."""
	if not raws or any(len(r) <= i or r[i] is None or r[6] is None for r in raws):
		return None
	n = sum(r[6] for r in raws)
	return sum(r[i] * r[6] for r in raws) / n if n else None


def floor_to(x: float, digits: int) -> float:
	f = 10 ** digits
	return math.floor(x * f + 1e-9) / f


def stable_pct(fails: int, episodes: int, digits: int) -> float:
	return floor_to(100.0 * (1 - fails / episodes), digits)


def mean_or_dash(vals, fmt):
	vals = [v for v in vals if v is not None]
	return fmt % statistics.mean(vals) if vals else "–"


def mean_min(vals: list) -> str:
	"""The mean training minutes of a row's seeds; '?' when one is not known (never a partial mean)."""
	return "?" if not vals or None in vals else mean_or_dash(vals, "%.0f")


def fmt_tb(cells, mins) -> dict:
	"""Formatted tie-breaker cells: '?' when the value is unknown."""
	return {"tb": (cells, mins), "cells": "?" if cells is None else "%.3f" % (cells / 1e6),
		"min": "?" if mins is None else "%.0f" % mins}


def mean_tb(cols) -> dict:
	"""Mean tie-breakers over the given finished cells; '?' if any is unknown."""
	vals = list(zip(*(c["tb"] for c in cols)))
	avg = lambda v: None if any(x is None for x in v) else statistics.mean(v)  # noqa: E731
	return fmt_tb(avg(vals[0]), avg(vals[1]))


def fmt_cell(row) -> dict:
	"""One seed's formatted cells from its raw tuple (raw_of; a runs.log END row has only the first 4)."""
	err, steady, pos, fails = row[:4]
	at = lambda i: row[i] if len(row) > i else None  # noqa: E731
	return {"raw": row, "pos_ok": opt(at(4), "%.3f"), "track_fail": track_fail_pct(at(5), UNITS_EPS),
		"stable": "%.1f" % stable_pct(fails, UNITS_EPS, 1), "att_fail": "%.1f" % att_fail_pct(fails, UNITS_EPS, 1),
		"err": opt(err, "%.2f"), "steady": opt(steady, "%.2f"), "pos": "%.3f" % pos, "fails": "%d" % fails,
		"pos_succ": opt(at(8), "%.3f"), "tilt": opt(at(7), "%.2f")}


def parse_seeds(text: str) -> list:
	out = []
	for part in text.split(","):
		lo, _, hi = part.partition("-")
		out += list(range(int(lo), int(hi or lo) + 1))
	return out
