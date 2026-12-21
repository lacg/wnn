"""CTRL-172: the standard arms table of one cell, in the all-in SUMMARY layout (control_bench.tables: TableBlock
'plain' with groups, the OURS / LITERATURE blocks, the floored succ %, the figure-8 read's T 15 | 5.5 | 3.5 cells).

Rows: the reference (MPCOF eq-info TUNED, B88) on top, then each seeded arm per seed and its mean, then the rivals.
Absolute values only (no deltas). Columns per hold task: OURS err ° / steady ° / pos m / att-fails, LITERATURE succ %
(floored, 2 digits) / fails / pos m (succ eps); then the figure-8 tasks as one "T a | b | c" cell per column: succ %
(floored, 1 digit), RMSExy m, err °. '–' = not flown yet. err / steady are not read for Mellinger (prereg §3.1).
"""
import statistics

from wnn.control_bench.crossflow import roster as R
from wnn.control_bench.tables.formatting import floor_to
from wnn.control_bench.tables.table_block import TableBlock

DASH = "–"


def fmt(v, f) -> str:
	return DASH if v is None else f % v


def hold_cells(s: dict, mellinger: bool) -> list:
	if s is None:
		return [DASH] * 7
	na = mellinger
	return ["n/a" if na else "%.3f" % s["err"], "n/a" if na else "%.3f" % s["steady"], "%.3f" % s["pos"],
		"n/a" if na else "%d" % s["att_fails"], "%.2f" % floor_to(s["succ_pct"], 2), "%d/%d" % (s["lost"], s["episodes"]),
		fmt(s["pos_succ"], "%.3f")]


def fig8_cells(sums: list, mellinger: bool) -> list:
	succ = " | ".join(DASH if s is None else "%.1f" % floor_to(s["succ_pct"], 1) for s in sums)
	rmse = " | ".join(DASH if s is None or s.get("rmse_xy") is None else "%.3f" % s["rmse_xy"] for s in sums)
	err = " | ".join(DASH if s is None else ("n/a" if mellinger else "%.2f" % s["err"]) for s in sums)
	return [succ, rmse, err]


def mean_summary(sums: list):
	"""The arm's mean row over its flown seeds (pooled counts; means of the per-seed means)."""
	got = [s for s in sums if s is not None]
	if not got:
		return None
	m = lambda k: statistics.mean(s[k] for s in got) if all(s.get(k) is not None for s in got) else None  # noqa: E731
	lost, eps = sum(s["lost"] for s in got), sum(s["episodes"] for s in got)
	return {"err": m("err"), "steady": m("steady"), "pos": m("pos"), "att_fails": sum(s["att_fails"] for s in got),
		"succ_pct": 100.0 * sum(s["successes"] for s in got) / eps, "lost": lost, "episodes": eps,
		"pos_succ": m("pos_succ"), "rmse_xy": m("rmse_xy")}


def row(label: str, n, by_task: dict, hold: list, fig8: list, mellinger: bool) -> list:
	cells = [label, "" if n is None else str(n)]
	for t in hold:
		cells += hold_cells(by_task.get(t), mellinger)
	return cells + fig8_cells([by_task.get(t) for t in fig8], mellinger)


def sensing_note(c: dict) -> str:
	if c.get("sensing"):
		return f", sensing {c['sensing']}"
	return ", sensing clean" if c.get("clean") else ""


def header(hold: list, fig8: list, spec: dict) -> tuple:
	h = ["arm", "n"]
	groups = []
	for t in hold:
		secs = spec["tasks"][t]["seconds"]
		groups += [(f"HOLD {secs:g} s — OURS (every episode)", len(h) - 2), (f"HOLD {secs:g} s — LITERATURE", len(h) + 2)]
		h += ["err °", "steady °", "pos m", "att-fails", "succ %", "fails", "pos m (succ)"]
	if fig8:
		Ts = " | ".join("%g" % spec["tasks"][t]["T"] for t in fig8)
		groups.append((f"FIGURE-8 — T {Ts} s (LITERATURE)", len(h) - 2))
		h += ["succ %", "RMSExy m", "err °"]
	return tuple(h), tuple(groups)


def arm_rows(arm: str, seeds: list, sums: dict, hold: list, fig8: list) -> list:
	"""Per-seed rows + the mean row of a seeded arm."""
	rows = [row(f"{R.label(arm)} s{s}", None, sums[k], hold, fig8, False) for s, k in seeds]
	flown = [k for _, k in seeds if any(v is not None for v in sums[k].values())]
	mean = {t: mean_summary([sums[k][t] for k in flown]) for t in hold + fig8}
	return rows + [row(f"{R.label(arm)} mean", len(flown), mean, hold, fig8, False)]


def block(cell: str, role_label: str, roster: dict, sums: dict, hold: list, fig8: list, spec: dict, tag: str) -> TableBlock:
	"""sums: controller id -> task -> TaskRead.summary() or None."""
	h, groups = header(hold, fig8, spec)
	rows, seps = [], []
	for arm, seeds in roster["ref"].items():
		rows.append(row(R.label(arm) + " (ref)", 1, sums[seeds[0][1]], hold, fig8, False))
	for role in ("wnn", "head"):
		for arm, seeds in roster[role].items():
			seps.append(len(rows))
			rows += arm_rows(arm, seeds, sums, hold, fig8)
	seps.append(len(rows))
	for arm, seeds in roster["rival"].items():
		rows.append(row(R.label(arm), 1, sums[seeds[0][1]], hold, fig8, arm == "mellinger"))
	c = spec["cells"][cell]
	title = f"{tag} cell {cell} ({role_label}): stress cell {c['cell']}, plant {c['plant']}" + sensing_note(c)
	return TableBlock("plain", h, tuple(tuple(r) for r in rows), title=title, seps=tuple(s for s in seps if s > 0), groups=groups)
