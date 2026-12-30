"""Colours over the printed usual tables (Luiz 30/12/2026): the first row, MPCOF tuned, is the goal, and every other number is coloured by how far it lies from it, in percent of
the goal's number, for an angle in percent of the 5° limit of stable % (MPCOF's own tilt is near 0, so a percent of it says little): better by more than 10 % bold green, better green, the same uncoloured, worse by up to 10 % yellow, up to 50 % light red, more bold red. Colour is laid over the
finished text: without the colour codes it is the plain table, character for character."""
import html
import re

from wnn.control_bench.tables.report import Report
from wnn.control_bench.tables.table_block import TableBlock
from wnn.control_bench.tables.text_renderer import render_text, table_lines

BETTER_10, BETTER, SAME, WORSE_10, WORSE_50, WORSE = "better by more than 10 %", "better", "the same", "worse by up to 10 %", "worse by up to 50 %", "worse by more than 50 %"
ANSI = {BETTER_10: "1;38;5;46", BETTER: "38;5;71", WORSE_10: "38;5;220", WORSE_50: "38;5;210", WORSE: "1;38;5;196"}
CSS = {"1;38;5;46": "color:#00ff00;font-weight:bold", "38;5;71": "color:#5faf5f", "38;5;220": "color:#ffd700", "38;5;210": "color:#ff8787", "1;38;5;196": "color:#ff0000;font-weight:bold"}
HIGHER_IS_BETTER = ("stable %", "tilt stable %", "succ %")
MIRROR = {"att-fail %": "stable %", "fails": "stable %", "track-fail %": "succ %"}   # the rest of 100 %: the goal's 0 has no percent of its own, so it takes its partner's colour
ANGLE_LIMIT = 5.0   # degrees; the columns ending in ° (Luiz 30/12/2026)
NOT_RATED = ("arm", "controller", "n", "cells M", "KB", "params", "min")   # the goal has no number there
CODE = re.compile(r"\x1b\[([\d;]*)m")


def grade(value: str, goal: str, higher: bool, scale: float = None):
	"""The colour's name for one printed number against the goal's; None = not a number. scale: what the gap is a percent of, the goal's number when not given."""
	try:
		v, g = float(value), float(goal)
	except ValueError:
		return None
	if v == g:
		return SAME
	of = scale or abs(g)
	gap = abs(v - g) / of if of else float("inf")
	if (v > g) == higher:
		return BETTER_10 if gap > 0.1 + 1e-9 else BETTER
	return WORSE_10 if gap <= 0.1 + 1e-9 else WORSE_50 if gap <= 0.5 + 1e-9 else WORSE


def cell_grades(header: tuple, row: tuple, goal: tuple, i: int) -> list:
	"""One colour name per number of cell i (a figure-8 cell holds one per T)."""
	name = header[i]
	at = header.index(MIRROR[name]) if name in MIRROR else i
	if name in NOT_RATED:
		return []
	scale = ANGLE_LIMIT if name.endswith("°") else None
	return [grade(v, g, header[at] in HIGHER_IS_BETTER, scale) for v, g in zip(row[at].split("|"), goal[at].split("|"))]


def paint(part: str, name) -> str:
	text = part.strip()
	return part.replace(text, f"\x1b[{ANSI[name]}m{text}\x1b[0m") if text and name in ANSI else part


def paint_line(line: str, header: tuple, row: tuple, goal: tuple) -> str:
	"""The printed line of `row` with its numbers coloured, cell after cell from the left."""
	out, at = "", 0
	for i, cell in enumerate(row):
		start = line.index(cell, at)
		grades = cell_grades(header, row, goal, i)
		parts = cell.split("|") if grades else [cell]
		out += line[at:start] + "|".join(paint(p, grades[k] if grades else None) for k, p in enumerate(parts))
		at = start + len(cell)
	return out + line[at:]


def paint_table(t: TableBlock) -> str:
	lines, rows = "\n".join(table_lines(t)).split("\n"), list(t.rows)
	for k, line in enumerate(lines):
		if rows and line.lstrip("│ ").startswith(rows[0][0]):
			lines[k] = paint_line(line, t.header, rows.pop(0), t.rows[0])
	if rows:
		raise ValueError(f"rows not found in the printed table: {[r[0] for r in rows]}")
	return "\n".join(lines) + "\n"


def legend() -> str:
	return "goal = MPCOF tuned; each number against the goal's: " + ", ".join([paint(n, n) for n in ANSI][:2] + [f"{SAME} (no colour)"] + [paint(n, n) for n in ANSI][2:]) + f"; angles in percent of {ANGLE_LIMIT:g}°\n"


def coloured(report: Report) -> str:
	text = "".join(paint_table(b) if isinstance(b, TableBlock) else b + "\n" for b in report.blocks)
	if CODE.sub("", text) != render_text(report):
		raise ValueError("the coloured table is not the plain one")
	return text + legend()


def html_page(title: str, text: str) -> str:
	"""Coloured text as one HTML page, for where a terminal's colours do not show."""
	body = CODE.sub(lambda m: "</span>" if m[1] == "0" else f'<span style="{CSS[m[1]]}">', html.escape(text))
	return (f'<!DOCTYPE html><meta charset="utf-8"><title>{title}</title><body style="background:#1e1e1e;color:#d0d0d0">'
		f'<pre style="font:13px Menlo,monospace;line-height:1.25">{body}</pre></body>\n')


def page(report: Report) -> str:
	return html_page("Controller tables", coloured(report))
