#!/usr/bin/env python3
"""The usual IDS tables in the colours of the controller tables (Luiz 30/12/2026). Their three scripts print them; this lays colour over that text and changes no character.
Goal of each table: its classical row with the highest F1 (RF or XGB). F1 and acc: the gap in percent of what the goal misses to 100 %, because one percent of a 95 % F1 says little.
FPR: in percent of the goal's FPR. Seeds, means and the fixed-threshold columns are all held against that one row. Deltas, sizes and hours are not coloured.
  scripts/ids_colour_tables.py [--html FILE | --png FILE]"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = "/Users/lacg/wnn/wnn/bin/python"
if os.path.realpath(sys.prefix) != os.path.realpath("/Users/lacg/wnn/wnn"):
	os.execv(VENV, [VENV, *sys.argv])
sys.path.insert(0, str(ROOT / "src"))
from wnn.control_bench.tables.goal_colour import ANSI, CODE, SAME, grade, html_page, paint  # noqa: E402
from wnn.control_bench.tables.table_picture import picture, shown  # noqa: E402

TABLES = ("ids_width_tick_table.py", "ids95_tick_table.py", "ids_unswt_tick_table.py")
NUMBER = re.compile(r"(\d+\.\d+)(±\d+\.\d+)?")
METRICS = ("F1 %", "FPR %", "acc %")
CLASSICAL = ("RF ", "XGB ")


def ids_grade(metric: str, value: str, goal: str):
	places = min(len(value.split(".")[1]), len(goal.split(".")[1]))
	v, g = round(float(value), places), round(float(goal), places)   # the tables print 2 or 3 decimals: compare what both show
	return grade(str(v), str(g), metric != "FPR %", None if metric == "FPR %" else 100 - g)


def metrics_of(header: str) -> list:
	"""Per │-group of the header line, its metrics in order (a boxed column holds one, a block of the CIC table two)."""
	return [re.findall("F1 %|FPR %|acc %", g) if "Δ" not in g else [] for g in header.split("│")]


def numbers(group: str, metrics: list) -> list:
	"""(match, metric) for the numbers of one group: one metric = every number is its (seeds, then the mean); two = one number each."""
	found = list(NUMBER.finditer(group))
	if len(metrics) == 1:
		return [(m, metrics[0]) for m in found]
	found = found[-len(metrics):] if metrics else []
	return list(zip(found, metrics)) if len(found) == len(metrics) else []


def label(line: str) -> str:
	return line.lstrip("│ ")


def goal_of(rows: list, metrics: list) -> dict:
	"""{metric: number} of the classical row with the highest F1, and that row's own line."""
	best = {}
	for line in (r for r in rows if label(r).startswith(CLASSICAL)):
		own = {}
		for group, ms in zip(line.split("│"), metrics):
			for m, metric in numbers(group, ms):
				own.setdefault(metric, m[1])
		if "F1 %" in own and float(own["F1 %"]) > float(best.get("F1 %", 0)):
			best = {**own, "line": line}
	return best


def paint_row(line: str, metrics: list, goal: dict) -> str:
	groups = line.split("│")
	for i, ms in enumerate(metrics[:len(groups)]):
		for m, metric in reversed(numbers(groups[i], ms)):
			if metric in goal:
				groups[i] = groups[i][:m.start()] + paint(m[0], ids_grade(metric, m[1], goal[metric])) + groups[i][m.end():]
	return "│".join(groups)


def is_header(line: str) -> bool:
	return label(line).startswith("arm ") and "F1 %" in line


def colour(text: str) -> str:
	lines, starts = text.split("\n"), []
	starts = [i for i, line in enumerate(lines) if is_header(line)]
	for a, b in zip(starts, [*starts[1:], len(lines)]):
		end = next((i for i in range(a, b) if not lines[i].strip() or lines[i].startswith("└")), b)
		metrics, body = metrics_of(lines[a]), range(a + 1, end)
		goal = goal_of([lines[i] for i in body], metrics)
		if not goal:
			continue
		for i in body:
			lines[i] = lines[i] if lines[i] == goal["line"] else paint_row(lines[i], metrics, goal)
	return "\n".join(lines)


def legend() -> str:
	n = [paint(x, x) for x in ANSI]
	return ("goal = each table's classical row with the highest F1; each number against it: " + ", ".join([*n[:2], f"{SAME} (no colour)", *n[2:]])
		+ "; F1 and acc in percent of what the goal misses to 100 %, FPR in percent of the goal's FPR\n")


def printed() -> str:
	jobs = [subprocess.Popen([sys.executable, str(ROOT / "scripts" / t)], stdout=subprocess.PIPE, text=True) for t in TABLES]
	texts = [j.communicate()[0] for j in jobs]
	if any(j.returncode for j in jobs):
		raise SystemExit("an IDS table script failed")
	return "\n".join(texts)


def main() -> None:
	p = argparse.ArgumentParser()
	p.add_argument("--html", type=Path, help="write the coloured tables to this page instead of printing them")
	p.add_argument("--png", type=Path, help="draw the coloured tables as the picture that goes to Luiz")
	p.add_argument("--shown", type=Path, help="write the coloured tables to this folder for the terminal and print the file's name")
	a = p.parse_args()
	plain = printed()
	text = colour(plain)
	if CODE.sub("", text) != plain:
		raise SystemExit("the coloured tables are not the plain ones")
	if a.shown:
		print(shown(text + legend(), a.shown, "ids"))
	elif a.png:
		picture("IDS tables", text + legend(), a.png)
	elif a.html:
		a.html.write_text(html_page("IDS tables", text + legend()))
	else:
		sys.stdout.write(text + legend())


if __name__ == "__main__":
	main()
