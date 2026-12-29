"""The rows of the one controller table that changed since the previous copy, in two halves so that no line wraps in the chat (Luiz 29/12/2026; the whole
table scrolls in scripts/ctrl_table_view.sh).   python3 scripts/ctrl_changed_rows.py OLD NEW"""
import sys
from pathlib import Path

BAR = "│"   # between the hold and the figure-8 half


def table_rows(path: str) -> tuple:
	"""(the group line, the header, {arm: line}) of a printed table; the arm column ends where the header's 'n' begins."""
	lines = Path(path).read_text().splitlines()
	at = next((i for i, x in enumerate(lines) if x.startswith("arm ") and BAR in x), None)
	if at is None:
		raise SystemExit(f"no controller table in {path}:\n" + "\n".join(lines[-5:]))
	width = lines[at].index(" n ") + 1
	return lines[at], width, {x[:width].strip(): x for x in lines[at + 1:] if BAR in x}


def changed(old: str, new: str) -> str:
	head, width, rows = table_rows(new)
	before = table_rows(old)[2] if Path(old).exists() else {}
	cells = lambda x: x[width:].split()   # noqa: E731  a column that only grew wider is no change
	moved = [r for arm, r in rows.items() if arm not in before or cells(before[arm]) != cells(r)]
	out = [f"no longer shown: {', '.join(gone)}"] if (gone := [a for a in before if a not in rows]) else []
	if moved:
		left, right = zip(*(x.split(BAR) for x in (head, *moved)))
		out += ["HOLD 10 s", *(x.rstrip() for x in left), "", "FIGURE-8, T = 15 s | 5.5 s | 3.5 s", *(x[:width] + r.rstrip() for x, r in zip(left, right))]
	return "\n".join(out) or "only the notes changed"


if __name__ == "__main__":
	print(changed(*sys.argv[1:3]))
