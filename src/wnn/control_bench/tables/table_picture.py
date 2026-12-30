"""The coloured usual tables as they reach Luiz (30/12/2026): as terminal text the result-tables mod draws inside the reply (`shown`), or on request as one picture (`picture`). Long note lines wrap at the tables' width; a table line never does.
Sizes come from the text itself, so a new row makes the picture taller and nothing is cut off."""
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

from wnn.control_bench.tables.goal_colour import CODE, html_page

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
MOST = 236                      # characters of one record on Luiz's screen
CHAR, LINE, EDGE = 7.83, 16.25, 13   # px: a character and a line of html_page's 13 px Menlo, and the margin around the text


def width_of(line: str) -> int:
	return len(CODE.sub("", line))


def wrapped(line: str, width: int) -> list:
	"""A note line broken at its spaces; a table line as it is. Colour codes take no room."""
	if width_of(line) <= width:
		return [line]
	if any(c in line for c in "│─"):
		raise ValueError(f"a table line of {width_of(line)} characters, at most {MOST}: {line[:60]}")
	out = [""]
	for word in line.split(" "):
		if out[-1] and width_of(out[-1]) + 1 + width_of(word) > width:
			out.append(word)
		else:
			out[-1] += (" " if out[-1] else "") + word
	return out


def fitted(text: str) -> list:
	"""The lines of the picture: the tables as printed, the notes wrapped at the widest table line."""
	lines = text.rstrip("\n").split("\n")
	tables = [width_of(x) for x in lines if any(c in x for c in "│─┼")]
	if tables and max(tables) > MOST:
		raise ValueError(f"a table line of {max(tables)} characters, at most {MOST}")
	return [part for x in lines for part in wrapped(x, max(tables, default=MOST))]


def shown(text: str, folder: Path, name: str) -> str:
	"""Coloured text -> a new file of its own in `folder` for the terminal (tools/claude-mods/result-tables draws it in the reply); its name. Never rewritten: an old reply keeps its table."""
	folder.mkdir(parents=True, exist_ok=True)
	stem = f"{name}_{datetime.now():%Y%m%d_%H%M%S}"
	(folder / f"{stem}.ansi").write_text("\n".join(fitted(text)) + "\n")
	return stem


def picture(title: str, text: str, png: Path) -> Path:
	"""Coloured text -> `png` (and the page beside it), drawn anew."""
	lines = fitted(text)
	page = png.with_suffix(".html")
	page.write_text(html_page(title, "\n".join(lines)))
	size = (int(max(map(width_of, lines)) * CHAR + 4 * EDGE), int(len(lines) * LINE + 4 * EDGE))
	new = png.with_suffix(".new.png")
	with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as own:
		subprocess.run([CHROME, "--headless=new", f"--user-data-dir={own}", "--hide-scrollbars", "--force-device-scale-factor=2", f"--window-size={size[0]},{size[1]}", f"--screenshot={new}", page.as_uri()],
			check=True, timeout=60, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
	return new.replace(png)
