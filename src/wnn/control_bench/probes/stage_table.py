"""CTRL-116 #0 (c): the stage-select STAGE TABLE of a flown run's .out, as data (phased_ga prints it once, after the
union ranking over the top-K of every stage on the VAL units):

    GRID#0         val 68.5%/4.63°/3.26°      rw -18.49 ... fit=0.0207 p99=6.84° R=5.0
    NEURONS#1      val 66.7%/4.66°/3.11°      rw -18.52 ... fit=0.0471 p99=6.38° R=4.0  <- HEADLINE
"""
import re

ROW = re.compile(r"^\s+([A-Z]+(?:#\d+)?)\s+val ([\d.]+)%/([\d.]+)°/([\d.]+|n/a)°?\s.*?fit=([-\d.]+)"
                 r"(?:\s+p99=([\d.]+|inf)°?)?(?:\s+R=([\d.]+))?(\s+<- HEADLINE)?\s*$")
HEADLINE = re.compile(r"\[stage-select\] HEADLINE stage=(\w+) genome=(\S+)")


def parse(text):
	"""{candidate key: dict(val_stable, val_err, val_steady, fit, p99, R, headline)} of the LAST stage table in text."""
	start = text.rfind("STAGE TABLE")
	rows = {}
	for line in text[start:].splitlines() if start >= 0 else []:
		m = ROW.match(line)
		if m:
			rows[m.group(1)] = _row(m)
	return rows


def _row(m):
	num = lambda s: float(s) if s not in (None, "n/a") else None
	return dict(val_stable=num(m.group(2)), val_err=num(m.group(3)), val_steady=num(m.group(4)), fit=num(m.group(5)),
	            p99=num(m.group(6)), R=num(m.group(7)), headline=bool(m.group(8)))


def headline(text):
	"""The '[stage-select] HEADLINE ... genome=<key>' key, or None."""
	m = HEADLINE.search(text)
	return m.group(2) if m else None
