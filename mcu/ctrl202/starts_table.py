"""CTRL-202: how each controller's flights from each start went (starts.yaml of record_ticks.py --starts), one line per controller.

  starts_table.py starts.yaml... [--first 20] [--same-as STORED_STARTS]      --same-as (CTRL-211): refuse flights that are not the stored read's own
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from wnn.io import research_yaml as ry


def line(d: dict) -> str:
	f = d["flights"]
	kept = [x for x in f if x["lost_at_ms"] is None]
	back = [x for x in f if x["crashed_at_ms"] is None and x["last_2s_distance_m"] < 1.0]
	mean = lambda k: np.mean([x[k] for x in back]) if back else float("nan")
	return (f"{d['start']:<8} {d['controller']:<10}|{len(f):>5} |{100 * len(kept) / len(f):>6.1f} {100 * len(back) / len(f):>7.1f} |{max(x['start_tilt_deg'] for x in f):>10.1f} "
	        f"{max(x['max_distance_m'] for x in f):>9.2f} |{mean('last_2s_distance_m'):>11.3f} {mean('last_2s_tilt_deg'):>10.2f}")


def moved(rows: list, stored: list) -> list:
	"""What of `rows` does not repeat `stored`: a controller flown in both must repeat every stored flight, any other must have the stored starts."""
	flown = {(d["start"], d["controller"]): d["flights"] for d in stored}
	tilts = {d["start"]: [x["start_tilt_deg"] for x in d["flights"]] for d in stored}
	bad = []
	for d in rows:
		start, name, f = d["start"], d["controller"], d["flights"]
		old = flown.get((start, name))
		if (old is not None and f[:len(old)] != old) or [x["start_tilt_deg"] for x in f[:len(tilts[start])]] != tilts[start]:
			bad.append(f"{start} {name}")
	return bad


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("starts", type=Path, nargs="+")
	ap.add_argument("--first", type=int, default=None, help="count only the first N flights of each start (20 = CTRL-202's)")
	ap.add_argument("--same-as", type=Path, default=None)
	o = ap.parse_args()
	rows = [d for p in o.starts for d in ry.load_records(p)]
	if o.same_as is not None:
		bad = moved(rows, list(ry.load_records(o.same_as)))
		if bad or not rows:
			sys.exit(f"starts_table: NOT the stored flights: {bad or 'no flight'}")
		print(f"the stored flights again: {len(rows)} sets")
	print(f"{'start':<8} {'controller':<10}|{'n':>5} |{'succ %':>6} {'back %':>7} |{'worst tilt':>10} {'far m':>9} |{'end dist m':>11} {'end tilt':>10}")
	for d in sorted(rows, key=lambda d: d["start"]):
		print(line({**d, "flights": d["flights"][:o.first]}))


if __name__ == "__main__":
	main()
