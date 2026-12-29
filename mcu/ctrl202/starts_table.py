"""CTRL-202: how each controller's 20 flights from each start went (starts.yaml of record_ticks.py --starts), one line per controller."""
import argparse
from pathlib import Path

import numpy as np

from wnn.io import research_yaml as ry


def line(d: dict) -> str:
	f = d["flights"]
	kept = [x for x in f if x["lost_at_ms"] is None]
	back = [x for x in f if x["crashed_at_ms"] is None and x["last_2s_distance_m"] < 1.0]
	mean = lambda k: np.mean([x[k] for x in back]) if back else float("nan")
	return (f"{d['start']:<8} {d['controller']:<10}| {100 * len(kept) / len(f):>5.0f} {100 * len(back) / len(f):>8.0f} |{max(x['start_tilt_deg'] for x in f):>10.1f} "
	        f"{max(x['max_distance_m'] for x in f):>9.2f} |{mean('last_2s_distance_m'):>11.3f} {mean('last_2s_tilt_deg'):>10.2f}")


def main():
	ap = argparse.ArgumentParser(description=__doc__)
	ap.add_argument("starts", type=Path)
	o = ap.parse_args()
	print(f"{'start':<8} {'controller':<10}|{'succ %':>6} {'back %':>8} |{'worst tilt':>10} {'far m':>9} |{'end dist m':>11} {'end tilt':>10}")
	for d in sorted(ry.load_records(o.starts), key=lambda d: d["start"]):
		print(line(d))


if __name__ == "__main__":
	main()
