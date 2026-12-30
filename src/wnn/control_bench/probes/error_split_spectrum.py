"""CTRL-222: at which frequency does the lean shake, and what part of the sideways motion does it make? As flown and with one thing away, on PRIVATE drones. REPORT-ONLY.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.probes.error_split_spectrum --who ctrl216_s1,pid --tasks hold,3.5 --off as_flown,everything --out FILE.yaml

Cosine-transform power of the lean error (deg2) and of the sideways position error (cm2), mean over the flights, summed in BANDS (Hz); the path's own harmonics are taken out first on the figure-8.
"""
import argparse
import os

import numpy as np
from scipy.fft import dct

from wnn.control_bench.probes import error_split as ES
from wnn.control_bench.probes.error_split_flights import EVERY, FIRST, HOLD_FROM_S, Flights, changes
from wnn.io import research_yaml as ry

BANDS = (0.0, 0.15, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 51.0)


def bands(x, dt: float) -> list:
	x = x - x.mean(0)
	power = (dct(x, axis=0, norm="ortho") ** 2).sum(1) / len(x)
	return np.histogram(np.arange(len(x)) / (2 * len(x) * dt), BANDS, weights=power)[0]


def rest(fl: Flights, r) -> tuple:
	"""(lean error in deg, sideways position error in cm) of one flight without its mean and its path harmonics, and dt."""
	k = r[:, 2].astype(int)
	at = np.flatnonzero(k > (HOLD_FROM_S * 1000 if fl.period is None else 1000))[EVERY - 1::EVERY]
	lean, e, t = np.degrees(ES.lean(ES.thrust_axis(r[at, 24:28]), fl.path(k[at])))[:, :2], 100 * r[at, 13:15], r[at, 3]
	if fl.period is not None:
		lean, e = (ES.harmonics(t, x, fl.period)[2] for x in (lean, e))
	return lean, e, float(t[1] - t[0])


def measure(who: str, task: str, name: str, drones: int, flights: int) -> dict:
	import inspect
	lean, place = [], []
	for d in range(FIRST, FIRST + drones):
		fl = Flights(who, task, d)
		b = inspect.signature(fl.call.real).bind(*fl.call.args, **fl.call.kwargs)
		b.apply_defaults()
		for _, r in fl.rows(changes(b.arguments)[name], flights):
			if len(r) == int(fl.named["steps"]) and np.linalg.norm(r[:, 13:16], axis=1).max() <= 1.0:
				a, e, dt = rest(fl, r)
				lean.append(bands(a, dt))
				place.append(bands(e, dt))
	return dict(who=who, task=task, off=name, flights=len(lean), lean_deg2=np.mean(lean, 0).round(4).tolist(), sideways_cm2=np.mean(place, 0).round(4).tolist())


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--who", required=True)
	ap.add_argument("--tasks", default="hold")
	ap.add_argument("--off", default="as_flown")
	ap.add_argument("--drones", type=int, default=5)
	ap.add_argument("--flights", type=int, default=32)
	ap.add_argument("--out", required=True)
	o = ap.parse_args()
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("ctrl222: set ALLIN_POS_SENSOR=mocap (the standard read)")
	rows = [measure(w, t, n, o.drones, o.flights) for w in o.who.split(",") for t in o.tasks.split(",") for n in o.off.split(",")]
	ry.dump(dict(split="private", bands_hz=list(BANDS), rows=rows), o.out)
	for r in rows:
		print(f"[ctrl222] {r['who']} {r['task']} {r['off']} lean deg2 {r['lean_deg2']} sideways cm2 {r['sideways_cm2']}", flush=True)


if __name__ == "__main__":
	main()
