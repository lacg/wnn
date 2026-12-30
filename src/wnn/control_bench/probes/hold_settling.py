"""CTRL-222: is a hold's "standing" error (5 to 10 s) a place the drone rests at, or a way in that is not finished? PRIVATE drones, 20 s holds. REPORT-ONLY.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.probes.hold_settling --who ctrl216_s1,pid --out FILE.yaml

For each 5 s window: rms of the position error (m, all three axes) and of the window's mean error (its standing part), as flown and with one thing away; own_m = the mean error
over all flights in the last window, x y z: what no per-flight draw explains. "tilt_and_speed" = both attitude and velocity errors away, noise and delay kept (a coarse memory
needs its noise); "all" = every cause and the start offset away.
"""
import argparse
import inspect
import os

import numpy as np

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")

from wnn.control_bench.probes.error_split_flights import FIRST, Flights, changes, without  # noqa: E402
from wnn.control_bench.probes.position_response import REST_S, longer  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402

NAMES = ("as_flown", "start", "tilt_error", "speed_error", "everything", "all", "tilt_and_speed")
WINDOW = 5000


def windows(e) -> tuple:
	"""(mean square, square of the mean) of the error per 5 s window, summed over the axes. e: (steps, 3)."""
	w = np.asarray(e).reshape(-1, WINDOW, 3)
	return (w ** 2).mean(1).sum(1), (w.mean(1) ** 2).sum(1)


def settling(who: str, name: str, drones: int, flights: int) -> dict:
	kept, last, lost = [], [], 0
	for d in range(FIRST, FIRST + drones):
		fl = Flights(who, "hold", d)
		b = inspect.signature(fl.call.real).bind(*fl.call.args, **fl.call.kwargs)
		b.apply_defaults()
		away = changes(b.arguments)
		away["all"] = {**away["everything"], **away["start"]}
		away["tilt_and_speed"] = {"ordinary_day": without(list(b.arguments["ordinary_day"]), "att_mean_roll", "att_mean_pitch", "att_std_roll", "att_std_pitch", "vel_")}
		table = {"track": longer(fl.named["track"])} if "track" in fl.named else {}   # the classical scorer's hold has no reference table
		for _, r in fl.rows({**away[name], "steps": REST_S * 1000, **table}, flights):
			if len(r) == REST_S * 1000 and np.linalg.norm(r[:, 13:16], axis=1).max() <= 1.0:
				kept.append(windows(r[:, 13:16]))
				last.append(r[-WINDOW:, 13:16].mean(0))
			else:
				lost += 1
	k = np.sqrt(np.mean(kept, 0))
	return dict(who=who, away=name, flights=len(kept), lost=lost, rms_m=k[0].round(4).tolist(), standing_m=k[1].round(4).tolist(), own_m=np.mean(last, 0).round(4).tolist())


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--who", required=True)
	ap.add_argument("--away", default=",".join(NAMES))
	ap.add_argument("--drones", type=int, default=5)
	ap.add_argument("--flights", type=int, default=32)
	ap.add_argument("--out", required=True)
	o = ap.parse_args()
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("ctrl222: set ALLIN_POS_SENSOR=mocap (the standard read)")
	rows = []
	for who in o.who.split(","):
		for name in o.away.split(","):
			rows.append(settling(who, name, o.drones, o.flights))
			print(f"[ctrl222] settling {rows[-1]}", flush=True)
	ry.dump(dict(split="private", window_s=5, rows=rows), o.out)


if __name__ == "__main__":
	main()
