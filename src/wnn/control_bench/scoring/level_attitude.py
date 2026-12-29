"""CTRL-193 (Luiz 27/12/2026): the hold table's attitude columns, on which a perfect hover scores 0 degrees.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.scoring.level_attitude STORED_HOLD_READ.yaml [..] [--units N]

The old stable % / err / steady / tilt compare the drone with the lean a classical 1 rad/s position law asks for, so an arm that flies to
the target faster is charged for it. Here the reference is level flight with heading 0, over the hold window (the last 20 % of the
flight, 8 to 10 s), when the drone should have arrived:
  err      the episode's mean angle from level with heading 0; stable = not diverged and err <= 5 deg (the bar of before)
  tilt     its roll/pitch part (thrust axis from vertical); heading = its mean |yaw component|
Every episode counts, lost ones included; a diverged one is a fail and has no err.

No Rust change: the scorers export each episode's WHOLE-flight mean, so the same flight is scored to 10 s and to 8 s and the window is the
difference (allin_pos.py's prefix differencing); its mean must equal the scorer's own window mean. A stored read names the controller and
the units; the result is refused unless its lost episodes and position error reproduce. Written to <dir>/level_attitude/<same name>.
"""
import argparse, inspect, math, os, time
from pathlib import Path

import numpy as np

from wnn.control_bench.scoring import path_attitude as PA
from wnn.io import research_yaml as ry

SUBDIR = "level_attitude"
BAR_DEG = 5.0
DIVERGED = 1e6     # deg: the WNN scorer's mark for a diverged episode
SAME_WINDOW = 1e-3   # deg: the difference against the scorer's own window mean


def out_path(stored: Path) -> Path:
	return stored.parent / SUBDIR / stored.name


def window_start(steps: int) -> int:
	"""episode_acc.rs tail_start."""
	return math.ceil(steps * 0.8)


def fly(call, rival: bool, steps: int, tilts: bool = False) -> dict:
	"""One unit flown for `steps`, attitude against level: per-episode mean err (deg, NaN = diverged) and the run sums. `tilts` (CTRL-219): each episode's own mean tilt too."""
	from wnn.control.classical_baseline import AXIS_FIELDS
	from wnn.control_bench.scoring.capture import N_MET
	axes, lit, eps, per_flight = [], [], [], []
	extra = {"steps": steps, "att_err_tilt_ref": False, "axis_out": axes, "lit_out": lit}
	extra.update({"episode_out": eps, "stable_deg": 1e9} if rival else {"episode_errs": True, "tail_diverged_err_deg": DIVERGED})
	if tilts:
		extra["tilt_episodes_out"] = per_flight
	named = inspect.signature(call.real).bind(*call.args, **call.kwargs).arguments   # by name, the call's own arguments only
	row = call.real(**{**named, **extra})
	if len(axes) != len(AXIS_FIELDS) or len(lit) != 4:
		raise SystemExit(f"level_attitude: expected one controller per call (axes {len(axes)}, lit {len(lit)})")
	if rival:
		err, ok = np.array(eps, float).reshape(-1, 2).T
		err = np.where(ok > 0, err, np.nan)
	else:
		err = np.array(row[0][N_MET + 1:], float)
		err = np.where(err < DIVERGED, err, np.nan)
	return dict(err=err, axes=dict(zip(AXIS_FIELDS, axes, strict=True)), n_succ=lit[0], tilt=math.degrees(lit[1]), pos_succ=lit[3],
	            tilts=np.array(per_flight, float) if tilts else None)


def window(long: dict, short: dict, steps: int, start: int) -> dict:
	"""The hold window [start, steps) of one unit, from the flight scored to `steps` and to `start`."""
	err = (steps * long["err"] - start * short["err"]) / (steps - start)
	flown = err[np.isfinite(err)]
	if len(flown) == len(err) and abs(flown.mean() - math.degrees(long["axes"]["hold_norm"])) > SAME_WINDOW:
		raise SystemExit(f"level_attitude: window mean {flown.mean()} != the scorer's {math.degrees(long['axes']['hold_norm'])}")
	return dict(episodes=len(err), fails=int(len(err) - (flown <= BAR_DEG).sum()), diverged=int(len(err) - len(flown)), err_sum=float(flown.sum()),
	            tilt=(steps * long["tilt"] - start * short["tilt"]) / (steps - start) / len(err), heading=math.degrees(long["axes"]["hold_yaw"]),
	            n_succ=long["n_succ"], pos_succ=long["pos_succ"])


def tilt_stable(long: dict, short: dict, steps: int, start: int) -> int:
	"""CTRL-219: the flights stable by the same rule on the tilt alone: not diverged, and a mean tilt of at most BAR_DEG over the window."""
	tilt = (steps * long["tilts"] - start * short["tilts"]) / (steps - start)
	return int((np.isfinite(long["err"]) & (tilt <= BAR_DEG)).sum())


def moved(stored: dict, n_succ: float, pos_succ: float) -> list:
	"""What the repeated flight did not reproduce. MPCOF's TEST row stores the cargo probe's printed value (6 decimals)."""
	bad = [] if int(stored["n_succ"]) == int(n_succ) else ["n_succ"]
	a, b = stored.get("pos_succ"), pos_succ / n_succ if n_succ else None
	if a is None or b is None or a != a:
		return bad
	printed = stored["controller"].startswith("mpcofBt") and "unit_seeds" not in stored
	near = abs(a - b) <= 0.5001e-6 if printed else math.isclose(a, b, rel_tol=1e-9)
	return bad if near else bad + ["pos_succ"]


def measure(stored: Path, n_units: int = 0) -> dict:
	read, t0 = ry.load(stored), time.time()
	(call_of, rival), units = PA.caller(read), PA.units_of(read)[:n_units or None]
	steps, parts = int(round(float(read["horizon_s"]) * 1000)), []
	start = window_start(steps)
	for u in units:
		call = call_of(u)
		parts.append(window(fly(call, rival, steps), fly(call, rival, start), steps, start))
	total = {k: sum(p[k] for p in parts) for k in ("episodes", "fails", "diverged", "err_sum", "n_succ", "pos_succ")}
	bad = [] if n_units else moved(read, total["n_succ"], total["pos_succ"])
	if bad:
		raise SystemExit(f"level_attitude: {stored.name} did not reproduce {bad}: {total}")
	flown = total["episodes"] - total["diverged"]
	return dict(controller=read["controller"], source=str(stored), window_s=[start / 1000, steps / 1000], units=len(units), episodes=total["episodes"],
	            fails=total["fails"], diverged=total["diverged"], err=total["err_sum"] / flown if flown else None,
	            tilt=sum(p["tilt"] for p in parts) / len(parts), heading=sum(p["heading"] for p in parts) / len(parts),
	            wall_s=round(time.time() - t0, 1), abi=int(__import__("ram_controller").ABI_VERSION))


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("reads", nargs="+", type=Path)
	ap.add_argument("--units", type=int, default=0, help="SMOKE: the first N units, no reproduction gate, nothing written")
	o = ap.parse_args()
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("level_attitude: set ALLIN_POS_SENSOR=mocap (the standard read)")
	for stored in o.reads:
		out = out_path(stored)
		if ry.exists(out) and not o.units:
			continue
		s = measure(stored, o.units)
		if not o.units:
			out.parent.mkdir(exist_ok=True)
			ry.dump(s, out)
		print(f"[level-attitude] {stored.name}: stable fails {s['fails']}/{s['episodes']} err {s['err'] if s['err'] is None else round(s['err'], 3)} "
		      f"tilt {s['tilt']:.3f} heading {s['heading']:.3f} | {s['units']} units | {s['wall_s']} s", flush=True)


if __name__ == "__main__":
	main()
