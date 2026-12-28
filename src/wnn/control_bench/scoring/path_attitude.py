"""CTRL-192 (Luiz 27/12/2026): the figure-8 attitude columns on which a perfect flight scores 0 degrees.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.scoring.path_attitude STORED_READ.yaml [..] [--units N]

The old err / steady compare the drone with the tilt a classical law asks for 0.15 s ahead: a drone exactly on the path reads
0.25 / 3.63 / 12.14 deg at T = 15 / 5.5 / 3.5 s, so they do not rank controllers. Here the reference is what the PATH needs at
the scored instant, a(t) + k_d v(t) (its acceleration plus the plant's rotor drag), heading 0, and no position law:
  tilt_path   mean angle between the true thrust axis and the one the path needs (heading-invariant)
  heading     mean |yaw component| of the attitude error
both over the whole flight and EVERY episode, lost ones included, like the columns they replace.

No Rust change: the scorers' own reference with `track_att_ref="now"` and a position law of (almost) zero gain. A STORED figure-8
read (TEST or VAL) names the controller, the period and the units; its flight is repeated, and unless every position number
reproduces the stored one the result is refused. Written beside it, <dir>/path_attitude/<same name>. Never edits a stored read.
"""
import argparse, functools, math, os, time
from pathlib import Path

from wnn.io import research_yaml as ry

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")
NO_LAW = 1e-6   # rad/s: the scorer refuses 0; e and ev enter as 1e-12 e + 2e-6 ev
SUBDIR = "path_attitude"
SAME = ("success_pct", "fails", "episodes", "rmse3", "rmse_xy")   # the flight's own numbers, reference-free
PRINTED = {"success_pct": 1, "rmse3": 4, "rmse_xy": 4}   # decimals of the cargo probe's line
TUNED = {"mpcofB": "mpcofB88", "mpcofBt": "mpcofB88"}   # the tables' MPCOF rows (figure-8, hold) are the tuned B88


def out_path(stored: Path) -> Path:
	return stored.parent / SUBDIR / stored.name


def reference_kwargs(rival: bool) -> dict:
	"""The metric reference only: a rival's own law keeps its 1 rad/s through teacher_pos_omega (ABI 97)."""
	if rival:
		return {"track_att_ref": "now", "pos_omega_n": NO_LAW, "teacher_pos_omega": 1.0}
	return {"track_att_ref": "now", "pos_omega": NO_LAW}


def teacher_free_loader(read: dict):
	"""stack_call's `published` hook for a teacher-free memory (its read names the artifact)."""
	from wnn.control_bench.teacher_free import test_read as TR
	name = os.path.basename(read["artifact"])
	arm, seed = name.split("_s")[0][len("ctrl170"):], int(name.split("_s")[1].split("_")[0].split(".")[0])
	pc = TR.teacher_free(argparse.Namespace(arm=arm, seed=seed, artifact=read["artifact"]))
	return lambda _: pc


def task_of(read: dict):
	"""What a stored read flew: the hold (it has a horizon) or the figure-8 at its period."""
	from wnn.control_bench.crossflow import stack_call as SC
	if "horizon_s" in read:
		return SC.Task("hold", seconds=float(read["horizon_s"]))
	return SC.Task("fig8", T=float(read["period_s"]), laps=float(read["laps"]))


def caller(read: dict):
	"""unit -> the production scorer call of this stored read."""
	from wnn.control_bench.crossflow import stack_call as SC
	from wnn.control_bench.registry import controller_ids as ids
	from wnn.control_bench.scoring.published import load_published
	k, _, named_ai = read["controller"].partition("+ai-")   # a hold read's name carries its altitude integral
	k, task = TUNED.get(k, k), task_of(read)
	if k in ids.RIVAL_IDS + ids.FAIR_IDS + SC.PROBE_ROWS:
		ai = read.get("alt_integral") or named_ai or ("pi" if "unit_seeds" in read else "off")
		return lambda u: SC.unit_call(k, read["cell"], task, u, alt_integral=ai), True
	load = teacher_free_loader(read) if read.get("artifact") else functools.lru_cache(maxsize=1)(load_published)
	return lambda u: SC.wnn_call(k, read["cell"], task, u, published=load), False


def fly_unit(call, rival: bool) -> tuple:
	"""(per-episode tracking sink, tilt_path deg, heading deg) of one unit."""
	from wnn.control.classical_baseline import AXIS_FIELDS
	from wnn.control.tracking import SINK
	sink, axes, lit = [], [], []
	call.reissue({**reference_kwargs(rival), "track_out": sink, "axis_out": axes, "lit_out": lit})
	if len(axes) != len(AXIS_FIELDS) or len(lit) != 4:
		raise SystemExit(f"path_attitude: expected one controller per call (axes {len(axes)}, lit {len(lit)})")
	episodes = len(sink) // SINK
	return sink, math.degrees(lit[1] / episodes), math.degrees(dict(zip(AXIS_FIELDS, axes, strict=True))["err_yaw"])


def moved(stored: dict, again: dict) -> list:
	"""The position numbers the repeated flight did not reproduce. Row B88's TEST read stores the cargo probe's PRINTED values
	(`rows`), so its numbers are compared at the decimals printed; fails and episodes are counts and always exact."""
	def same(k) -> bool:
		a, b = float(stored[k]), float(again[k])
		if a != a or b != b:
			return a != a and b != b
		printed = PRINTED.get(k) if "rows" in stored else None
		return abs(a - b) <= 0.5001 * 10 ** -printed if printed else math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
	return [k for k in SAME if not same(k)]


def units_of(read: dict) -> list:
	from wnn.control_bench.scoring.published import UNITS
	return list(read.get("unit_seeds") or UNITS)


def measure(stored: Path, n_units: int = 0) -> dict:
	from wnn.control.tracking import summarize_sink
	read, t0 = ry.load(stored), time.time()
	units, (call_of, rival) = units_of(read), caller(read)
	flown = [fly_unit(call_of(u), rival) for u in units[:n_units or None]]
	again = summarize_sink([x for sink, _, _ in flown for x in sink])
	bad = [] if n_units else moved(read, again)
	if bad:
		raise SystemExit(f"path_attitude: {stored.name} did not reproduce {[(k, read[k], again[k]) for k in bad]}")
	return dict(controller=read["controller"], source=str(stored), period_s=read["period_s"], units=len(flown), episodes=again["episodes"],
	            tilt_path=sum(t for _, t, _ in flown) / len(flown), heading=sum(h for _, _, h in flown) / len(flown),
	            per_unit=[[t, h] for _, t, h in flown], wall_s=round(time.time() - t0, 1), abi=int(__import__("ram_controller").ABI_VERSION))


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("reads", nargs="+", type=Path)
	ap.add_argument("--units", type=int, default=0, help="SMOKE: the first N units, no reproduction gate, nothing written")
	o = ap.parse_args()
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("path_attitude: set ALLIN_POS_SENSOR=mocap (the standard read)")
	for stored in o.reads:
		out = out_path(stored)
		if ry.exists(out) and not o.units:
			continue
		s = measure(stored, o.units)
		if not o.units:
			out.parent.mkdir(exist_ok=True)
			ry.dump(s, out)
		print(f"[path-attitude] {stored.name}: tilt vs path {s['tilt_path']:.3f} heading {s['heading']:.3f} | {s['units']} units | {s['wall_s']} s", flush=True)


if __name__ == "__main__":
	main()
