"""CTRL-219: read one controller on the ordinary day (docs/ctrl219_ordinary_day_prereg.md), every row with this one program. REPORT-ONLY, nothing trained.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.ordinary_day.read --name ctrlXr3b_s1_15k --arm r3b --seed 1 --artifact NPZ --task hold|15|5.5|3.5 --out-dir DIR
  ... --id mpcofB88|pidabp|fgeo|lqi --task hold --out-dir DIR       a classical row (they need no seed), or any registry id
  ... --name fpid_day --tuned tune_pid.yaml --task hold ..           a classical row with the gains fair/tune.py --cell day chose
  ... --private 3                                                   the plumbing look: this many drones of our own seeds, neither VAL nor TEST, written as __private

TEST = 35 drones x 100 flights, read once: an existing file is refused. A memory trained on other conditions is refused, unless --trained-elsewhere says it is meant.
"""
import argparse
import os
import time

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")

from wnn.control_bench.ordinary_day.cells import CONDITIONS  # noqa: E402
from wnn.control_bench.ordinary_day.flyer import TASKS, Flyer, pooled  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402

SUMS = {None: None, "with": True, "without": False}   # --sum -> the flyer's with_sum
PRIVATE_FIRST = 219_500_001   # drones no training, VAL or TEST pool uses


def drones(private: int) -> list:
	from wnn.control_bench.scoring.published import UNITS
	if not private:
		return list(UNITS)
	mine = list(range(PRIVATE_FIRST, PRIVATE_FIRST + private))
	if set(mine) & set(UNITS):
		raise SystemExit("ordinary day: the private drones are TEST drones")
	return mine


def out_path(o) -> str:
	"""The standard reads' own file names, so the launchers and the tables find these too."""
	read = f"{o.cell}+pos-mocap__10s" if o.task == "hold" else f"track_{o.cell}+pos-mocap_fig8_T{o.task}"
	return os.path.join(o.out_dir, f"{o.name}__{read}{'__private' if o.private else ''}.yaml")


def attitude_path(o) -> str:
	return os.path.join(o.out_dir, "level_attitude" if o.task == "hold" else "path_attitude", os.path.basename(out_path(o)))


def for_the_tables(task: str, p: dict) -> tuple:
	"""(the position read, the attitude read) under the names the standard files use (scoring/level_attitude.py, path_attitude.py)."""
	seen = dict(units=p["episodes"] // 100, episodes=p["episodes"], heading=p["heading"])
	if task == "hold":
		return (dict(horizon_s=10.0, track_fail=p["lost"], stable=p["stable_pct"], pos_succ=p["pos_kept"]),
			dict(seen, window_s=[8.0, 10.0], fails=p["fails"], diverged=p["diverged"], err=p["err"], tilt=p["tilt"], tilt_stable_pct=p["tilt_stable_pct"]))
	return dict(period_s=float(task), laps=4.0, track_fail=p["lost"]), dict(seen, period_s=float(task), tilt_path=p["tilt"])


def trained_on(artifact) -> "str | None":
	"""The conditions a teacher-free memory was trained on (its saved config); None = the paired run's own."""
	import numpy as np
	with np.load(artifact, allow_pickle=False) as z:
		return (ry.loads(str(z["meta"])).get("config") or {}).get("ordinary_day")


def check_id(o) -> None:
	"""A learned row by its id: only the pair trained on this condition; the classical rows are trained on nothing."""
	from wnn.control_bench.registry import mlp_ids as M
	pair = M.pair_of(o.id)
	if not Flyer(o.id).is_classical() and (pair is None or M.PAIRS[pair].get("ordinary_day") != o.cell):
		raise SystemExit(f"ordinary day: {o.id} was not trained on {o.cell} (--trained-elsewhere if that is meant)")


def check(o) -> None:
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("ordinary day: set ALLIN_POS_SENSOR=mocap (the standard read)")
	if ry.exists(out_path(o)):
		raise SystemExit(f"ordinary day: {out_path(o)} exists: a row is read once")
	if o.tuned is not None and ry.load(o.tuned).get("cell", "all") != o.cell:
		raise SystemExit(f"ordinary day: {o.tuned} was not tuned on {o.cell}")
	if o.trained_elsewhere or o.tuned is not None:
		return
	if o.artifact is None:
		return check_id(o)
	if trained_on(o.artifact) != o.cell:
		raise SystemExit(f"ordinary day: {o.artifact} was trained on {trained_on(o.artifact) or 'the paired run conditions'}, not on {o.cell} (--trained-elsewhere if that is meant)")


def read(o) -> dict:
	import ram_controller
	flyer, t0, units, sinks = Flyer(o.id or o.name, o.arm, o.seed, o.artifact, o.tuned, SUMS[o.sum]), time.time(), [], []
	for unit in drones(o.private):
		u, sink = flyer.fly(o.cell, o.task, unit)
		units.append(u)
		sinks.append(sink)
	row = pooled(o.task, units, sinks)
	extra, attitude = for_the_tables(o.task, row)
	out = dict(controller=o.name, cell=o.cell, task=o.task, split="private" if o.private else "TEST", unit_seeds=drones(o.private), artifact=o.artifact, tuned=o.tuned, sideways_integral=o.sum, **{**row, **extra},
		per_unit=units, settings=[float(x) for x in CONDITIONS[o.cell].fields(wear_per_flight=False)], wall_s=round(time.time() - t0, 1), abi=int(ram_controller.ABI_VERSION))
	os.makedirs(os.path.dirname(attitude_path(o)), exist_ok=True)
	ry.dump(dict(controller=o.name, source=out_path(o), **attitude), attitude_path(o))
	ry.dump(out, out_path(o))
	return out


def parse(argv=None):
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--id", default=None, help="a classical row or a registry id")
	ap.add_argument("--artifact", default=None, help="a teacher-free memory's file")
	ap.add_argument("--tuned", default=None, help="the outcome of a tuning on this condition (fair/tune.py); needs --name")
	ap.add_argument("--sum", choices=("with", "without"), default=None, help="with --tuned: the tuning's choice with or without the sideways position integral (CTRL-220; default: the lower score)")
	ap.add_argument("--arm", choices=("r3q", "r3b"), default="r3b")
	ap.add_argument("--seed", type=int, default=0, help="the memory's seed")
	ap.add_argument("--name", default=None, help="the file's stem (default: the id)")
	ap.add_argument("--cell", choices=tuple(CONDITIONS), default="day")
	ap.add_argument("--task", choices=TASKS, required=True)
	ap.add_argument("--out-dir", required=True)
	ap.add_argument("--private", type=int, default=0, metavar="DRONES")
	ap.add_argument("--trained-elsewhere", action="store_true")
	o = ap.parse_args(argv)
	if sum(x is not None for x in (o.id, o.artifact, o.tuned)) != 1:
		ap.error("--id, --artifact or --tuned, one of them")
	if o.sum is not None and o.tuned is None:
		ap.error("--sum needs --tuned")
	if o.tuned is not None and not o.name:
		ap.error("--tuned needs --name")
	if o.artifact is not None and (not o.seed or not o.name):
		ap.error("--artifact needs --seed and --name")
	if o.cell != "day" and not o.private:
		ap.error("only `day` is read on TEST; the other conditions are for private drones")
	o.name = o.name or o.id
	return o


def main():
	o = parse()
	check(o)
	s = read(o)
	print(f"[ctrl219] {o.name} {o.cell} {o.task} ({s['split']}): succ {s['success_pct']:.2f} % of {s['episodes']} | {s['wall_s']} s", flush=True)


if __name__ == "__main__":
	main()
