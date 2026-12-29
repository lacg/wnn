"""CTRL-210 (docs/ctrl210_no_thrust_error.md): the standard TEST of an R3 memory without the random +-10 % error on its hover thrust, which
MPCOF, the PIDs and the geometric controller never carry. REPORT-ONLY, nothing trained.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.mismatch.no_thrust_error --story ctrl187 --seed 1 --task hold|15|5.5|3.5
  ... --parity     the same reader with the error ON against the memory's published read, exit 2 when anything differs

The cell is CTRL-205's: `mm_all_1` = the all-in cell (its parity gate), `_c0` = the thrust error off (mismatch/level.py). The flights are the
standard readers' (test_read.py, track_read.py: 35 TEST units x 100), the files have their shape, so scoring/level_attitude.py and
path_attitude.py repeat them for the attitude columns. Written below logs/controller/ctrl210, which no table scans. One read per memory.
"""
import argparse
import os
import time

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")

from wnn.control_bench.mismatch import plan, result  # noqa: E402
from wnn.control_bench.mismatch.level import MismatchLevel  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402

TASKS = ("hold", "15", "5.5", "3.5")
WITH, WITHOUT = MismatchLevel("all", 1.0, False, 100), MismatchLevel("all", 1.0, True, 100)
KEPT = ("success_pct", "fails", "episodes", "rmse3", "rmse_xy", "med3", "max3")   # the figure-8 numbers the parity gate compares beside the drones


def stem(name: str, task: str) -> str:
	"""A file name path_attitude / level_attitude and the table helpers read like a standard one."""
	return f"{name}__noerr+pos-mocap__10s" if task == "hold" else f"{name}__track_noerr+pos-mocap_fig8_T{task}"


def out_dir() -> str:
	return os.environ.get("CTRL210_DATA") or os.path.join(str(plan.BenchPaths.from_env().logs), "ctrl210", "reads")


def fly_hold(controller, level) -> tuple:
	"""(tag, args, steps, per-unit rows) of the hold, as test_read.fly."""
	from wnn.control_bench.scoring.published import UNITS
	from wnn.control_bench.teacher_free import test_read as TR
	with TR.supplied(controller) as scorer:
		return scorer.score_wnn(controller.tag, level.cell(), TR.HORIZON, units=UNITS)


def fly_track(controller, level, task: str) -> tuple:
	from wnn.control_bench.scoring.published import UNITS
	from wnn.control_bench.teacher_free import track_read
	return track_read.fly(controller, level.cell(), float(task), UNITS)


def save_hold(path: str, name: str, npz: str, flown: tuple, wall_s: float) -> dict:
	import numpy as np
	import ram_controller
	from wnn.control_bench.scoring import allin
	from wnn.control_bench.scoring.long_score import COLUMNS
	from wnn.control_bench.teacher_free.test_read import HORIZON
	tag, a, steps, units = flown
	meta = dict(controller=name, cell=WITHOUT.cell(), seconds=HORIZON, steps=steps, tag=tag, units=len(units), episodes=int(a.test_episodes),
		abi=int(ram_controller.ABI_VERSION), wall_s=wall_s, columns=COLUMNS, artifact=npz)
	np.savez(path + ".npz", units=units, meta=ry.dumps_line(meta))
	s = dict(allin.summary_npz(name, HORIZON, path + ".npz"), experiment="all-in without the thrust error", cell=WITHOUT.cell(), paired=tag, artifact=npz,
		err_yaw=float(units[:, 7].mean()))
	ry.dump(s, path + ".yaml")
	return s


def save_track(path: str, name: str, npz: str, flown: tuple, wall_s: float) -> dict:
	from wnn.control_bench.scoring.published import UNITS
	s, per_unit = flown
	s = dict(s, controller=name, split="TEST", unit_seeds=list(UNITS), per_unit=per_unit, artifact=npz, wall_s=wall_s)
	ry.dump(s, path + ".yaml")
	return s


def read(controller, name: str, npz: str, task: str) -> None:
	path, t0 = os.path.join(out_dir(), stem(name, task)), time.time()
	if ry.exists(path + ".yaml") or os.path.exists(path + ".npz"):
		raise SystemExit(f"no_thrust_error: {path} exists: each memory is read once")
	os.makedirs(out_dir(), exist_ok=True)
	flown = fly_hold(controller, WITHOUT) if task == "hold" else fly_track(controller, WITHOUT, task)
	wall_s = round(time.time() - t0, 1)
	s = (save_hold if task == "hold" else save_track)(path, name, npz, flown, wall_s)
	lost = s["track_fail"] if task == "hold" else s["fails"]
	print(f"[ctrl210] {name} {task}: succ {100 * (1 - lost / s['episodes']):.2f} % | {wall_s} s", flush=True)


def same_hold(controller, published: str) -> bool:
	"""Every per-unit number of the published hold read, bit for bit."""
	import numpy as np
	return bool(np.array_equal(fly_hold(controller, WITH)[3], np.load(f"{published}__all+pos-mocap__10s.npz")["units"], equal_nan=True))


def same_track(controller, published: str, task: str) -> bool:
	s, per_unit = fly_track(controller, WITH, task)
	old = ry.load(f"{published}__track_all+pos-mocap_fig8_T{task}.yaml")
	return per_unit == old["per_unit"] and all(s[k] == old[k] for k in KEPT)


def parity(controller, name: str, published: str, task: str) -> None:
	same = same_hold(controller, published) if task == "hold" else same_track(controller, published, task)
	lost = sum(result.published(published, task)["lost"])
	print(f"[ctrl210] PARITY {name} {task}: {'IDENTICAL' if same else 'DIFFERENT'} on every drone (published: {lost} of 3500 lost)", flush=True)
	if not same:
		raise SystemExit(2)


def main():
	from wnn.control_bench.teacher_free.test_read import teacher_free
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--story", required=True, choices=[a.story for a in plan.R3_ARMS])
	ap.add_argument("--seed", type=int, required=True)
	ap.add_argument("--task", required=True, choices=TASKS)
	ap.add_argument("--parity", action="store_true")
	o = ap.parse_args()
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("no_thrust_error: set ALLIN_POS_SENSOR=mocap (the standard read)")
	arm = plan.arm_of(o.story)
	name, npz = f"{arm.registry}_s{o.seed}_15k", plan.artifact(arm, o.seed)
	controller = teacher_free(argparse.Namespace(arm="r3b", seed=o.seed, artifact=npz))
	if o.parity:
		parity(controller, name, plan.published_stem(arm, o.seed), o.task)
	else:
		read(controller, name, npz, o.task)


if __name__ == "__main__":
	main()
