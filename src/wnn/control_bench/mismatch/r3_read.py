"""CTRL-205: fly one R3 memory over the whole grid, hold and figure-8 (scoring/long_score.py and scoring/track.py, never reimplemented). REPORT-ONLY.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.mismatch.r3_read --story ctrl190 --seed 1            the grid; a read on disk is skipped
  ... --steady-command      nominal and the mass axis without the +-10 % thrust offset (the secondary read)
  ... --parity              the all-in cell at 100 flights per unit against the memory's published TEST read, exit 2 when they differ
"""
import argparse
import copy
import dataclasses as dc
import os
import time

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")

from wnn.control_bench.mismatch import plan, result  # noqa: E402


def with_flights(controller, episodes: int):
	a = copy.copy(controller.a)
	a.test_episodes = episodes
	return dc.replace(controller, a=a)


def fly(controller, level, task: str) -> tuple:
	"""(flights lost per unit, mean attitude error deg)."""
	from wnn.control_bench.scoring.published import UNITS
	from wnn.control_bench.teacher_free import test_read, track_read
	c = with_flights(controller, level.episodes)
	if task == "hold":
		with test_read.supplied(c) as scorer:
			units = scorer.score_wnn(c.tag, level.cell(), test_read.HORIZON, units=UNITS)[3]
		return [int(x) for x in units[:, 9]], float(units[:, 2].mean())
	s, per_unit = track_read.fly(c, level.cell(), float(task), UNITS)
	return [int(round(level.episodes * (1.0 - succ / 100.0))) for succ, _ in per_unit], float(s["err"])


def read(controller, name: str, levels: list, tasks: tuple) -> None:
	for level in levels:
		for task in tasks:
			if plan.stopped():
				raise SystemExit("ctrl205: stop file, stopped before the next read")
			if result.load(name, level, task) is None:
				t0 = time.time()
				lost, err = fly(controller, level, task)
				result.save(name, level, task, lost, err, time.time() - t0)
				print(f"[ctrl205] {name} {level.cell()} {task}: lost {sum(lost)}/{level.episodes * len(lost)} | {time.time() - t0:.0f} s", flush=True)


def parity(name: str, stem: str) -> bool:
	same = True
	for task in plan.TASKS:
		got, want = result.load(name, plan.PARITY, task), result.published(stem, task)
		ok = want is not None and got["lost"] == want["lost"]
		same &= ok
		print(f"PARITY {name} {task}: {'IDENTICAL' if ok else 'DIFFERENT'} per unit, lost {sum(got['lost'])} (published {None if want is None else sum(want['lost'])})", flush=True)
	return same


def main():
	from wnn.control_bench.teacher_free.test_read import teacher_free
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--story", required=True, choices=[a.story for a in plan.R3_ARMS])
	ap.add_argument("--seed", type=int, required=True)
	ap.add_argument("--steady-command", action="store_true")
	ap.add_argument("--parity", action="store_true")
	o = ap.parse_args()
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("r3_read: set ALLIN_POS_SENSOR=mocap (the standard read)")
	arm = plan.arm_of(o.story)
	name, npz = f"{arm.registry}_s{o.seed}", plan.artifact(arm, o.seed)
	controller = teacher_free(argparse.Namespace(arm="r3b", seed=o.seed, artifact=npz))
	levels = [plan.PARITY] if o.parity else plan.steady_command_grid() if o.steady_command else plan.grid()
	read(controller, name, levels, plan.TASKS)
	if o.parity and not parity(name, plan.published_stem(arm, o.seed)):
		raise SystemExit(2)


if __name__ == "__main__":
	main()
