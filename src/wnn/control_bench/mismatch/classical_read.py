"""CTRL-205: a classical controller of registry/controller_ids.RIVALS over the whole grid (the slot for CTRL-204's fair PID and geometric controller: once
they are in RIVALS they fly here by id). It flies the altitude integral like the table's classical rows. REPORT-ONLY.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.mismatch.classical_read --id pid
"""
import argparse
import os
import time

from wnn.control_bench.mismatch import mpcof_read, plan, result
from wnn.control_bench.registry import controller_ids as ids
from wnn.control_bench.scoring.published import UNITS, load_run


def fly_hold(a, ec, rival, cell: str) -> tuple:
	from wnn.control_bench.scoring.rival_rows import rival_call
	rows = [rival_call(a, ec, unit, rival, cell)[0] for unit in UNITS]
	return [int(r["lit"][0]) for r in rows], sum(r["mean_attitude_error_deg"] for r in rows) / len(rows)


def fly_figure(a, ec, rival, cell: str) -> tuple:
	from wnn.control import classical_baseline as CB
	from wnn.control.tracking import SINK
	from wnn.control_bench.scoring.capture import SinkCall
	from wnn.control_bench.scoring.published import pool_episodes
	_, teacher, hold, est, label = rival
	lost, errs = [], []
	for unit in UNITS:
		call = SinkCall("score_classical_baseline", cell, "rival")
		try:
			draw = CB.HoldoutDraw(seed=unit, episodes=pool_episodes(a, cell), steps=ec.steps_per_episode, eval_folds=a.num_eval_folds)
			r = CB.teacher_metrics(ec, draw, CB.TeacherFeed(use_estimator=est), teacher, int(a.action_repeat) if hold is None else hold, label)
		finally:
			call.restore()
		lost.append(sum(1 for x in call.sink[4::SINK] if x != 0.0))
		errs.append(r["mean_attitude_error_deg"])
	return lost, sum(errs) / len(errs)


def fly(rival, level, task: str) -> tuple:
	import dataclasses as dc
	from wnn.control_bench.scoring import track
	_, _, a, ec0 = load_run("l2bnm_s1")
	a.test_episodes = level.episodes
	if task == "hold":
		return fly_hold(a, mpcof_read.task_config(ec0, level.cell(), task), rival, level.cell())
	return fly_figure(a, dc.replace(track.track_ec(ec0, level.cell(), float(task), mpcof_read.LAPS)[0], alt_integral="pi"), rival, level.cell())


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--id", required=True, choices=ids.RIVAL_IDS)
	ap.add_argument("--parity", action="store_true", help="only the all-in cell at 100 flights per unit")
	o = ap.parse_args()
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("classical_read: set ALLIN_POS_SENSOR=mocap (the standard read)")
	for level in [plan.PARITY] if o.parity else plan.grid():
		for task in plan.TASKS:
			if plan.stopped():
				raise SystemExit("ctrl205: stop file, stopped before the next read")
			if result.load(o.id, level, task) is None:
				t0 = time.time()
				lost, err = fly(ids.rival(o.id), level, task)
				result.save(o.id, level, task, lost, err, time.time() - t0)
				print(f"[ctrl205] {o.id} {level.cell()} {task}: lost {sum(lost)}/{level.episodes * len(lost)}", flush=True)


if __name__ == "__main__":
	main()
