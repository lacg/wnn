"""CTRL-205: a classical controller over the whole grid: registry/controller_ids RIVALS and CTRL-204's FAIR_RIVALS (which need the wheel in site204_fairpid).
It flies the altitude integral like the table's classical rows. REPORT-ONLY.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.mismatch.classical_read --id fpid
  ... --parity       the all-in cell at 100 flights per drone against CTRL-204's TEST read, exit 2 when they differ
"""
import argparse
import os
import time

from wnn.control_bench.mismatch import mpcof_read, plan, result
from wnn.control_bench.registry import controller_ids as ids
from wnn.control_bench.scoring.published import UNITS, load_run

ERR_TOL = 1e-9   # deg: a sum taken in another order, never another flight


def fly_hold(a, ec, rival, cell: str) -> tuple:
	from wnn.control_bench.scoring.rival_rows import rival_call
	rows = [rival_call(a, ec, unit, rival, cell)[0] for unit in UNITS]
	return [int(r["lit"][0]) for r in rows], sum(r["mean_attitude_error_deg"] for r in rows) / len(rows)


def fly_figure(a, ec, rival, cell: str) -> tuple:
	from wnn.control import classical_baseline as CB
	from wnn.control.tracking import SINK
	from wnn.control_bench.fair.hook import armed
	from wnn.control_bench.scoring.capture import SinkCall
	from wnn.control_bench.scoring.published import pool_episodes
	name, teacher, hold, est, label = rival
	lost, errs = [], []
	for unit in UNITS:
		call = SinkCall("score_classical_baseline", cell, "rival")
		try:
			draw = CB.HoldoutDraw(seed=unit, episodes=pool_episodes(a, cell), steps=ec.steps_per_episode, eval_folds=a.num_eval_folds)
			with armed(name):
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


def published_hold(name: str) -> tuple:
	"""(lost flights per drone, mean attitude error deg) of CTRL-204's TEST read."""
	import numpy as np
	u = np.load(str(plan.fair_test_dir() / "allin" / f"{name}+ai-pi__all{plan.SENSOR}__10s.npz"))["units"]
	return [int(x) for x in u[:, 9]], float(u[:, 2].mean())


def published_figure(name: str, task: str) -> tuple:
	"""The same for a figure-8. Its file keeps only totals, so the standard scorer (scoring/track.py) flies it again for the count per drone, and must first
	repeat the file's own lost flights and attitude error."""
	from wnn.control.tracking import SINK
	from wnn.control_bench.scoring import track
	from wnn.io import research_yaml as ry
	stored = ry.load(str(plan.fair_test_dir() / "track" / f"{name}__track_all{plan.SENSOR}+ai-pi_fig8_T{task}.yaml"))
	_, sinks, metrics, _ = track.score_rival(name, "all", float(task), mpcof_read.LAPS, "pi")
	lost, err = [sum(1 for x in s[4::SINK] if x != 0.0) for s in sinks], sum(m[0] for m in metrics) / len(metrics)
	if sum(lost) != stored["track_fail"] or abs(err - stored["err"]) > ERR_TOL:
		raise SystemExit(f"classical_read: the standard scorer no longer repeats {name} T={task}: lost {sum(lost)} err {err} (file {stored['track_fail']}, {stored['err']})")
	return lost, err


def parity(name: str) -> bool:
	same = True
	for task in plan.TASKS:
		got, (lost, err) = result.load(name, plan.PARITY, task), published_hold(name) if task == "hold" else published_figure(name, task)
		ok = got["lost"] == lost and abs(got["err"] - err) <= ERR_TOL
		same &= ok
		print(f"PARITY {name} {task}: {'IDENTICAL per drone' if ok else 'DIFFERENT'}, lost {sum(got['lost'])} err {got['err']:.6f} (published {sum(lost)}, {err:.6f})", flush=True)
	return same


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--id", required=True, choices=ids.RIVAL_IDS + ids.FAIR_IDS)
	ap.add_argument("--parity", action="store_true", help="only the all-in cell at 100 flights per drone, against the published read")
	o = ap.parse_args()
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("classical_read: set ALLIN_POS_SENSOR=mocap (the standard read)")
	for level in [plan.PARITY] if o.parity else plan.grid():
		for task in plan.TASKS:
			plan.leave_if_stopped()
			if result.load(o.id, level, task) is None:
				t0 = time.time()
				lost, err = fly(ids.rival(o.id), level, task)
				result.save(o.id, level, task, lost, err, time.time() - t0)
				print(f"[ctrl205] {o.id} {level.cell()} {task}: lost {sum(lost)}/{level.episodes * len(lost)}", flush=True)
	if o.parity and not parity(o.id):
		raise SystemExit(2)


if __name__ == "__main__":
	main()
