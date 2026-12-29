"""CTRL-205: MPCOF tuned (row B88 with the altitude integral, the table's reference row) over the whole grid, through the cargo probe
rival_probe_tests::test_units_b88_mismatch_rows. The fixtures are the standard row-B ones (scoring/rowb.py), one directory per level and task. REPORT-ONLY.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.mismatch.mpcof_read --probe BINARY      BINARY = the built ram_controller test binary
  ... --parity       the all-in cell at 100 flights per unit against the published row, exit 2 when they differ
"""
import argparse
import dataclasses as dc
import os
import re
import shutil
import subprocess
import tempfile

from wnn.control_bench.mismatch import plan, result
from wnn.control_bench.scoring import indi_fixture as F
from wnn.control_bench.scoring import stress_cells as C
from wnn.control_bench.scoring.published import UNITS, load_run

NAME, LAPS, HOLD_S = "mpcof_tuned", 4.0, 10.0
TEST = "rival_probe_tests::test_units_b88_mismatch_rows"
RX = re.compile(r"^.*\[ctrl205\] (\S+)__(\S+) episodes (\d+) err (\S+) pos (\S+) lost ([\d,]+)$", re.M)


def task_config(ec0, cell: str, task: str):
	"""The scored config of the published rows: hold 10 s, or the figure-8 (its reference is a fixture line, track=None)."""
	from wnn.control_bench.scoring import track
	if task == "hold":
		ec = C.apply(cell, ec0)
		ec = dc.replace(ec, steps_per_episode=int(round(HOLD_S / float(ec.dt))))
	else:
		ec = dc.replace(track.track_ec(ec0, cell, float(task), LAPS)[0], track=None)
	return dc.replace(ec, alt_integral="pi")


def write_fixture(root: str, level, task: str) -> None:
	from wnn.control_bench.scoring import track
	from wnn.control_bench.scoring.rowb import LONG_REF, unit_fields
	_, _, a, ec0 = load_run(LONG_REF)
	a.test_episodes = level.episodes
	ec, out = task_config(ec0, level.cell(), task), os.path.join(root, f"{level.cell()}__{task}")
	os.makedirs(out)
	for unit in UNITS:
		f = unit_fields(a, ec, unit, C.floor_of(level.cell()))
		lines = [F.line("unit_seed", unit)] + [F.line(k, v) for k, v in f.items()] + ([] if task == "hold" else track.rowb_reference_lines(float(task)))
		with open(os.path.join(out, f"unit_{unit}.txt"), "w") as h:
			h.write("\n".join(lines) + "\n")


def run_probe(probe: str, root: str) -> dict:
	"""{(cell, task): (lost per unit, mean err deg)}."""
	p = subprocess.run([probe, TEST, "--ignored", "--nocapture", "--test-threads", "1"], env={**os.environ, "WNN_CTRL205_FIXTURES": root}, capture_output=True, text=True)
	if p.returncode != 0:
		raise SystemExit(f"ctrl205: the MPCOF probe failed (rc {p.returncode}):\n{(p.stdout + p.stderr)[-3000:]}")
	return {(m.group(1), m.group(2)): ([int(x) for x in m.group(6).split(",")], float(m.group(4))) for m in RX.finditer(p.stdout)}


def read(probe: str, levels: list) -> None:
	todo = [(x, t) for x in levels for t in plan.TASKS if result.load(NAME, x, t) is None]
	for level, task in todo:
		plan.leave_if_stopped()
		root = tempfile.mkdtemp(prefix="ctrl205_")
		try:
			write_fixture(root, level, task)
			lost, err = run_probe(probe, root)[(level.cell(), task)]
		finally:
			shutil.rmtree(root)
		result.save(NAME, level, task, lost, err, 0.0)
		print(f"[ctrl205] {NAME} {level.cell()} {task}: lost {sum(lost)}/{level.episodes * len(lost)}", flush=True)


def published_row(task: str) -> tuple:
	"""(lost flights per drone, mean attitude error deg, decimals it was stored with) of the table's MPCOF tuned row. The hold row was read off a log line
	(3 decimals) that holds only the total, which is 0, so every drone's count is 0; the figure-8 rows keep their flight-by-flight file."""
	import numpy as np

	from wnn.control.tracking import SINK
	from wnn.control_bench.paths import BenchPaths
	from wnn.io import research_yaml as ry
	d, sensor = BenchPaths.from_env().logs / "ctrl176", "+pos-mocap-087307d6"
	if task == "hold":
		r = ry.load(str(d / "allin" / f"mpcofBt+ai-pi__all{sensor}__10s.yaml"))
		if r["track_fail"] != 0:
			raise SystemExit("mpcof_read: the published hold row has lost flights but no count per drone")
		return [0] * len(UNITS), r["err"], 3
	r = ry.load(str(d / "track" / f"mpcofB__track_all{sensor}+ai-pi_fig8_T{task}.yaml"))
	sink = np.fromfile(str(d / "track" / "fixtures" / f"all_fig8_T{task}_ai-pi" / "sink_rowB88.f64")).reshape(len(UNITS), -1, SINK)
	return [int(n) for n in (sink[:, :, 4] != 0).sum(axis=1)], r["err"], 6


def parity() -> bool:
	same = True
	for task in plan.TASKS:
		got, (lost, err, decimals) = result.load(NAME, plan.PARITY, task), published_row(task)
		ok = got["lost"] == lost and round(got["err"], decimals) == round(err, decimals)
		same &= ok
		print(f"PARITY {NAME} {task}: {'IDENTICAL per drone' if ok else 'DIFFERENT'}, lost {sum(got['lost'])} err {got['err']:.{decimals}f} (published {sum(lost)}, {err:.{decimals}f})", flush=True)
	return same


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--probe", required=True)
	ap.add_argument("--parity", action="store_true")
	o = ap.parse_args()
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("mpcof_read: set ALLIN_POS_SENSOR=mocap (the standard read)")
	read(o.probe, [plan.PARITY] if o.parity else plan.grid())
	if o.parity and not parity():
		raise SystemExit(2)


if __name__ == "__main__":
	main()
