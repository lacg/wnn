"""CTRL-172 T/W census (prereg §6.2, review M8): per TEST unit, how many of the `all` cell's accepted episodes fall
below the 1.44 floor ON THEIR PLANT. It depends only on the episode draws (mass, wear) and their parameters, never on a
controller, so it is computed once, before any controller flies, and written into the prereg.

  PYTHONPATH=src <venv-crazyflow>/bin/python -m wnn.control_bench.crossflow.tw_census [--out census.yaml]

The draws are read from the production calls themselves (FlightStackBatch.episode_plant of the floored call), and the
controller-independence is CHECKED, not assumed: on unit 1 the WNN base's, an MLP head's and the rivals' calls, on
hold and figure-8, must give identical per-episode foreign T/W.
"""
import argparse
import os

os.environ["WNN_CONTROLLER_GPU_EVAL"] = "0"
import numpy as np  # noqa: E402

from wnn.control_bench.crossflow.crazyflow_plant import TW_FLOOR, foreign_tw  # noqa: E402
from wnn.control_bench.crossflow.smoke import plant_constants  # noqa: E402
from wnn.control_bench.crossflow.stack_call import Task, set_pos_sensor, unit_call  # noqa: E402
from wnn.control_bench.scoring.published import UNITS  # noqa: E402

CHECK = ("l2bnmp_mocap_trpl2h5otb10twtmmg_s1", "mlptrc5_s1", "pid", "mpcofB88")
EPISODES = 100


def unit_tw(controller: str, task: Task, unit: int):
	call = unit_call(controller, "all", task, unit, "pi" if controller == "mpcofB88" else "off")
	(stack,) = call.stacks()
	stack.reset(list(range(EPISODES)))
	return foreign_tw(stack.episode_plant(), plant_constants(call)[3])


def independence_check(unit: int):
	ref = unit_tw("pid", Task("hold", seconds=10.0), unit)
	for k in CHECK:
		for task in (Task("hold", seconds=10.0), Task("fig8", T=3.5, laps=4.0)):
			tw = unit_tw(k, task, unit)
			if tw.shape != ref.shape or not (tw == ref).all():
				raise SystemExit(f"tw_census: {k} {task.kind} u{unit} draws differ from pid's — T/W is NOT controller-independent")
	return ref


def main():
	ap = argparse.ArgumentParser(prog="crossflow.tw_census")
	ap.add_argument("--out", default=None)
	o = ap.parse_args()
	set_pos_sensor("mocap")
	independence_check(UNITS[0])
	per_unit, all_tw = [], []
	for u in UNITS:
		tw = unit_tw("pid", Task("hold", seconds=10.0), u)
		all_tw.append(tw)
		per_unit.append({"unit": u, "below": int((tw < TW_FLOOR).sum()), "min_tw": float(tw.min())})
	tw = np.concatenate(all_tw)
	out = {"cell": "all", "floor": TW_FLOOR, "episodes": int(tw.size), "below": int((tw < TW_FLOOR).sum()),
	       "below_pct": float(100.0 * (tw < TW_FLOOR).mean()), "min_tw": float(tw.min()),
	       "units_with_any": int(sum(1 for r in per_unit if r["below"])), "per_unit": per_unit,
	       "independence": f"identical on unit {UNITS[0]} across {', '.join(CHECK)} x hold / fig8 T3.5"}
	print(f"[ctrl172 T/W] {out['below']} / {out['episodes']} episodes ({out['below_pct']:.2f} %) below {TW_FLOOR} on their "
	      f"plant; min {out['min_tw']:.3f}; {out['units_with_any']} / {len(UNITS)} units affected", flush=True)
	if o.out:
		from wnn.io import research_yaml as ry
		ry.dump(out, o.out)


if __name__ == "__main__":
	main()
