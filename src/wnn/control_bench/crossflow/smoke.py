"""CTRL-172 plumbing smoke: a few episodes per controller and task, each flown through the SAME FlightStackBatch
on OUR plant (home) and on Crazyflow cf21B_500 (foreign). Plumbing only, not a result: it checks that every
controller flies end to end on the foreign plant, that the episodes are the scorer's, and prints the per-episode
trace-scorer values (err, stable, pos) side by side. No significance, no table (docs/ctrl172_prereg.md DRAFT).

  PYTHONPATH=src <venv-crazyflow>/bin/python -m wnn.control_bench.crossflow.smoke \\
      [--controllers k1,k2] [--cell all] [--episodes 4] [--hold-s 3] [--T 5.5] [--laps 1] [--pos-sensor mocap]
      [--clean] [--out smoke.yaml]
"""
import argparse
import math
import os
import time

os.environ["WNN_CONTROLLER_GPU_EVAL"] = "0"
import numpy as np  # noqa: E402

from wnn.control_bench.crossflow.crazyflow_plant import CrazyflowPlant  # noqa: E402
from wnn.control_bench.crossflow.home_loop import HomePlant, fly  # noqa: E402
from wnn.control_bench.crossflow.stack_call import Task, set_pos_sensor, unit_call  # noqa: E402
from wnn.control_bench.scoring.gates import bound  # noqa: E402
from wnn.control_bench.scoring.published import UNITS  # noqa: E402

DEFAULT = "l2bnmp_mocap_trpl2h5otb10twtmmg_s1,mlptrc5_s1,mlptrsfr_s1,pid,lqi,mpcofA,mpcofB88"
AIRFRAME = "cf21_brushless"
# episode_scores layout (trace_score.rs): [episode, mean_err rad, steady rad, pos m, hold_pos m, stable, diverged, rows]
S_ERR, S_POS, S_STABLE, S_DIV, S_ROWS = 1, 3, 5, 6, 7


def plant_constants(call):
	"""(k_thrust, '+' arm, k_drag, nominal mass, nominal motor lag) of the call; refuses a non-cf21_brushless plant."""
	from wnn.control.airframe import Airframe
	kw, af = bound(call.real, call.args, call.kwargs), Airframe.preset(AIRFRAME)
	pre = "af_" if "af_k_thrust" in kw else ""   # the rival scorer names its airframe constants af_*
	kt, arm, kd = float(kw[pre + "k_thrust"]), float(kw[pre + "arm_length"]), float(kw[pre + "k_drag"])
	if not (math.isclose(kt, af.k_thrust, rel_tol=1e-6) and math.isclose(arm, af.arm_length, rel_tol=1e-6)):
		raise SystemExit(f"smoke: call plant k={kt} L={arm} is not {AIRFRAME} (k={af.k_thrust} L={af.arm_length})")
	return kt, arm, kd, float(af.mass), float(kw["motor_lag_s"])


def fly_both(call, eps):
	"""(home scores, foreign scores, foreign seconds) of the same episodes through two fresh stacks of the call."""
	(home,) = call.stacks()
	home.reset(eps)
	sh = fly(home, HomePlant(home)).scores
	(foreign,) = call.stacks()
	foreign.reset(eps)
	plant = CrazyflowPlant(foreign, *plant_constants(call))
	plant.arm()
	t0 = time.time()
	sf = fly(foreign, plant).scores
	return sh, sf, time.time() - t0


def summary(s):
	return {"err_deg": float(np.degrees(s[:, S_ERR]).mean()), "stable": float(s[:, S_STABLE].mean()),
	        "pos_m": float(np.nanmean(s[:, S_POS])), "diverged": int(s[:, S_DIV].sum()), "rows": int(s[:, S_ROWS].sum())}


def main():
	ap = argparse.ArgumentParser(prog="crossflow.smoke")
	ap.add_argument("--controllers", default=DEFAULT)
	ap.add_argument("--cell", default="all")
	ap.add_argument("--episodes", type=int, default=4)
	ap.add_argument("--hold-s", type=float, default=3.0)
	ap.add_argument("--T", type=float, default=5.5)
	ap.add_argument("--laps", type=float, default=1.0)
	ap.add_argument("--out", default=None)
	ap.add_argument("--pos-sensor", default="mocap", help="ALLIN_POS_SENSOR ('mocap' = the standard read, '' = truth)")
	ap.add_argument("--clean", action="store_true", help="the X0 / H0 variant (no disturbance, truth, 0 latency)")
	o = ap.parse_args()
	set_pos_sensor(o.pos_sensor)
	tasks = {"hold": Task("hold", seconds=o.hold_s), f"fig8_T{o.T:g}": Task("fig8", T=o.T, laps=o.laps)}
	eps, out = list(range(o.episodes)), []
	for k in o.controllers.split(","):
		for tn, task in tasks.items():
			call = unit_call(k, o.cell, task, UNITS[0], "pi" if k == "mpcofB88" else "off", "clean" if o.clean else "ours")
			sh, sf, sec = fly_both(call, eps)
			rec = {"controller": k, "task": tn, "cell": o.cell, "clean": o.clean, "pos_sensor": o.pos_sensor, "unit": UNITS[0], "episodes": eps, "home": summary(sh),
			       "crazyflow": summary(sf), "crazyflow_wall_s": round(sec, 1)}
			out.append(rec)
			h, f = rec["home"], rec["crazyflow"]
			print(f"[ctrl172 smoke] {k:38s} {tn:9s} home err {h['err_deg']:7.2f}° st {h['stable']:.2f} pos {h['pos_m']:.3f} m"
			      f" | crazyflow err {f['err_deg']:7.2f}° st {f['stable']:.2f} pos {f['pos_m']:.3f} m div {f['diverged']}"
			      f" ({sec:.0f} s)", flush=True)
	if o.out:
		from wnn.io import research_yaml as ry
		ry.dump(out, o.out)


if __name__ == "__main__":
	main()
