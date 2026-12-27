"""The classical rows of the standard tables on R3's VAL units (Luiz 26/12/2026: R3 results in the respective tables, with MPCOF).

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.scoring.val_reference --row mpcofBt|mpcofA|pid|lqi --task hold|15|5.5|3.5 --out-dir DIR [--check]

The scorers are the standard ones, not reimplemented: long_score.score_rival (hold, 10 s) and track.score_rival (figure-8), alt-integral
pi. Only the units change: the VAL units of the paired base runs s1 to s3 (20 each), where the R3 memories are read. The tuned row
B88 is the mpcofA call plus the probe options crossflow already flies it with (stack_call.probe_kwargs), instead of the cargo probe.
--check flies the 35 TEST units instead and compares with the published row of this classical controller; it writes nothing.
"""
import argparse, functools, os, time

import numpy as np

from wnn.io import research_yaml as ry

LAPS, HOLD_S = 4.0, 10.0


def val_units() -> list:
	from wnn.control_bench.registry import controller_ids as ids
	from wnn.control_bench.registry import run_log
	from wnn.control_bench.teacher_free.run_setup import BASE_ARM
	return [u for s in (1, 2, 3) for u in run_log.val_units(ids.wnn_tag(f"{BASE_ARM}_s{s}"))]


def tuned(on: bool):
	"""Arm row B88's options on the classical scorer (every call of this process)."""
	import wnn.control._accel as A
	from wnn.control_bench.crossflow.stack_call import probe_kwargs
	if on:
		real = A.score_classical_baseline
		# CTRL-192: the tuned options win over the call's own (the untuned mpcofA call carries model_motor_lag_s = 0.2)
		A.score_classical_baseline = functools.wraps(real)(lambda *aa, **kk: real(*aa, **{**kk, **probe_kwargs("mpcofB88")}))


def hold(row: str, scorer: str, units: list, out: str) -> dict:
	from wnn.control_bench.scoring import allin, long_score as LS
	from wnn.control_bench.scoring.rival_variant import RivalVariant
	LS.UNITS, t0 = units, time.time()
	tag, a, steps, U = LS.score_rival(scorer, "all", HOLD_S, RivalVariant(ai="pi"))
	import ram_controller
	npz = f"{out}/{row}+ai-pi__all+pos-mocap-val__10s.npz"
	np.savez(npz, units=U, meta=ry.dumps_line(dict(controller=f"{row}+ai-pi", cell="all", seconds=HOLD_S, steps=steps, tag=tag, units=len(U),
		episodes=int(a.test_episodes), abi=int(ram_controller.ABI_VERSION), wall_s=round(time.time() - t0, 1), columns=LS.COLUMNS)))
	return allin.summary_npz(f"{row}+ai-pi", HOLD_S, npz)


def fig8(row: str, scorer: str, t: float, units: list) -> dict:
	from wnn.control_bench.scoring import track as T
	T.scored_units = lambda: units
	tag, sinks, metrics, _ = T.score_rival(scorer, "all", t, LAPS, ai="pi")
	return T.summary(row, tag, "all", t, sinks, metrics, LAPS)


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--row", choices=("mpcofBt", "mpcofA", "pid", "lqi"), required=True)
	ap.add_argument("--task", choices=("hold", "15", "5.5", "3.5"), required=True)
	ap.add_argument("--out-dir", required=True)
	ap.add_argument("--check", action="store_true")
	o = ap.parse_args()
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("val_reference: set ALLIN_POS_SENSOR=mocap (the standard read)")
	from wnn.control_bench.scoring.published import UNITS
	units, scorer = list(UNITS) if o.check else val_units(), "mpcofA" if o.row == "mpcofBt" else o.row
	os.makedirs(o.out_dir, exist_ok=True)
	tuned(o.row == "mpcofBt")
	if o.task == "hold":
		s = hold(o.row, scorer, units, o.out_dir)
		name = f"{o.row}+ai-pi__all+pos-mocap-val__10s.yaml"
	else:
		k = "mpcofB" if o.row == "mpcofBt" else o.row
		s = fig8(k, scorer, float(o.task), units)
		name = f"{k}__track_all+pos-mocap-val+ai-pi_fig8_T{float(o.task):g}.yaml"
	if not o.check:
		ry.dump(dict(s, split="VAL (tuning numbers, never reported)", unit_seeds=units), f"{o.out_dir}/{name}")
	keys = ("stable", "err", "steady", "pos", "track_fail", "pos_succ", "tilt_succ", "success_pct", "rmse_xy", "rmse3")
	print("TEST CHECK" if o.check else "VAL", o.row, o.task, {k: round(s[k], 4) for k in keys if s.get(k) is not None}, flush=True)


if __name__ == "__main__":
	main()
