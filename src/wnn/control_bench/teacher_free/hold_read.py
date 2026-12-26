"""CTRL-184: the all-in HOLD of a teacher-free memory (10 s, every perturbation, mocap) on VAL units only. REPORT-ONLY.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.teacher_free.hold_read --arm r3q --seed 1 --artifact NPZ --name ID --out-dir DIR [--units N]

val_gate's HOLD cell flies mass +-15 % (the paired run's own), so it cannot show what light aircraft do; this is the cell the paper
table reads (test_read.py's, the same scorer and summary) on the paired run's 20 VAL units. There is no TEST option.
"""
import argparse, os, time

from wnn.io import research_yaml as ry

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--arm", required=True)
	ap.add_argument("--seed", type=int, required=True)
	ap.add_argument("--artifact", required=True)
	ap.add_argument("--name", required=True)
	ap.add_argument("--out-dir", required=True)
	ap.add_argument("--units", type=int, default=20, help="smoke only: the first N VAL units")
	o = ap.parse_args()
	if not os.environ.get("ALLIN_POS_SENSOR"):
		raise SystemExit("hold_read: set ALLIN_POS_SENSOR=mocap (the standard read)")
	import numpy as np
	import ram_controller
	from wnn.control_bench.registry import run_log
	from wnn.control_bench.scoring import allin
	from wnn.control_bench.scoring.long_score import COLUMNS
	from wnn.control_bench.teacher_free import test_read as TR
	c, t0 = TR.teacher_free(o), time.time()
	units = run_log.val_units(c.tag)[: o.units]
	tag, a, steps, U = TR.fly(c, units)
	os.makedirs(o.out_dir, exist_ok=True)
	out = os.path.join(o.out_dir, f"{o.name}__{TR.CELL}+pos-{os.environ['ALLIN_POS_SENSOR']}__10s__val")
	np.savez(out + ".npz", units=U, meta=ry.dumps_line(dict(
		controller=o.name, cell=TR.CELL, seconds=TR.HORIZON, steps=steps, tag=tag, units=len(U), episodes=int(a.test_episodes),
		abi=int(ram_controller.ABI_VERSION), wall_s=round(time.time() - t0, 1), columns=COLUMNS, artifact=o.artifact)))
	s = dict(allin.summary_npz(o.name, TR.HORIZON, out + ".npz"), split="VAL (tuning numbers, never reported)", unit_seeds=units,
	         paired=tag, artifact=o.artifact, lost_per_unit=[int(x) for x in U[:, 9]])
	ry.dump(s, out + ".yaml")
	print(f"VAL {o.name} all-in hold: succ {100 * (1 - s['track_fail'] / s['episodes']):.2f} ({s['track_fail']} lost of {s['episodes']}) stable {s['stable']:.2f} "
	      f"err {s['err']:.3f} steady {s['steady']:.3f} pos {s['pos']:.3f} | {s['wall_s']} s", flush=True)


if __name__ == "__main__":
	main()
