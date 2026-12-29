"""CTRL-218 (docs/ctrl170_prereg.md section 48): no_thrust_error.py's read, the standard TEST without the random hover thrust error, for one R3
memory given by its file. Same cell, same flights, same files, so scoring/level_attitude.py and path_attitude.py repeat them. REPORT-ONLY.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.mismatch.no_thrust_error_memory --arm r3b --seed 1 --artifact NPZ --name ctrl218r3bo_s1_15k
      --task hold|15|5.5|3.5 --out-dir DIR

One read per memory: an existing file is refused.
"""
import argparse
import os

from wnn.control_bench.mismatch import no_thrust_error as N


def main():
	from wnn.control_bench.teacher_free.test_read import teacher_free
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--arm", required=True, choices=("r3q", "r3b"))
	ap.add_argument("--seed", type=int, required=True)
	ap.add_argument("--artifact", required=True)
	ap.add_argument("--name", required=True, help="the files' stem and the read's controller name")
	ap.add_argument("--task", required=True, choices=N.TASKS)
	ap.add_argument("--out-dir", required=True)
	o = ap.parse_args()
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("no_thrust_error_memory: set ALLIN_POS_SENSOR=mocap (the standard read)")
	os.environ["CTRL210_DATA"] = o.out_dir   # where no_thrust_error.read writes
	N.read(teacher_free(o), o.name, o.artifact, o.task)


if __name__ == "__main__":
	main()
