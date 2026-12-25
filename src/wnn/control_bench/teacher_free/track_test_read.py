"""CTRL-170: the ONE TEST figure-8 read of a teacher-free memory (docs/ctrl170_prereg.md section 20). REPORT-ONLY.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.teacher_free.track_test_read --arm r3q --seed 1 --artifact NPZ --name ID --out-dir DIR
  ... --check VAL_YAML     the plumbing check: re-fly that stored VAL read (one period) and compare every field, nothing written

The cell is the paper arms' figure-8 (scoring/track.py, never reimplemented): 35 TEST units x 100 episodes, every
perturbation, mocap position sensor, T = 15 / 5.5 / 3.5 s, 1 s ramp + 4 laps. The flight is track_read.py's; only the units
differ. Refuses to overwrite an existing read (TEST is read once).
"""
import argparse, os, time

from wnn.io import research_yaml as ry

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")
CELL = "all"
ADDED = ("controller", "split", "unit_seeds", "per_unit", "artifact", "wall_s")   # the keys a reader adds to track.summary


def out_path(o, t):
	return os.path.join(o.out_dir, f"{o.name}__track_{CELL}+pos-{os.environ['ALLIN_POS_SENSOR']}_fig8_T{t:g}.yaml")


def refuse_second_read(o, periods):
	"""Before any episode: a part-read arm is resumed one missing period at a time (--T), never flown again."""
	for t in periods:
		if ry.exists(out_path(o, t)):
			raise SystemExit(f"track_test_read: {out_path(o, t)} exists: TEST is read once")


def read(o, controller, t):
	from wnn.control_bench.scoring.published import UNITS
	from wnn.control_bench.teacher_free import track_read as VR
	t0 = time.time()
	s, per_unit = VR.fly(controller, CELL, t, UNITS)
	s = dict(s, controller=o.name, split="TEST", unit_seeds=list(UNITS), per_unit=per_unit, artifact=o.artifact, wall_s=round(time.time() - t0, 1))
	os.makedirs(o.out_dir, exist_ok=True)
	ry.dump(s, out_path(o, t))
	print(f"TEST {o.name} T={t:g}: succ {s['success_pct']:.2f} RMSExy {s['rmse_xy']:.4f} RMSE3 {s['rmse3']:.4f} err {s['err']:.3f} "
	      f"trk-stbl {s['trk_stable_pct']} | {s['units']} units {s['episodes']} ep | {s['wall_s']} s", flush=True)


def check(o, controller):
	from wnn.control_bench.scoring import track
	from wnn.control_bench.teacher_free import track_read as VR
	old = ry.load(o.check)
	s, per_unit = VR.fly(controller, CELL, float(old["period_s"]), old["unit_seeds"])
	diff = track.reproduce_diff({k: v for k, v in old.items() if k not in ADDED}, s)
	same = not diff and per_unit == old["per_unit"]
	print(f"CHECK {o.check}: {'IDENTICAL' if same else 'DIFFERENT'} {diff}", flush=True)
	raise SystemExit(0 if same else 2)


def main():
	from wnn.control_bench.teacher_free.track_read import PERIODS, controller_of
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--arm", required=True, choices=("r3q", "r3b"))
	ap.add_argument("--seed", type=int, required=True)
	ap.add_argument("--artifact", required=True)
	ap.add_argument("--name", default="check")
	ap.add_argument("--out-dir", default=None)
	ap.add_argument("--T", type=float, default=None, help="one period (default: 15, 5.5 and 3.5 s)")
	ap.add_argument("--check", default=None, metavar="VAL_YAML")
	o = ap.parse_args()
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("track_test_read: set ALLIN_POS_SENSOR=mocap (the standard read)")
	if o.check:
		check(o, controller_of(o))
	if not o.out_dir:
		raise SystemExit("track_test_read: --out-dir is required for a read")
	periods = PERIODS if o.T is None else (o.T,)
	refuse_second_read(o, periods)
	controller = controller_of(o)
	for t in periods:
		read(o, controller, t)


if __name__ == "__main__":
	main()
