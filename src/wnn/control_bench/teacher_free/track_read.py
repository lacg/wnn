"""CTRL-170: the figure-8 of a teacher-free memory (docs/ctrl170_prereg.md section 14), VAL units only. REPORT-ONLY.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.teacher_free.track_read --arm r3q --seed 1 --artifact NPZ --name ID --out-dir DIR
  ... --arm base --seed 1 --name ID --out-dir DIR     its teacher-trained paired base run on the same units (the scale)
  ... --check [--units 2]                              the base under the HOLD argv == under its own argv, nothing written

The scorer is scoring/track.py's (never reimplemented): the same reference, cell, laps and bars as the paper arms' figure-8.
Supplied here: the controller (test_read.py's) and the units, the paired run's VAL units. There is no TEST option: a TEST
read needs its own section and Luiz's word.
"""
import argparse, os, time

from wnn.io import research_yaml as ry

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")
PERIODS, LAPS = (15.0, 5.5, 3.5), 4.0


def controller_of(o):
	from wnn.control_bench.scoring.published import load_published
	from wnn.control_bench.teacher_free import test_read as TR
	from wnn.control_bench.teacher_free.run_setup import BASE_ARM
	return load_published(f"{BASE_ARM}_s{o.seed}") if o.arm == "base" else TR.teacher_free(o)


def fly(controller, cell, t, units):
	"""(summary, per-unit [succ %, err deg]) of one period."""
	from wnn.control.tracking import summarize_sink
	from wnn.control_bench.scoring import track
	sinks, metrics, _ = track.score_pc(controller, cell, t, LAPS, units)
	s = track.summary("", controller.tag, cell, t, sinks, metrics, LAPS)
	return s, [[float(summarize_sink(u)["success_pct"]), float(m[0])] for u, m in zip(sinks, metrics)]


def read(o, t):
	from wnn.control_bench.registry import run_log
	out = os.path.join(o.out_dir, f"{o.name}__track_{o.cell}+pos-{os.environ['ALLIN_POS_SENSOR']}_fig8_T{t:g}__val.yaml")
	if ry.exists(out):
		raise SystemExit(f"track_read: {out} exists")
	c, t0 = controller_of(o), time.time()
	units = run_log.val_units(c.tag)
	s, per_unit = fly(c, o.cell, t, units)
	s = dict(s, controller=o.name, split="VAL (tuning numbers, never reported)", unit_seeds=units, per_unit=per_unit,
	         artifact=o.artifact, wall_s=round(time.time() - t0, 1))
	os.makedirs(o.out_dir, exist_ok=True)
	ry.dump(s, out)
	print(f"VAL {o.name} {o.cell} T={t:g}: succ {s['success_pct']:.2f} RMSExy {s['rmse_xy']:.4f} RMSE3 {s['rmse3']:.4f} err {s['err']:.3f} "
	      f"trk-stbl {s.get('trk_stable_pct')} | {s['wall_s']} s", flush=True)


def check(o):
	"""A HOLD argv supplies everything but the reference, so the base must fly the same figure-8 under it, bit for bit."""
	from wnn.control_bench.registry import run_log
	from wnn.control_bench.teacher_free import test_read as TR
	from wnn.control_bench.teacher_free.scoring_cell import base_hold_cell
	cell, own = base_hold_cell(o.seed), controller_of(argparse.Namespace(arm="base", seed=o.seed))
	units = run_log.val_units(own.tag)[: o.units]
	same = all(fly(TR.published(cell, cell.genome), o.cell, t, units) == fly(own, o.cell, t, units) for t in PERIODS)
	print(f"CHECK base s{o.seed}, {o.units} VAL units, T {PERIODS}: {'IDENTICAL' if same else 'DIFFERENT'}", flush=True)
	raise SystemExit(0 if same else 2)


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--arm", default="r3q", help="a teacher-free arm, or `base`")
	ap.add_argument("--seed", type=int, required=True)
	ap.add_argument("--artifact", default=None)
	ap.add_argument("--name", default="check")
	ap.add_argument("--out-dir", default=None)
	ap.add_argument("--cell", choices=("all", "nom"), default="all")
	ap.add_argument("--T", type=float, default=None, help="one period (default: 15, 5.5 and 3.5 s)")
	ap.add_argument("--check", action="store_true")
	ap.add_argument("--units", type=int, default=2, help="--check only")
	o = ap.parse_args()
	if not os.environ.get("ALLIN_POS_SENSOR"):
		raise SystemExit("track_read: set ALLIN_POS_SENSOR=mocap (the standard read)")
	if o.check:
		check(o)
	for t in PERIODS if o.T is None else (o.T,):
		read(o, t)


if __name__ == "__main__":
	main()
