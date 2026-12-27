"""CTRL-170: the ONE TEST read of a teacher-free memory that holds at n = 3 (docs/ctrl170_prereg.md §10.2). REPORT-ONLY.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.teacher_free.test_read --arm r3q --seed 1 --artifact NPZ --name ID --out-dir DIR
  ... --check base [--units 2]   the cell check: the DAgger base sN under the HOLD argv must reproduce its published
                                 all-in rows (a published TEST read; no teacher-free memory is scored)
  ... --check val  [--units 2]   the plumbing check: the teacher-free memory on VAL units, nothing written

The cell is THE standard all-in: hold 10 s, every perturbation, mocap position sensor, 35 TEST units x 100 episodes. The
scorer is scoring/long_score.py (never reimplemented) and the summary is scoring/allin.py's; the only thing supplied here
is the controller: the teacher-free run's spec, genome and frozen self-flown ladder in place of a phased_ga winner's.
Refuses to overwrite an existing read (TEST is read once). A non-teacher-free table never reads this directory.
"""
import argparse, contextlib, os, time

from wnn.io import research_yaml as ry

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")
CELL, HORIZON = "all", 10.0


def log(msg):
	print(f"[ctrl170-test {time.strftime('%H:%M:%S')}] {msg}", flush=True)


@contextlib.contextmanager
def supplied(controller):
	"""long_score flies `controller` (a PublishedController) instead of loading a winner file."""
	from wnn.control_bench.scoring import long_score as LS
	real, LS.load_published = LS.load_published, lambda _name: controller
	try:
		yield LS
	finally:
		LS.load_published = real


def published(cell, genome):
	"""The PublishedController of a teacher-free run or a ScoringCell (tag, a, ec0, spec, thresholds)."""
	from wnn.control_bench.scoring.published import UNITS, PublishedController
	if [int(u) for u in cell.a.test_seeds] != UNITS:
		raise SystemExit(f"test_read: {cell.tag}: test seeds are not the 35 TEST units")
	return PublishedController(cell.tag, "", cell.a, cell.ec0, cell.spec, genome, cell.thresholds)


def fly(controller, units):
	with supplied(controller) as LS:
		return LS.score_wnn(controller.tag, CELL, HORIZON, units=units)


def teacher_free(o):
	from wnn.control_bench.teacher_free import run_setup as S
	from wnn.control_bench.teacher_free.val_gate import trained_genome
	run = S.setup(o.arm, o.seed, log=log, tilt_inputs=S.tilt_inputs_of(o.artifact))
	return published(run, trained_genome(run, o.artifact)[0])


def check_base(o):
	"""The HOLD argv's all-in cell == the published one: bit-equal rows on the first units, both flown on THIS wheel (a cache
	of an older ABI differs in the third decimal: the scorer moved, not the cell)."""
	import numpy as np
	from wnn.control_bench.scoring import long_score as LS
	from wnn.control_bench.scoring.published import UNITS
	from wnn.control_bench.teacher_free.run_setup import BASE_ARM
	from wnn.control_bench.teacher_free.scoring_cell import base_hold_cell
	cell, units = base_hold_cell(o.seed), UNITS[: o.units]
	U = fly(published(cell, cell.genome), units)[3]
	V = LS.score_wnn(f"{BASE_ARM}_s{o.seed}", CELL, HORIZON, units=units)[3]
	same = np.array_equal(U, V, equal_nan=True)
	log(f"CHECK base s{o.seed}: HOLD argv vs its own argv, {o.units} units: {'IDENTICAL' if same else 'DIFFERENT'}")
	raise SystemExit(0 if same else 2)


def check_val(o):
	from wnn.control_bench.registry import run_log as T
	c = teacher_free(o)
	U = fly(c, T.val_units(c.tag)[: o.units])[3]
	log(f"CHECK val {o.name}: stable {100 * U[:, 1].mean():.1f} err {U[:, 2].mean():.2f} pos {U[:, 8].mean():.3f} (VAL units, not a read)")


def read(o):
	import numpy as np
	from wnn.control_bench.scoring import allin
	from wnn.control_bench.scoring.published import UNITS
	import ram_controller
	out = os.path.join(o.out_dir, f"{o.name}__{CELL}+pos-{os.environ['ALLIN_POS_SENSOR']}__10s")
	if os.path.exists(out + ".npz") or ry.exists(out + ".yaml"):
		raise SystemExit(f"test_read: {out} exists: TEST is read once")
	os.makedirs(o.out_dir, exist_ok=True)
	t0 = time.time()
	tag, a, steps, U = fly(teacher_free(o), UNITS)
	from wnn.control_bench.scoring.long_score import COLUMNS
	meta = dict(controller=o.name, cell=CELL, seconds=HORIZON, steps=steps, tag=tag, units=len(U), episodes=int(a.test_episodes),
	            abi=int(ram_controller.ABI_VERSION), wall_s=round(time.time() - t0, 1), columns=COLUMNS, artifact=o.artifact)
	np.savez(out + ".npz", units=U, meta=ry.dumps_line(meta))
	s = dict(allin.summary_npz(o.name, HORIZON, out + ".npz"), paired=tag, artifact=o.artifact, err_yaw=float(U[:, 7].mean()))
	ry.dump(s, out + ".yaml")
	print(f"TEST {o.name}: stable {s['stable']:.2f} err {s['err']:.3f} heading {s['err_yaw']:.3f} steady {s['steady']:.3f} pos {s['pos']:.3f} | "
	      f"succ {100 * (1 - s['track_fail'] / s['episodes']):.2f} pos_succ {s['pos_succ']} tilt_succ {s['tilt_succ']} | {s['wall_s']} s", flush=True)


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--arm", default="r3q")
	ap.add_argument("--seed", type=int, required=True)
	ap.add_argument("--artifact", default=None)
	ap.add_argument("--name", default="check")
	ap.add_argument("--out-dir", default=None)
	ap.add_argument("--check", choices=("base", "val"), default=None)
	ap.add_argument("--units", type=int, default=2, help="checks only")
	o = ap.parse_args()
	if not os.environ.get("ALLIN_POS_SENSOR"):
		raise SystemExit("test_read: set ALLIN_POS_SENSOR=mocap (the standard read)")
	{"base": check_base, "val": check_val, None: read}[o.check](o)


if __name__ == "__main__":
	main()
