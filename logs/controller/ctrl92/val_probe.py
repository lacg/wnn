"""CTRL-92 VAL probe: the PRIVILEGED teacher itself scored as a controller, vs the normal MPCOF teacher.

  val_probe.py <ctrl83_dir> <cell> <out.npz> [--units N] [--workers W]

  ctrl83_dir: a directory holding the COMMITTED cells.py + score_cell.py to use (git show <rev>:... into it) —
              the probe imports exactly those, never the live checkout's working copy.
  cell      : a cells.CELLS id (`all` = the golden cell; `all_a70` = the un-floored Amendment-4 cell).

VAL-ONLY. Units = the l2b reference run's VAL units (ctrl_gap_student_trace.val_units, disjoint from TEST by
construction and refused if not). Per unit, the cascade MPCOF rival call (est-fed row A and oracle-fed row C) is
captured exactly as score_cell.rival_call builds it (floored cells: the selected 100 episodes) and re-issued on this
tree's wheel twice: teacher_privileged = False (gate: must equal the captured row) and True, with episode_out.
Per episode: err (deg), stable, equal-thrust T/W, yaw-sacrifice T/W, the unit's weakest motor factor, mass factor.
No training, no selection, nothing reported as a TEST number.
"""
import argparse, inspect, math, os, sys
os.environ["WNN_CONTROLLER_GPU_EVAL"] = "0"
import numpy as np

FEEDS = (("A", True, "MPCOF>rate est-fed"), ("C", False, "MPCOF>rate oracle-fed"))


def _setup(ctrl83_dir):
	sys.path.insert(0, "/Users/lacg/wnn/scripts")
	sys.path.insert(0, "/Users/lacg/wnn/logs/controller/ctrl80")
	sys.path.insert(0, ctrl83_dir)
	import cells as C
	import score_cell as SC
	assert os.path.dirname(os.path.abspath(C.__file__)) == os.path.abspath(ctrl83_dir), C.__file__
	return C, SC


def _bound(fn, aa, kk):
	b = inspect.signature(fn).bind(*aa, **kk)
	b.apply_defaults()
	return dict(b.arguments)


def score_unit(job):
	ctrl83_dir, cell, unit = job
	C, SC = _setup(ctrl83_dir)
	import ctrl_gap_student_trace as T
	tag, _, a, ec0 = SC.load_run("wnn_s1")
	ec = C.apply(cell, ec0)
	floored = C.floor_of(cell) is not None
	rows = []
	for feed, est, label in FEEDS:
		rv = ("mpcof" + feed, 4, None, est, label)
		r, call, real, kept = SC.rival_call(a, ec, unit, rv, cell if floored else None)
		kw = _bound(real, *call)
		asym = np.asarray(kw["dist_motor_asym"], dtype=float)
		mass = np.asarray(kw["s1_mass"], dtype=float)
		kt, g = float(kw["af_k_thrust"]), float(kw["af_gravity"])
		w = mass * g
		eq_tw = 4.0 * kt * asym.min() / w
		ys_tw = 2.0 * kt * (min(asym[0], asym[2]) + min(asym[1], asym[3])) / w
		for priv in (False, True):
			ep = []
			row = real(**{**kw, "teacher_privileged": priv, "episode_out": ep})
			if not priv and (abs(row[1] - r["mean_attitude_error_deg"]) > 1e-9 or abs(row[0] - r["stable_rate"]) > 1e-12):
				raise SystemExit(f"u{unit} {feed}: the re-issued non-privileged row != the captured row (wheel skew?)")
			e = np.asarray(ep, dtype=float).reshape(-1, 2)
			if abs(e[:, 0].mean() - row[1]) > 1e-6:
				raise SystemExit(f"u{unit} {feed} priv={priv}: episode_out does not average to the row")
			for i in range(len(e)):
				rows.append([unit, i, 0 if feed == "A" else 1, int(priv), e[i, 0], e[i, 1], eq_tw[i], ys_tw[i],
				             asym.min(), mass[i] / 0.0393])
	return rows


def summarize(R):
	cols = "unit ep feed priv err stable eqtw ystw amin massf".split()
	ix = {c: i for i, c in enumerate(cols)}

	def cell(m):
		if not m.any():
			return "    n/a      "
		f = 100.0 * (1.0 - R[m, ix["stable"]].mean())
		return f"{f:5.1f}% {R[m, ix['err']].mean():6.2f}"
	bins = [(0, 1.0), (1.0, 1.25), (1.25, 1.44), (1.44, 1.6), (1.6, 2.0), (2.0, 9.0)]
	for feed, name in ((0, "A est-fed"), (1, "C oracle-fed")):
		base = R[:, ix["feed"]] == feed
		print(f"\n== {name}: fail% / mean err deg (normal MPCOF | PRIVILEGED) ==")
		print(f"{'slice':28s} {'n':>5s}  {'normal':>14s}  {'privileged':>14s}")
		def line(lbl, m):
			n = int((m & (R[:, ix['priv']] == 0)).sum())
			print(f"{lbl:28s} {n:5d}  {cell(m & (R[:, ix['priv']] == 0)):>14s}  {cell(m & (R[:, ix['priv']] == 1)):>14s}")
		line("ALL", base)
		for lo, hi in bins:
			line(f"eqT/W [{lo:.2f},{hi:.2f})", base & (R[:, ix["eqtw"]] >= lo) & (R[:, ix["eqtw"]] < hi))
		for lo, hi in ((0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.5)):
			line(f"unit min motor [{lo},{hi})", base & (R[:, ix["amin"]] >= lo) & (R[:, ix["amin"]] < hi))
		line("yaw-sacrifice T/W < 1", base & (R[:, ix["ystw"]] < 1.0))


if __name__ == "__main__":
	ap = argparse.ArgumentParser()
	ap.add_argument("ctrl83_dir")
	ap.add_argument("cell")
	ap.add_argument("out")
	ap.add_argument("--units", type=int, default=0, help="first N VAL units (0 = all)")
	ap.add_argument("--workers", type=int, default=4)
	o = ap.parse_args()
	C, SC = _setup(o.ctrl83_dir)
	import ctrl_gap_student_trace as T
	import wnn.control._accel as A
	units = T.val_units(C.WNN_TAG.format(s=1))
	units = units[:o.units] if o.units else units
	print(f"[ctrl92-probe] wheel ABI {A.require_accel().ABI_VERSION} | cells {os.path.abspath(C.__file__)} | cell "
	      f"{o.cell} floor {C.floor_of(o.cell)} | VAL units {units}", flush=True)
	jobs = [(o.ctrl83_dir, o.cell, u) for u in units]
	if o.workers > 1:
		import multiprocessing as mp
		with mp.get_context("spawn").Pool(o.workers) as pool:
			out = pool.map(score_unit, jobs)
	else:
		out = [score_unit(j) for j in jobs]
	R = np.array([r for rows in out for r in rows], dtype=float)
	np.savez(o.out, eps=R, units=np.array(units), cell=o.cell, cells_file=os.path.abspath(C.__file__))
	summarize(R)
