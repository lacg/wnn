"""CTRL-202: the driver record_ticks.py runs inside the recording build (env C202_*). It flies the standard scorers on
TEST units and compares each unit with the stored read, so the recorded ticks are those of the tables' flights. An R3-B
memory or a CTRL-204 rival, once built by its scorer, first flies the starts of start_flights.rs."""
import functools
import os

import numpy as np

UNITS = [int(u) for u in os.environ["C202_UNITS"].split(",")]
LOGS = "/Users/lacg/wnn/logs/controller"
# memory of a story: (artifact, stored TEST name)
R3B = {"187": ("ctrl187/data/ctrl170r3b_s{s}__it15000.npz", "ctrl187/data/test/ctrl187r3bp_s{s}_15k"),
       "190": ("ctrl190/data/ctrl170r3b_s{s}__it15000.npz", "ctrl190/data/test/ctrl190r3bt_s{s}_15k"),
       "196": ("ctrl196/data/hints/ctrl170r3b_s{s}__it15000.npz", "ctrl196/data/test/ctrl196r3bn_s{s}_15k"),
       "211": ("ctrl211/data/tilted/ctrl170r3b_s{s}__it15000.npz", "ctrl211/data/test/ctrl211r3bu_s{s}_15k")}
FAIR = ("pidabp", "fpid", "fgeo")   # CTRL-204 (fair/frozen.py): the old PID gains + the tilt correction, tuned PID, geometric
FAIR_HOLD = "ctrl204/test/allin/{name}+ai-pi__all+pos-mocap-087307d6__10s.npz"
B88 = dict(probe_bias_comp=True, probe_mpc_weights=(100.0, 0.125, 1.0), probe_observer_gain=0.02, model_motor_lag_s=0.25)


def to_file(name):
	path = os.path.join(os.environ["C202_OUT"], f"{name}.f64")
	if os.path.exists(path):
		os.remove(path)
	os.environ["C202_FILE"] = path


def done(name, verdict):
	import ram_controller
	ram_controller.c202_flush()
	os.environ["C202_FILE"] = ""
	print(f"[c202] {name}: {verdict}", flush=True)


def starts_first(name, nominal_anchor=False):
	"""The next scorer call of this controller (its hold: no path) flies the starts before its own episodes; "" = none."""
	os.environ["C202_START"], os.environ["C202_NOMINAL_ANCHOR"] = name, str(int(nominal_anchor))


def r3b(story, seed):
	import argparse
	from wnn.control_bench.teacher_free import test_read as TR
	art, stored = (os.path.join(LOGS, p.format(s=seed)) for p in R3B[story])
	return TR.teacher_free(argparse.Namespace(arm="r3b", seed=int(seed), artifact=art)), stored


def fly_r3b(name, pc, stored, cell):
	from wnn.io import research_yaml as ry
	from wnn.control_bench.teacher_free import test_read as TR, track_read as VR
	starts_first(name if cell == "hold" else "", pc.ec0.anchor_nominal())
	for unit in UNITS:
		to_file(f"{name}_{cell}_u{unit}")
		if cell == "hold":
			got = TR.fly(pc, [unit])[3][0]
			old = np.load(f"{stored}__all+pos-mocap__10s.npz")["units"]
			same = np.array_equal(got, old[old[:, 0] == unit][0], equal_nan=True)
		else:
			t = float(cell.split("_")[1])
			old = ry.load(f"{stored}__track_all+pos-mocap_fig8_T{t:g}.yaml")
			same = VR.fly(pc, "all", t, [unit])[1][0] == old["per_unit"][old["unit_seeds"].index(unit)]
		done(f"{name} {cell} unit {unit}", "IDENTICAL to the stored TEST read" if same else "DIFFERENT")


def tuned(real, extra):
	"""`real` with the row's extra keywords; wraps keeps its signature, which the floored cells read."""
	@functools.wraps(real)
	def call(*a, **k):
		return real(*a, **{**k, **extra})
	return call


def stored_hold(name, unit, got):
	old = np.load(os.path.join(LOGS, FAIR_HOLD.format(name=name)))["units"]
	same = np.array_equal(got, old[old[:, 0] == unit][0], equal_nan=True)
	return " IDENTICAL to the stored TEST read" if same else " DIFFERENT from the stored TEST read"


def fly_rival(name, cell):
	from wnn.control import _accel as A
	from wnn.control_bench.scoring import long_score as LS, track
	from wnn.control_bench.scoring.rival_variant import RivalVariant
	key, extra = ("mpcofA", B88) if name == "mpcof" else (name, {})
	starts_first(name if name in FAIR and cell == "hold" else "")
	real = A.score_classical_baseline
	A.score_classical_baseline = tuned(real, extra)
	try:
		for unit in UNITS:
			to_file(f"{name}_{cell}_u{unit}")
			if cell == "hold":
				LS.UNITS = [unit]
				got = LS.score_rival(key, "all", 10.0, RivalVariant(ai="pi"))[3][0]
				done(f"{name} hold unit {unit}", f"stable {got[1]} err {got[2]:.4f} pos {got[8]:.4f}" + (stored_hold(name, unit, got) if name in FAIR else ""))
				continue
			t = float(cell.split("_")[1])
			track.scored_units = lambda unit=unit: [unit]
			_, sinks, metrics, _ = track.score_rival(key, "all", t, 4.0, ai="pi")
			verdict = f"err {metrics[0][0]:.4f}"
			if name == "mpcof":
				sink = np.fromfile(f"{os.environ.get('C202_FIXTURES', LOGS + '/ctrl101/data/fixtures')}/all_fig8_T{t:g}_ai-pi/sink_rowB88.f64").reshape(35, -1)
				got, old = np.asarray(sinks[0], float).reshape(100, -1), sink[unit - 99990101].reshape(100, -1)
				same = np.array_equal(got, old, equal_nan=True)
				verdict += " IDENTICAL to the stored TEST sink" if same else f" largest difference to the stored TEST sink {np.nanmax(np.abs(got - old), axis=0)}"
			done(f"{name} {cell} unit {unit}", verdict)
	finally:
		A.score_classical_baseline = real


def main():
	import ram_controller
	print(f"[c202] ram_controller {ram_controller.ABI_VERSION} {getattr(ram_controller, '__file__', 'built in')}", flush=True)
	for c in os.environ["C202_CONTROLLERS"].split(","):
		cells = os.environ["C202_CELLS"].split(",")
		if c.startswith("r3b"):
			_, story, seed = c.split(":")
			pc, stored = r3b(story, seed)
			for cell in cells:
				fly_r3b(f"r3b{story}s{seed}", pc, stored, cell)
		else:
			for cell in cells:
				fly_rival(c, cell)


main()
