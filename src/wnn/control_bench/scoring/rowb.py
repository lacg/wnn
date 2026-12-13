"""Row B (eq-info MPCOF = THE comparator, docs/ctrl_rival_row_ruling.md §1) through the cargo probe. REPORT-ONLY.

  python -m wnn.control_bench.scoring.rowb cell <cell> <out.yaml>              the 2 s CTRL-83 panel row
  python -m wnn.control_bench.scoring.rowb long <cell> <seconds> <out.yaml>    the all-in row at a horizon (allin.py)
  ... [--alt-integral off|pi|pole3]                     CTRL-148 (Luiz 12/12): every row flies the L3 altitude
                                                        integrator (altitude_integrator.rs, the TWTM teacher's law);
                                                        off = the fixture of before, byte-identical
  ... [--trace-eps 0,5 [--trace-units 99990101,...]]   CTRL-119: also the per-step trace of those episodes (all units
                                                        when --trace-units is absent), rows A / B / C, one file per
                                                        (row, unit) beside the fixture (read_traces)

Row B (MPCOF>rate est-fed + attitude-bias compensation) exists only in the cargo probe
(rival_probe_tests::test_units_rival_rows_rescore_f32_lineage). This writes that test's fixture for the STRESSED
config (indi_fixture: classical_baseline's own samplers, nothing re-derived), runs the test, and parses its [rescore]
rows A / B / C. Gates: the test's self_check (this build == the installed wheel on unit 1 of THIS fixture), and row A
== the Python scorer's mpcofA row of the same cell / horizon when that cache exists (exit 2 on mismatch). Floored
cells (Amendment 5): the fixture holds the cell's accepted episodes (stress_cells.floor_args on the pool).

WNN-7: ctrl83/rowb.py + ctrl93/rowb_long.py, whose fixture writers were near-copies. The REAL difference is kept and
named: the 2 s panel builds its fixture from the l2b reference run (wnn_s1), the all-in from l2bnm_s1. The probe is
built from THIS checkout's sources (a branch's harness never scores row B with another checkout's Rust).
"""
import dataclasses as dc
import os
import re
import subprocess
import sys

import numpy as np

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.scoring import indi_fixture as F
from wnn.control_bench.scoring import stress_cells as C
from wnn.control_bench.scoring.published import load_run
from wnn.io import research_yaml as ry

TEST = "rival_probe_tests::test_units_rival_rows_rescore_f32_lineage"
MPCOF = 4
RX = re.compile(r"\[rescore\] row (\w+) NEW\(f32\): stable ([\d.]+) err ([\d.]+) steady ([\d.]+) pos ([\d.]+) fails (\d+)/(\d+)")
RX_TRACK_FAIL = re.compile(r"\[rescore\] row (\w+) NEW\(f32\): .*? fails \d+/\d+ track-fail (\d+)/\d+")
RX_LIT = re.compile(r"\[rescore-lit\] row (\w+) n_succ (\d+) tilt (\S+) tilt_succ (\S+) pos_succ (\S+)")
PANEL_REF, LONG_REF = "wnn_s1", "l2bnm_s1"
RX_TRACE_FILE = re.compile(r"^trace_row(\w+)_unit_(\d+)\.f64$")


def trace_lines(unit, trace_eps, trace_units=None):
	"""CTRL-119: the fixture line asking the cargo probe for the per-step trace of `trace_eps` on this unit ([] = off:
	no key, the probe traces nothing). trace_units=None traces every unit of the fixture."""
	if not trace_eps or (trace_units is not None and int(unit) not in {int(u) for u in trace_units}):
		return []
	return [F.line("track_trace_eps", [int(e) for e in trace_eps])]


def clear_traces(fix):
	"""Remove the trace files of an earlier probe run (a fixture rewritten without a trace must not leave stale ones)."""
	for name in os.listdir(fix):
		if RX_TRACE_FILE.match(name):
			os.remove(os.path.join(fix, name))


def read_traces(fix):
	"""{(row, unit): rows} of the probe's trace files (raw little-endian f64, ram_controller.TRACK_TRACE_ROW per row —
	the score_controllers_cpu / score_classical_baseline layout, so probes/trace_probe.py's readers apply)."""
	import ram_controller as RC
	out = {}
	for name in sorted(os.listdir(fix)):
		m = RX_TRACE_FILE.match(name)
		if m:
			out[(m.group(1), int(m.group(2)))] = np.fromfile(os.path.join(fix, name), dtype="<f8").reshape(-1, RC.TRACK_TRACE_ROW)
	return out


def unit_fields(a, ec, unit, fl):
	"""The score_classical_baseline arguments of one unit; on a floored cell the SAME pool + selection the Python
	scorers apply to the captured rival call (stress_cells.floor_args)."""
	from wnn.control._accel import score_classical_baseline
	n = int(a.test_episodes)
	if fl is None:
		return F.with_defaults(F.fields(a, ec, unit), score_classical_baseline)
	a.test_episodes = C.FLOOR_POOL
	try:
		f = F.with_defaults(F.fields(a, ec, unit), score_classical_baseline)
	finally:
		a.test_episodes = n
	return C.floor_args(f, "rival", fl, n)[0]


def write_fixture(cell, out_dir, ref, seconds=None, units=None, trace_eps=None, trace_units=None, variant=None):
	"""ref = the run whose argv builds the plant; seconds=None keeps the run's horizon; units=None = its 35 TEST units
	(CTRL-88 passes its VAL units: same builder, only the list differs). trace_eps / trace_units: CTRL-119 (trace_lines).
	variant: a RivalVariant (CTRL-148 altitude integral, CTRL-152 flown omega / retuned knobs); None = the published
	row (the fixture of before)."""
	from wnn.control_bench.scoring.rival_variant import RivalVariant
	variant = RivalVariant() if variant is None else variant
	from wnn.control._accel import score_classical_baseline
	_, _, a, ec0 = load_run(ref)
	ec = C.apply(cell, ec0)   # with_pos_sensor included: the sensor comes ONLY from ALLIN_POS_SENSOR
	ec = variant.edit(ec)
	if seconds is not None:
		ec = dc.replace(ec, steps_per_episode=int(round(seconds / float(ec.dt))))
	fl = C.floor_of(cell)
	os.makedirs(out_dir, exist_ok=True)
	clear_traces(out_dir)
	for i, unit in enumerate(int(u) for u in (a.test_seeds if units is None else units)):
		f = unit_fields(a, ec, unit, fl)
		if int(f["steps"]) != ec.steps_per_episode:
			sys.exit(f"CTRL93 GATE FAIL: fixture steps {f['steps']} != {ec.steps_per_episode}")
		lines = [F.line("unit_seed", unit)] + [F.line(k, v) for k, v in f.items()] + variant.fixture_lines()
		lines += trace_lines(unit, trace_eps, trace_units)
		if i == 0:
			call = {k: v for k, v in f.items() if k not in ("init_qs", "init_omegas", "steps", "stable_deg")}
			r = score_classical_baseline(MPCOF, f["init_qs"], f["init_omegas"], f["steps"], f["stable_deg"], **call)
			lines.append(F.line("expect_est_row", [r[0], r[1], r[2], r[4]]))
		open(os.path.join(out_dir, f"unit_{unit}.txt"), "w").write("\n".join(lines) + "\n")


def run_probe(fix, out, threads, who):
	"""Run the cargo probe on a fixture dir; {row: {stable, err, steady, pos, fails, episodes[, track_fail, lit]}}."""
	P = BenchPaths.from_env()
	env = {**os.environ, "PYO3_PYTHON": P.python, "WNN_RIVAL_RESCORE_FIXTURE": fix,
	       "RAYON_NUM_THREADS": os.environ.get("RAYON_NUM_THREADS", threads)}
	cmd = ["nice", "-n", "15", "cargo", "test", "--release", "-p", "ram_controller", "--lib", "--no-default-features",
	       TEST, "--", "--ignored", "--nocapture", "--test-threads", "1"]
	p = subprocess.run(cmd, cwd=str(P.accelerator), env=env, capture_output=True, text=True)
	log = p.stdout + p.stderr
	open(out + ".log", "w").write(log)
	if p.returncode != 0 or "[self-check]" not in log:
		print(f"{who} GATE FAIL: row B cargo probe failed (rc {p.returncode}); see {out}.log", file=sys.stderr)
		sys.exit(2)
	rows = {m.group(1): dict(stable=float(m.group(2)), err=float(m.group(3)), steady=float(m.group(4)),
	                         pos=float(m.group(5)), fails=int(m.group(6)), episodes=int(m.group(7))) for m in RX.finditer(log)}
	if sorted(rows) not in (["A", "B", "C"], ["A", "B", "B88", "C"]):   # B88: CTRL-139 (the tuned row, newer builds)
		print(f"{who} GATE FAIL: expected rows A/B/C[/B88], got {sorted(rows)}", file=sys.stderr)
		sys.exit(2)
	return rows, log


def gate_row_a(a_npz, row_a, fails_col, who):
	if not os.path.exists(a_npz):
		return "row-A gate n/a (no mpcofA cache yet)"
	U = np.load(a_npz)["units"]
	if abs(U[:, 2].mean() - row_a["err"]) > 0.0006 or int(U[:, fails_col].sum()) != row_a["fails"]:
		print(f"{who} GATE FAIL: probe row A {row_a} != mpcofA err {U[:, 2].mean():.4f} fails {int(U[:, fails_col].sum())}",
		      file=sys.stderr)
		sys.exit(2)
	return "row-A gate ok"


def panel(cell, out):
	data = BenchPaths.from_env().logs / "ctrl83" / "data"
	fix = str(data / "fixtures" / cell)
	write_fixture(cell, fix, PANEL_REF)
	rows, _ = run_probe(fix, out, "6", "CTRL83")
	gate_row_a(str(data / f"mpcofA__{cell}.npz"), rows["A"], 7, "CTRL83")
	ry.dump(dict(cell=cell, rows=rows, abi_wheel=int(__import__("ram_controller").ABI_VERSION)), out)
	b = rows["B"]
	print(f"[ctrl83] mpcofB   {cell:7s} stable {b['stable']:.2f} err {b['err']:.3f} steady {b['steady']:.3f} pos {b['pos']:.4f} "
	      f"fails {b['fails']}/{b['episodes']} (cargo probe; self-check ok)", flush=True)


def add_long_columns(rows, log):
	"""CTRL-110 track-fail (required) + the CTRL-114 literature line (absent on a pre-CTRL-114 build: '?')."""
	for m in RX_TRACK_FAIL.finditer(log):
		if m.group(1) in rows:
			rows[m.group(1)]["track_fail"] = int(m.group(2))
	if any("track_fail" not in r for r in rows.values()):
		print("CTRL93 GATE FAIL: the probe printed no track-fail (a pre-CTRL-110 build?)", file=sys.stderr)
		sys.exit(2)
	num = lambda x: None if x == "NaN" else float(x)  # noqa: E731
	for m in RX_LIT.finditer(log):
		if m.group(1) in rows:
			rows[m.group(1)].update(n_succ=int(m.group(2)), tilt=num(m.group(3)), tilt_succ=num(m.group(4)),
			                        pos_succ=num(m.group(5)))


def long(cell, seconds, out, trace_eps=None, trace_units=None, variant=None):
	from wnn.control_bench.scoring.rival_variant import RivalVariant
	variant = RivalVariant() if variant is None else variant
	data = BenchPaths.from_env().long_data
	tag = variant.tag() + C.err_ref_tag()
	fix = str(data / "fixtures" / f"{cell}{C.pos_sensor_tag()}{tag}_{seconds:g}s")
	write_fixture(cell, fix, LONG_REF, seconds=seconds, trace_eps=trace_eps, trace_units=trace_units, variant=variant)
	rows, log = run_probe(fix, out, "3", "CTRL93")
	save_traces(fix, out, trace_eps)
	add_long_columns(rows, log)
	# the row-A gate reads the Python scorer's mpcofA at the SAME integrator mode (absent for ai != off: gate n/a)
	gate = gate_row_a(str(data / f"mpcofA__{cell}{C.pos_sensor_tag()}{tag}__{seconds:g}.npz"), rows["A"], 4, "CTRL93")
	ry.dump(dict(cell=cell, seconds=seconds, rows=rows, gate=gate, alt_integral=variant.ai, variant=variant.tag(),
	             abi_wheel=int(__import__("ram_controller").ABI_VERSION)), out)
	b = rows["B"]
	print(f"[ctrl93] mpcofB    {cell:4s} {seconds:6.1f}s stable {b['stable']:.2f} err {b['err']:.3f} steady {b['steady']:.3f} "
	      f"fails {b['fails']}/{b['episodes']} track-fail {b['track_fail']}/{b['episodes']} | self-check ok | {gate}", flush=True)


def save_traces(fix, out, trace_eps):
	"""CTRL-119: the probe's traces of this run as one npz beside `out` (trace_<row>_u<unit> arrays); no-op unasked."""
	if not trace_eps:
		return
	tr = read_traces(fix)
	if not tr:
		print(f"CTRL119 GATE FAIL: a trace was asked but the probe wrote none in {fix}", file=sys.stderr)
		sys.exit(2)
	np.savez_compressed(out + ".trace.npz", **{f"trace_{r}_u{u}": v for (r, u), v in tr.items()})
	print(f"[trace] rows {sorted({r for r, _ in tr})} x {len({u for _, u in tr})} unit(s) -> {out}.trace.npz", flush=True)


def _long_opts(rest):
	"""--trace-eps a,b [--trace-units u,v] + the RivalVariant options -> (eps, units, variant)."""
	import argparse
	from wnn.control_bench.scoring.rival_variant import RivalVariant
	ap = argparse.ArgumentParser(prog="rowb long ... ")
	ap.add_argument("--trace-eps", default=None)
	ap.add_argument("--trace-units", default=None)
	RivalVariant.add_options(ap)
	o = ap.parse_args(rest)
	ints = lambda s: [int(x) for x in s.split(",")] if s else None  # noqa: E731
	return ints(o.trace_eps), ints(o.trace_units), RivalVariant.from_options(o)


def main(argv):
	if argv[:1] == ["cell"] and len(argv) == 3:
		panel(argv[1], argv[2])
	elif argv[:1] == ["long"] and len(argv) >= 4:
		long(argv[1], float(argv[2]), argv[3], *_long_opts(argv[4:]))
	else:
		sys.exit(__doc__)


if __name__ == "__main__":
	main(sys.argv[1:])
