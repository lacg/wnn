"""CTRL-93 row B (eq-info MPCOF = THE comparator) at a long horizon. REPORT-ONLY.

  rowb_long.py <cell> <seconds> <out.json>

ctrl83/rowb.py with ONE change: the fixture is written from the cell's config with steps_per_episode =
seconds / dt (the probe reads `steps` from the fixture; nothing in Rust is edited). 100 episodes per unit (the
probe test asserts it) — the same episodes long_score.py flies (floored cell: cells.floor_args on the pool).
Gates: the probe's self_check (this build == the installed wheel on unit 1 of THIS fixture); probe row A ==
long_score.py's mpcofA at the same (cell, seconds) when that cache exists.
"""
import dataclasses as dc, json, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
# This checkout's ctrl83 (cells / rowb — rowb.ACC is repo-relative, so the probe is built from
# THIS checkout's Rust), like long_score.py.
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ctrl83"))
sys.path.insert(0, "/Users/lacg/wnn/scripts")
import numpy as np
import cells as C
import rowb as R


RX_TRACK_FAIL = re.compile(r"\[rescore\] row (\w) NEW\(f32\): .*? fails \d+/\d+ track-fail (\d+)/\d+")
RX_LIT = re.compile(r"\[rescore-lit\] row (\w) n_succ (\d+) tilt (\S+) tilt_succ (\S+) pos_succ (\S+)")


def write_fixture(cell, seconds, out_dir, units=None):
	"""units=None: the run's 35 TEST units (row B). CTRL-88 passes its VAL units (same builder, only the list differs)."""
	import ctrl_indi_val_fixture as F
	from score_cell import load_run
	from wnn.control._accel import score_classical_baseline
	_, _, a, ec0 = load_run("l2bnm_s1")
	ec = C.with_pos_sensor(C.apply(cell, ec0))  # CTRL-100: the sensor comes ONLY from ALLIN_POS_SENSOR (unset = the truth)
	ec = dc.replace(ec, steps_per_episode=int(round(seconds / float(ec.dt))))
	fl = C.floor_of(cell)
	n = int(a.test_episodes)
	os.makedirs(out_dir, exist_ok=True)
	for i, unit in enumerate(int(u) for u in (a.test_seeds if units is None else units)):
		if fl is None:
			f = F._with_defaults(F._fields(a, ec, unit), score_classical_baseline)
		else:
			a.test_episodes = C.FLOOR_POOL
			try:
				f = F._with_defaults(F._fields(a, ec, unit), score_classical_baseline)
			finally:
				a.test_episodes = n
			f, _ = C.floor_args(f, "rival", fl, n)
		if int(f["steps"]) != ec.steps_per_episode:
			sys.exit(f"CTRL93 GATE FAIL: fixture steps {f['steps']} != {ec.steps_per_episode}")
		lines = [F._line("unit_seed", unit)] + [F._line(k, v) for k, v in f.items()]
		if i == 0:
			call = {k: v for k, v in f.items() if k not in ("init_qs", "init_omegas", "steps", "stable_deg")}
			r = score_classical_baseline(F.MPCOF, f["init_qs"], f["init_omegas"], f["steps"], f["stable_deg"], **call)
			lines.append(F._line("expect_est_row", [r[0], r[1], r[2], r[4]]))
		open(os.path.join(out_dir, f"unit_{unit}.txt"), "w").write("\n".join(lines) + "\n")


def main():
	cell, seconds, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
	fix = os.path.join(HERE, "data", "fixtures", f"{cell}{C.pos_sensor_tag()}_{seconds:g}s")
	write_fixture(cell, seconds, fix)
	env = {**os.environ, "PYO3_PYTHON": R.PY, "WNN_RIVAL_RESCORE_FIXTURE": fix,
	       "RAYON_NUM_THREADS": os.environ.get("RAYON_NUM_THREADS", "3")}
	cmd = ["nice", "-n", "15", "cargo", "test", "--release", "-p", "ram_controller", "--lib", "--no-default-features",
	       R.TEST, "--", "--ignored", "--nocapture", "--test-threads", "1"]
	p = subprocess.run(cmd, cwd=R.ACC, env=env, capture_output=True, text=True)
	log = p.stdout + p.stderr
	open(out + ".log", "w").write(log)
	if p.returncode != 0 or "[self-check]" not in log:
		print(f"CTRL93 GATE FAIL: row B cargo probe failed (rc {p.returncode}); see {out}.log", file=sys.stderr)
		sys.exit(2)
	rows = {m.group(1): dict(stable=float(m.group(2)), err=float(m.group(3)), steady=float(m.group(4)),
	                         pos=float(m.group(5)), fails=int(m.group(6)), episodes=int(m.group(7))) for m in R.RX.finditer(log)}
	# CTRL-110: the probe prints the uniform track-fail verdict after `fails a/b` (rival_probe_tests.rs).
	for m in RX_TRACK_FAIL.finditer(log):
		if m.group(1) in rows:
			rows[m.group(1)]["track_fail"] = int(m.group(2))
	if any("track_fail" not in r for r in rows.values()):
		print("CTRL93 GATE FAIL: the probe printed no track-fail (a pre-CTRL-110 build?)", file=sys.stderr)
		sys.exit(2)
	# CTRL-114: the literature block line (rival_probe_tests.rs '[rescore-lit]'); absent on a pre-CTRL-114 build ("?").
	for m in RX_LIT.finditer(log):
		if m.group(1) in rows:
			ns = int(m.group(2))
			num = lambda x: None if x == "NaN" else float(x)  # noqa: E731
			rows[m.group(1)].update(n_succ=ns, tilt=num(m.group(3)), tilt_succ=num(m.group(4)), pos_succ=num(m.group(5)))
	if sorted(rows) != ["A", "B", "C"]:
		print(f"CTRL93 GATE FAIL: expected rows A/B/C, got {sorted(rows)}", file=sys.stderr)
		sys.exit(2)
	a_npz = os.path.join(HERE, "data", f"mpcofA__{cell}{C.pos_sensor_tag()}__{seconds:g}.npz")
	gate = "row-A gate n/a (no mpcofA cache yet)"
	if os.path.exists(a_npz):
		U = np.load(a_npz)["units"]
		if abs(U[:, 2].mean() - rows["A"]["err"]) > 0.0006 or int(U[:, 4].sum()) != rows["A"]["fails"]:
			print(f"CTRL93 GATE FAIL: probe row A {rows['A']} != long_score mpcofA err {U[:, 2].mean():.4f} fails {int(U[:, 4].sum())}",
			      file=sys.stderr)
			sys.exit(2)
		gate = "row-A gate ok"
	json.dump(dict(cell=cell, seconds=seconds, rows=rows, gate=gate,
	               abi_wheel=int(__import__("ram_controller").ABI_VERSION)), open(out, "w"), indent=1)
	b = rows["B"]
	print(f"[ctrl93] mpcofB    {cell:4s} {seconds:6.1f}s stable {b['stable']:.2f} err {b['err']:.3f} steady {b['steady']:.3f} "
	      f"fails {b['fails']}/{b['episodes']} track-fail {b['track_fail']}/{b['episodes']} | self-check ok | {gate}", flush=True)


if __name__ == "__main__":
	main()
