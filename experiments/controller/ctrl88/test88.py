"""CTRL-88 PART 1, TEST — ONCE (docs/ctrl88_mpcof_tuning_prereg.md §1.5, D3 = all-in 10 s mocap per panel cell).

  test88.py run      every cell below, each at most once (a cell with a log is never re-scored)

Refuses unless logs/controller/ctrl88/frozen.json is COMMITTED and clean (§1.4) and names a winner. Per cell: the 35
TEST units fixture (fix88.write = THE row-B builder), then rival_probe_tests::ctrl88_test_once with
WNN_CTRL88_KNOBS from frozen.json -> test_<cell>.log (untuned + tuned rows A / B / C). Headline gate (`all`): the
untuned rows reproduce the cached all-in mocap rows (mpcofB 0.438 / 0.314 / 0.350 / 0, mpcofA cache), else exit 2.
"""
import json, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fix88
import grid88 as G

CELLS = ("all", "nom", "wear30", "mass25", "lag30", "lag10", "noise2", "wear25", "wear40", "mass35", "lag40", "noise3",
         "pay25", "pay50", "drop20")
FIXROOT = "/Volumes/20260401-WDBlack-SN850X-2TB/src/ctrl/88/test_fixtures"
CACHE = "/Users/lacg/wnn/logs/controller/ctrl83/data"
RX = re.compile(r"^\[(ctrl88-test-(?:untuned|tuned))\] (\{.*\})$")


def frozen_knobs():
	rel = "logs/controller/ctrl88/frozen.json"
	if not G.git("ls-files", rel) or G.git("status", "--porcelain", "--", rel):
		sys.exit("test88: frozen.json is not committed and clean — TEST refused (§1.4)")
	fz = json.load(open(G.FROZEN))
	if fz.get("winner") is None:
		sys.exit("test88: frozen.json names no winner (nothing beats shipped) — part 1 closed, no TEST scoring")
	return " ".join(repr(float(fz["winner"][k])) for k in G.KEYS)


def gate_all(rows):
	b = G.summary(rows[("ctrl88-test-untuned", "B")])
	a = G.summary(rows[("ctrl88-test-untuned", "A")])
	cb = json.load(open(os.path.join(CACHE, "mpcofB__all+pos-mocap-087307d6__10s.json")))
	ca = json.load(open(os.path.join(CACHE, "mpcofA__all+pos-mocap-087307d6__10s.json")))
	bad = [n for n, x, y, t in (("B err", b["err"], cb["err"], 6e-4), ("B steady", b["steady"], cb["steady"], 6e-4),
	                            ("A err", a["err"], ca["err"], 6e-4), ("A steady", a["steady"], ca["steady"], 6e-4))
	       if abs(x - y) > t] + [n for n, x, y in (("B fails", b["fails"], cb["fails"]), ("A fails", a["fails"], ca["fails"])) if x != y]
	if bad:
		print(f"test88 GATE FAIL: untuned rows do not reproduce the cached all-in mocap rows: {bad}", file=sys.stderr)
		sys.exit(2)


def run_cell(cell, knobs):
	log = os.path.join(G.OUT, f"test_{cell}.log")
	if os.path.exists(log):
		print(f"[test88] {cell}: already scored ({log}) — TEST is touched once, skipping", flush=True)
		return
	fx = os.path.join(FIXROOT, cell)
	fix88.write(cell, fx, None)
	env = {**os.environ, "PYO3_PYTHON": G.PY, "CARGO_TARGET_DIR": G.TARGET, "WNN_CTRL88_TEST_FIXTURE": fx,
	       "WNN_CTRL88_KNOBS": knobs, "RAYON_NUM_THREADS": os.environ.get("RAYON_NUM_THREADS", "6")}
	cmd = ["nice", "-n", "10", "cargo", "test", "--release", "-p", "ram_controller", "--lib", "--no-default-features",
	       "rival_probe_tests::ctrl88_test_once", "--", "--ignored", "--nocapture", "--test-threads", "1"]
	p = subprocess.run(cmd, cwd=G.ACC, env=env, capture_output=True, text=True)
	open(log + ".tmp", "w").write(f"# CTRL-88 TEST {cell} | commit {G.git('rev-parse', 'HEAD')} | knobs {knobs}\n" + p.stdout + p.stderr)
	if p.returncode != 0 or "[ctrl88-test] DONE" not in p.stdout:
		sys.exit(f"test88: {cell} cargo rc={p.returncode}; see {log}.tmp")
	rows = {(m.group(1), json.loads(m.group(2))["row"]): json.loads(m.group(2))
	        for m in map(RX.match, p.stdout.splitlines()) if m}
	if cell == "all":
		gate_all(rows)
	os.replace(log + ".tmp", log)
	for tag in ("ctrl88-test-untuned", "ctrl88-test-tuned"):
		for r in "BAC":
			s = G.summary(rows[(tag, r)])
			print(f"[test88] {cell:6s} {tag[12:]:7s} row {r}: stable {s['stable']:.2f} err {s['err']:.3f} steady {s['steady']:.3f} "
			      f"pos {s['pos']:.3f} fails {s['fails']}/{s['episodes']}", flush=True)


def main():
	if sys.argv[1:] != ["run"]:
		sys.exit(__doc__)
	fix88.require_mocap()
	knobs = frozen_knobs()
	for cell in CELLS:
		run_cell(cell, knobs)


if __name__ == "__main__":
	main()
