"""CTRL-152 F2 (docs/ctrl152_stiff_teacher_prereg.md §6): MPCOF + pi retuned at the stiff teacher's omega 2 by the CTRL-88
protocol, VAL only. VAL numbers are tuning numbers: never reported.

  f2.py fixture <out_dir>   the 20 CTRL-88 VAL units (fix88.checked_val_units: same derivation and disjointness checks),
                            cell `all`, 10 s, mocap, through THE row-B builder (rowb.write_fixture) with the variant
                            pi + teacher_pos_omega 2, read on its OWN law (ALLIN_ERR_REF=own -> pos_omega_n 2)
  f2.py run <fixture_dir>   cargo rival_probe_tests::ctrl152_val_grid -> <out>/val_grid.log (then select)
  f2.py select              §1.3 of CTRL-88 applied mechanically (grid88.select), the "shipped" point = the CTRL-88 TUNED
                            knobs carried (F1) -> <out>/val_grid.yaml, val_table.txt, frozen.yaml (the F2 knobs)

Outputs: logs/controller/ctrl152/ (the shared controller logs root). Every file is YAML (the probe's JSON-shaped
lines are read with the YAML loader). The selection rule is grid88's own code (imported, never copied).
"""
import importlib.util
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
ACC = os.path.join(REPO, "src", "wnn", "ram", "strategies", "accelerator")
B88 = dict(td=0.25, q_att=100.0, q_rate=0.125, l=0.02)   # CTRL-88 TUNED (logs/controller/ctrl88/frozen.json winner)
TAG = "ctrl152-val"
RX = re.compile(r"^\[" + TAG + r"\] (\{.*\})$")


def _module(name, path):
	spec = importlib.util.spec_from_file_location(name, path)
	m = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(m)
	return m


def grid88():
	g = _module("grid88", os.path.join(HERE, "..", "ctrl88", "grid88.py"))
	g.SHIPPED = dict(B88)   # the grid's comparison point at omega 2 = the carried CTRL-88 knobs (F1)
	return g


def out_dir():
	from wnn.control_bench.paths import BenchPaths
	d = str(BenchPaths.from_env().logs / "ctrl152")
	os.makedirs(d, exist_ok=True)
	return d


def fixture(out):
	if os.path.exists(out) and os.listdir(out):
		sys.exit(f"f2: {out} is not empty — refusing to mix fixtures")
	os.environ.setdefault("ALLIN_POS_SENSOR", "mocap")
	os.environ["ALLIN_ERR_REF"] = "own"   # select on the rival's own law (omega 2), as the arm's option B does
	fix88 = _module("fix88", os.path.join(HERE, "..", "ctrl88", "fix88.py"))
	units = fix88.checked_val_units()
	from wnn.control_bench.scoring import rowb as RL
	from wnn.control_bench.scoring.rival_variant import RivalVariant
	RL.write_fixture("all", out, RL.LONG_REF, seconds=fix88.SECONDS, units=units, variant=RivalVariant(ai="pi", tpo=2.0))
	print(f"[f2] VAL fixture: {len(units)} units {units[0]}..{units[-1]}, pi + omega 2 (own-law reference) -> {out}", flush=True)


def run(fix):
	from wnn.control_bench.paths import BenchPaths
	P = BenchPaths.from_env()
	log = os.path.join(out_dir(), "val_grid.log")
	env = {**os.environ, "PYO3_PYTHON": P.python, "WNN_CTRL152_VAL_FIXTURE": fix,
	       "RAYON_NUM_THREADS": os.environ.get("RAYON_NUM_THREADS", "2")}
	cmd = ["nice", "-n", "15", "cargo", "test", "--release", "-p", "ram_controller", "--lib", "--no-default-features",
	       "rival_probe_tests::ctrl152_val_grid", "--", "--ignored", "--nocapture", "--test-threads", "1"]
	head = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
	with open(log, "w") as f:
		f.write(f"# CTRL-152 F2 VAL grid | commit {head} | fixture {fix} | RAYON {env['RAYON_NUM_THREADS']} | started "
		        f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
		f.flush()
		p = subprocess.run(cmd, cwd=ACC, env=env, stdout=f, stderr=subprocess.STDOUT)
	print(f"[f2] cargo rc={p.returncode} -> {log}", flush=True)
	if p.returncode != 0:
		sys.exit(2)


def load(g):
	from wnn.io import research_yaml as ry
	txt = open(os.path.join(out_dir(), "val_grid.log")).read()
	if "[ctrl88-gate]" not in txt or f"[{TAG}] DONE 160" not in txt:
		sys.exit("f2: the log lacks the override-identity gate or the DONE line")
	rows = {}
	for line in txt.splitlines():
		m = RX.match(line)
		if m:
			d = ry.loads(m.group(1))
			if d["units"] != g.VAL_UNITS:
				sys.exit("f2: a row was not flown on the 20 pre-registered VAL units")
			rows[(tuple(float(d[x]) for x in g.KEYS), d["row"])] = d
	configs = sorted({k for k, _ in rows})
	if len(configs) != 160 or len(rows) != 480:
		sys.exit(f"f2: {len(configs)} configurations / {len(rows)} rows, expected 160 x 3")
	return rows, configs


def select():
	from wnn.io import research_yaml as ry
	g = grid88()
	rows, configs = load(g)
	win, S, passing, tied = g.select(rows, configs)
	ship = tuple(g.SHIPPED[x] for x in g.KEYS)
	d = out_dir()
	ry.dump(dict(prereg="docs/ctrl152_stiff_teacher_prereg.md", vocabulary="VAL (tuning) — never reported",
	             variant="pi + teacher_pos_omega 2, own-law reference", configs=[dict(zip(g.KEYS, k), B=S[k], passes=(k in passing))
	             for k in configs]), os.path.join(d, "val_grid.yaml"))
	lines = [f"CTRL-152 F2 VAL grid (tuning-grade, NEVER reported): {len(passing)}/160 pass C1-C3 vs the carried B88 knobs at omega 2"]
	for k in sorted(configs, key=lambda k: S[k]["err"])[:20]:
		tag = " <- B88 CARRIED (F1)" if k == ship else (" <- WINNER" if k == win else "")
		b = S[k]
		lines.append(f"{g.fmt(k):44s} | {'yes' if k in passing else 'no ':3s} | err {b['err']:.4f} steady {b['steady']:.4f} "
		             f"pos {b['pos']:.4f} fails {b['fails']}/{b['episodes']}{tag}")
	lines.append("VERDICT: " + (f"WINNER {g.fmt(win)} (tied within 0.005 deg: {len(tied)})" if win else
	                            "NOTHING BEATS THE CARRIED B88 KNOBS — F2 = F1"))
	open(os.path.join(d, "val_table.txt"), "w").write("\n".join(lines) + "\n")
	ry.dump(dict(prereg="docs/ctrl152_stiff_teacher_prereg.md", carried=dict(B88), winner=(dict(zip(g.KEYS, win)) if win else None),
	             knobs=":".join(f"{x:g}" for x in (win or ship)), winner_val_row_b=(S[win] if win else None),
	             carried_val_row_b=S[ship]), os.path.join(d, "frozen.yaml"))
	print("\n".join(lines[-1:]), flush=True)


def main():
	cmd = sys.argv[1] if len(sys.argv) > 1 else ""
	if cmd == "fixture" and len(sys.argv) == 3:
		fixture(sys.argv[2])
	elif cmd == "run" and len(sys.argv) == 3:
		run(sys.argv[2])
		select()
	elif cmd == "select":
		select()
	else:
		sys.exit(__doc__)


if __name__ == "__main__":
	main()
