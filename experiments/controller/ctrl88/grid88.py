"""CTRL-88 PART 1, VAL (docs/ctrl88_mpcof_tuning_prereg.md §1.3-1.4). VAL numbers only — never reported.

  grid88.py run <val_fixture_dir>   cargo test rival_probe_tests::ctrl88_val_grid -> val_grid.log (+ select)
  grid88.py select                   parse val_grid.log, apply §1.3 mechanically -> val_grid.json, val_table.txt,
                                     frozen.json (the CANDIDATE; it is frozen by committing it, §1.4)

§1.3 (FROZEN 01/12, C2/C3 kept): metric = VAL row-B err (mean over the 20 units); constraints vs the shipped row B on
the same fixture: C1 fails <= shipped, C2 steady <= shipped + 0.010 deg, C3 pos <= shipped + 0.005 m; winner = lowest err
among passers, strictly below shipped err, else "nothing beats shipped". Ties (err within 0.005 deg of the minimum):
lower steady, then fewer knobs changed, then smaller sum |log2(knob/shipped)|, then lower pos. Edge rule: a winner on
T_d 0.05 / q_att 400 / q_rate 0.125 / l 0.05 is frozen as found and flagged. Rows A and C: diagnostics, never select.
"""
import hashlib, json, math, os, re, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))   # experiments/controller/ctrl88 -> the repo
ACC = os.path.join(REPO, "src", "wnn", "ram", "strategies", "accelerator")
PY = "/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python"
TARGET = "/Volumes/20260401-WDBlack-SN850X-2TB/cargo-target-ctrl88"
OUT = "/Users/lacg/wnn/logs/controller/ctrl88"   # its outputs stay in the story OUTPUT dir (WNN-7)
LOG, JSON, TABLE, FROZEN = (os.path.join(OUT, n) for n in ("val_grid.log", "val_grid.json", "val_table.txt", "frozen.json"))
SHIPPED = dict(td=0.20, q_att=100.0, q_rate=0.5, l=0.02)
KEYS = ("td", "q_att", "q_rate", "l")
EDGE = dict(td=0.05, q_att=400.0, q_rate=0.125, l=0.05)  # the declared (aggressive-side) edges, §1.3
GRID = dict(td=(0.05, 0.10, 0.15, 0.20, 0.25), q_att=(50.0, 100.0, 200.0, 400.0), q_rate=(0.125, 0.25, 0.5, 1.0), l=(0.02, 0.05))
VAL_UNITS = list(range(1761778187, 1761778207))
TIE_ERR, C2_STEADY, C3_POS = 0.005, 0.010, 0.005
RX = re.compile(r"^\[ctrl88-val\] (\{.*\})$")


def git(*a):
	return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True).stdout.strip()


def run(fixture):
	if subprocess.run(["pgrep", "-f", "MacOS/Python -u -m wnn.control.phased_g[a]"], capture_output=True).stdout.strip():
		sys.exit("grid88: a controller GA run is flying — not starting (one controller job at a time)")
	env = {**os.environ, "PYO3_PYTHON": PY, "CARGO_TARGET_DIR": TARGET, "WNN_CTRL88_VAL_FIXTURE": fixture,
	       "RAYON_NUM_THREADS": os.environ.get("RAYON_NUM_THREADS", "6")}
	cmd = ["nice", "-n", "10", "cargo", "test", "--release", "-p", "ram_controller", "--lib", "--no-default-features",
	       "rival_probe_tests::ctrl88_val_grid", "--", "--ignored", "--nocapture", "--test-threads", "1"]
	t0 = time.time()
	with open(LOG, "w") as f:
		f.write(f"# CTRL-88 VAL grid | commit {git('rev-parse', 'HEAD')} | fixture {fixture} | "
		        f"RAYON {env['RAYON_NUM_THREADS']} | started {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
		f.flush()
		p = subprocess.run(cmd, cwd=ACC, env=env, stdout=f, stderr=subprocess.STDOUT)
	print(f"[grid88] cargo rc={p.returncode} wall {time.time() - t0:.0f}s -> {LOG}", flush=True)
	if p.returncode != 0:
		sys.exit(2)


def load():
	txt = open(LOG).read()
	if "[self-check]" not in txt or "[ctrl88-gate]" not in txt or "[ctrl88-val] DONE 160" not in txt:
		sys.exit("grid88: the log lacks the self-check, the shipped-point gate or the DONE line")
	rows = {}
	for line in txt.splitlines():
		m = RX.match(line)
		if not m:
			continue
		d = json.loads(m.group(1))
		if d["units"] != VAL_UNITS:
			sys.exit("grid88: a row was not flown on the 20 pre-registered VAL units")
		k = tuple(float(d[x]) for x in KEYS)
		rows[(k, d["row"])] = d
	configs = sorted({k for k, _ in rows})
	want = sorted((a, b, c, e) for a in GRID["td"] for b in GRID["q_att"] for c in GRID["q_rate"] for e in GRID["l"])
	if configs != want or len(rows) != 3 * 160:
		sys.exit(f"grid88: {len(configs)} configurations / {len(rows)} rows, expected the 160-configuration grid x 3 rows")
	return rows, configs


def summary(d):
	n = lambda k: sum(d[k]) / len(d[k])
	fails = int(round(sum(d["fails"])))
	eps = 100 * len(d["units"])
	return dict(stable=math.floor(10000 * (1 - fails / eps) + 1e-9) / 100, err=n("err"), steady=n("steady"),
	            pos=n("pos"), fails=fails, episodes=eps, hold_rpy=[n("hold_roll"), n("hold_pitch"), n("hold_yaw")])


def knob_dist(k):
	ch = sum(1 for x, s in zip(k, (SHIPPED[x] for x in KEYS)) if x != s)
	return ch, sum(abs(math.log2(x / SHIPPED[n])) for x, n in zip(k, KEYS))


def select(rows, configs):
	ship = tuple(SHIPPED[x] for x in KEYS)
	S = {k: summary(rows[(k, "B")]) for k in configs}
	s0 = S[ship]
	passing = [k for k in configs if S[k]["fails"] <= s0["fails"] and S[k]["steady"] <= s0["steady"] + C2_STEADY
	           and S[k]["pos"] <= s0["pos"] + C3_POS]
	best = min((S[k]["err"] for k in passing), default=None)
	if best is None or best >= s0["err"]:
		return None, S, passing, []
	tied = [k for k in passing if S[k]["err"] <= best + TIE_ERR]
	tied.sort(key=lambda k: (S[k]["steady"], *knob_dist(k), S[k]["pos"]))
	return tied[0], S, passing, tied


def paired(rows, k, ship, row, key):
	a, b = rows[(k, row)][key], rows[(ship, row)][key]
	return sum(x < y for x, y in zip(a, b)), sum(x > y for x, y in zip(a, b))


def fmt(k):
	return f"T_d {k[0]:.2f} q_att {k[1]:>5g} q_rate {k[2]:>5g} l {k[3]:.2f}"


def write_outputs(rows, configs, win, S, passing, tied):
	ship = tuple(SHIPPED[x] for x in KEYS)
	SC = {k: summary(rows[(k, "C")]) for k in configs}
	SA = {k: summary(rows[(k, "A")]) for k in configs}
	out = dict(prereg="docs/ctrl88_mpcof_tuning_prereg.md", vocabulary="VAL (tuning) — never reported",
	           val_units=[VAL_UNITS[0], VAL_UNITS[-1]], configs=[dict(zip(KEYS, k), B=S[k], C=SC[k], A=SA[k],
	           passes=(k in passing)) for k in configs])
	blob = json.dumps(out, indent=1, sort_keys=True)
	open(JSON, "w").write(blob)
	h = hashlib.sha256(blob.encode()).hexdigest()
	L = ["CTRL-88 VAL grid — VAL numbers (tuning-grade, NEVER reported): 20 VAL units 1761778187..1761778206 x 100 eps,",
	     "all-in 10 s + pos sensor mocap, cell `all`. Row B (est-fed + bias comp) SELECTS; rows C / A are diagnostics.",
	     f"Constraints vs shipped row B: C1 fails <=, C2 steady <= +{C2_STEADY}°, C3 pos <= +{C3_POS} m. Passing: {len(passing)}/160.", ""]
	hdr = f"{'configuration':44s} | pass | B stable | B err ° | B steady ° | B pos m | B fails | B hold r/p/y °       | C err ° | C steady ° | A err ° | A steady °"
	L += [hdr, "-" * len(hdr)]
	order = sorted(configs, key=lambda k: S[k]["err"])
	for k in order:
		b, c, a = S[k], SC[k], SA[k]
		tag = " <- SHIPPED" if k == ship else (" <- WINNER" if k == win else "")
		L.append(f"{fmt(k):44s} | {'yes' if k in passing else 'no ':3s}  | {b['stable']:8.2f} | {b['err']:7.4f} | {b['steady']:10.4f} | "
		         f"{b['pos']:7.4f} | {b['fails']:4d}/{b['episodes']} | {b['hold_rpy'][0]:.3f}/{b['hold_rpy'][1]:.3f}/{b['hold_rpy'][2]:.3f} | "
		         f"{c['err']:7.4f} | {c['steady']:10.4f} | {a['err']:7.4f} | {a['steady']:10.4f}{tag}")
	L.append("")
	if win is None:
		L.append("VERDICT: NOTHING BEATS SHIPPED on VAL under §1.3 — part 1 closes, no TEST scoring, untuned rows stay the comparator.")
	else:
		edges = [n for n, x in zip(KEYS, win) if x == EDGE[n]]
		bound = [n for n, x in zip(KEYS, win) if x in (GRID[n][0], GRID[n][-1])]
		eb, ew = paired(rows, win, ship, "B", "err")
		sb, sw = paired(rows, win, ship, "B", "steady")
		L += [f"WINNER: {fmt(win)}",
		      f"  VAL row B winner : stable {S[win]['stable']:.2f} err {S[win]['err']:.4f} steady {S[win]['steady']:.4f} pos {S[win]['pos']:.4f} fails {S[win]['fails']}/{S[win]['episodes']}",
		      f"  VAL row B shipped: stable {S[ship]['stable']:.2f} err {S[ship]['err']:.4f} steady {S[ship]['steady']:.4f} pos {S[ship]['pos']:.4f} fails {S[ship]['fails']}/{S[ship]['episodes']}",
		      f"  per unit (20): err better/worse {eb}/{ew}, steady better/worse {sb}/{sw}",
		      f"  tied within {TIE_ERR}° err: {len(tied)} configuration(s): " + "; ".join(fmt(k) for k in tied),
		      f"  declared edge (§1.3 edge rule, not extended): {edges or 'none'}; on any grid boundary: {bound or 'none'}",
		      f"  VAL row A (diagnostic) winner {SA[win]['err']:.4f}/{SA[win]['steady']:.4f} vs shipped {SA[ship]['err']:.4f}/{SA[ship]['steady']:.4f}; "
		      f"row C winner {SC[win]['err']:.4f}/{SC[win]['steady']:.4f} vs shipped {SC[ship]['err']:.4f}/{SC[ship]['steady']:.4f}",
		      "  optimism: max over 160 configurations on 20 units — the TEST read is the only number that leaves the lab."]
	L.append(f"val_grid.json sha256 {h}")
	open(TABLE, "w").write("\n".join(L) + "\n")
	fz = dict(prereg="docs/ctrl88_mpcof_tuning_prereg.md", prereg_freeze_commit="b08965d8",
	          rust_commit=open(LOG).readline().split("commit ")[1].split(" ")[0],
	          val_units=[VAL_UNITS[0], VAL_UNITS[-1]], val_base_seed=31337088, val_grid_json_sha256=h,
	          shipped=SHIPPED, winner=(dict(zip(KEYS, win)) if win else None),
	          verdict=("winner" if win else "nothing beats shipped"),
	          winner_val_row_b=(S[win] if win else None), shipped_val_row_b=S[ship],
	          edge=([n for n, x in zip(KEYS, win) if x == EDGE[n]] if win else []),
	          kappa=(win[0] / 0.20 if win else 1.0))
	open(FROZEN, "w").write(json.dumps(fz, indent=1) + "\n")
	print("\n".join(L[-9:]), flush=True)


def main():
	if len(sys.argv) >= 2 and sys.argv[1] == "run":
		run(sys.argv[2])
	elif len(sys.argv) < 2 or sys.argv[1] != "select":
		sys.exit(__doc__)
	rows, configs = load()
	win, S, passing, tied = select(rows, configs)
	write_outputs(rows, configs, win, S, passing, tied)


if __name__ == "__main__":
	main()
