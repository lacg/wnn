"""CTRL-93 long-flight probe: the table (docs/ctrl93_long_flight_probe.txt). REPORT-ONLY, reads caches only.

  report.py [--out docs/ctrl93_long_flight_probe.txt]

Per (cell, horizon H): stable % / fails, err (episode mean) / steady (last 20 %), err over the first 10 s
(= the 10 s run, prefix-stable) and the last 10 s (exact differencing (H*E_H - (H-10)*E_(H-10))/10 on per-unit
means), divergences (|omega| > 50 rad/s or NaN): WNN exact; classical rivals = 3500 - episodes that reached
0.8 x (H/0.8) = H in the H/0.8 run; row B (cargo probe) has no divergence output -> "<=fails".
2 s column = ctrl83/data caches (same 35 units x 100 episodes, same cells).
"""
import json, os, sys
import numpy as np
from wnn.control_bench.paths import BenchPaths
D = str(BenchPaths.from_env().long_data)
D83 = str(BenchPaths.from_env().logs / "ctrl83" / "data")
WNN = ("l2bnm_s1", "l2bnm_s2", "l2bnm_s3")
ROWS = (("mpcofB", "MPCOF eq-info (row B)"), ("WNN", "WNN l2bnm s1|s2|s3 mu"), ("mpcofA", "MPCOF est-fed (A)"),
        ("pid", "PID firmware"), ("lqi", "LQI"))
DIV_H = {60: 75, 120: 150}


def npz(k, cell, sec):
	p = os.path.join(D, f"{k}__{cell}__{sec:g}.npz")
	return np.load(p)["units"] if os.path.exists(p) else None


def rowb(cell, sec):
	p = os.path.join(D, f"mpcofB__{cell}__{sec:g}.json")
	return json.load(open(p))["rows"]["B"] if os.path.exists(p) else None


def metrics(k, cell, H):
	"""dict stable, fails, err, steady, f10, l10, div (None when a cache is missing)."""
	if k == "mpcofB":
		r, r10, rh = rowb(cell, H), rowb(cell, 10), rowb(cell, H - 10)
		if r is None:
			return None
		out = dict(stable=r["stable"], fails=r["fails"], err=r["err"], steady=r["steady"], div=f"<={r['fails']}")
		out["f10"] = r10["err"] if r10 else None
		out["l10"] = (H * r["err"] - (H - 10) * rh["err"]) / 10 if rh else None
		return out
	U, U10, Uh = npz(k, cell, H), npz(k, cell, 10), npz(k, cell, H - 10)
	if U is None:
		return None
	out = dict(stable=100 * U[:, 1].mean(), fails=int(U[:, 4].sum()), err=U[:, 2].mean(), steady=U[:, 3].mean())
	out["f10"] = U10[:, 2].mean() if U10 is not None else None
	out["l10"] = ((H * U[:, 2] - (H - 10) * Uh[:, 2]) / 10).mean() if Uh is not None else None
	if k in WNN:
		out["div"] = int(U[:, 5].sum())
	else:
		Ud = npz(k, cell, DIV_H[H])
		out["div"] = None if Ud is None else int(round(len(Ud) * 100 - Ud[:, 6].sum()))
	return out


def two_sec(k, cell):
	if k == "mpcofB":
		p = os.path.join(D83, f"mpcofB__{cell}.json")
		if not os.path.exists(p):
			return None
		r = json.load(open(p))["rows"]["B"]
		return dict(stable=r["stable"], fails=r["fails"], err=r["err"], steady=r["steady"])
	p = os.path.join(D83, f"{k}__{cell}.npz")
	if not os.path.exists(p):
		return None
	U = np.load(p)["units"]
	return dict(stable=100 * U[:, 1].mean(), fails=int(U[:, 7].sum()), err=U[:, 2].mean(), steady=U[:, 3].mean())


def fmt(v, f):
	return "-" if v is None else (v if isinstance(v, str) else format(v, f))


def cell_str(ms, key, f):
	"""One table cell: a rival's value, or the WNN 's1|s2|s3 mu'."""
	if isinstance(ms, list):
		vals = [None if m is None else m.get(key) for m in ms]
		if any(v is None for v in vals):
			return "|".join(fmt(v, f) for v in vals)
		return "|".join(fmt(v, f) for v in vals) + " " + fmt(float(np.mean(vals)), ".1f" if f == "d" else f)
	return "-" if ms is None else fmt(ms.get(key), f)


COLS = (("stable %", "stable", ".2f"), ("fails", "fails", "d"), ("err °", "err", ".3f"), ("steady °", "steady", ".3f"),
        ("err 0-10s °", "f10", ".3f"), ("err last10s °", "l10", ".3f"), ("div", "div", "d"))
COLS2 = COLS[:4]


def table(title, get, cols):
	rows = []
	for k, label in ROWS:
		ms = [get(w) for w in WNN] if k == "WNN" else get(k)
		rows.append([label] + [cell_str(ms, c[1], c[2]) for c in cols])
	head = ["controller"] + [c[0] for c in cols]
	w = [max(len(r[i]) for r in rows + [head]) for i in range(len(head))]
	line = lambda r: "| " + " | ".join(x.ljust(w[i]) if i == 0 else x.rjust(w[i]) for i, x in enumerate(r)) + " |"
	sep = "|" + "|".join("-" * (x + 2) for x in w) + "|"
	return "\n".join([title, line(head), sep] + [line(r) for r in rows])


HEADER = """CTRL-93 long-flight probe (28/11/2026, ABI 70) — REPORT-ONLY, scoring only, no training, no selection.
Question: are the 2 s winners also good 60-120 s fliers vs the rivals?

TASK over a long episode: identical to the 2 s task, just longer. ICs: tilt <= 5 deg, yaw <= 5 deg, body rate
<= 0.5 rad/s, xy offset U(+-0.5) m and altitude U(+-0.3) m at rest; then HOLD the origin hover (target alt 0,
yaw ref 0, G5 tilt reference) for the rest of the episode. NO setpoint schedule, no steps, no waypoints: after the
first few seconds it is pure station-keeping under sensor noise, gyro-bias random walk (sigma 3.9e-5 rad/s/sqrt s,
unbounded), motor wear, mass spread, rotor drag (+ the `all` cell's lag/inertia/latency draws, per episode).
Episode length = EpisodeConfig.steps_per_episode (WNN + rivals) / the fixture's `steps` (row B); no Rust change.

COUNTS: 35 TEST units x 100 episodes = 3500 episodes per controller per (cell, horizon) — the run's own TEST
count, kept (not 10/unit) so the floored `all` cell (cells.floor_args) and the row-B probe (asserts 100/unit) fly
the identical episodes; cost was affordable (WNN scorer is 1 core/genome, ~4.5 s per simulated second).
`all` = Amendment 5 (loss-only wear, T/W >= 1.44 floor + pool resampling), unchanged.

METRICS (same definitions as 2 s): stable = episode-mean err <= 5 deg and not diverged; err = episode mean;
steady = last 20 % (12 s at 60 s, 24 s at 120 s). err 0-10 s = the 10 s run; err last 10 s =
(H*E_H - (H-10)*E_(H-10))/10 — EXACT because rollouts are prefix-stable (gate: steady(10 s) ==
(10*E10 - 8*E8)/2 to 1e-14 deg on WNN, MPCOF, PID, data/gate_*). div = |omega| > 50 rad/s or NaN (episode
aborts): WNN exact (episode-tail sentinel); rivals = 3500 - episodes reaching H in an H/0.8 run; row B has no
divergence output (<= fails). Gates passed: G1, G2 plant identity, G5 floor, 2 s reproduction of ctrl83 caches,
row-B self-check + row-A == mpcofA at every (cell, horizon).

CAVEATS: (1) WNN thermometer thresholds fitted on the NOMINAL 2 s config and frozen (as the stress cells do).
(2) Long-horizon stable/err are NOT comparable to 2 s numbers: the start transient is diluted (PID 91 -> 100 %).
Compare controllers within a horizon. (3) The late-episode growth is YAW heading drift for every controller
(unobservable heading under the unbounded gyro-bias walk; row B hold roll/pitch/yaw at 120 s nom = 0.09/0.08/
1.97 deg): a common floor, not a controller property. (4) Row B values are parsed at 0.001 deg; the last-10 s
differencing multiplies that rounding by H/10 (<= +-0.006 deg).
"""


def main():
	out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
	blocks = []
	for cell, cname in (("nom", "IN RANGE (TEST preset, 35 CF2.1 units)"), ("all", "GOLDEN CELL `all` (Amendment 5, T/W >= 1.44)")):
		blocks.append(table(f"{cname} — 2 s reference (ctrl83 caches)", lambda k: two_sec(k, cell), COLS2))
		for H in (60, 120):
			blocks.append(table(f"{cname} — {H} s episodes", lambda k: metrics(k, cell, H), COLS))
	txt = HEADER + "\n" + "\n\n".join(blocks)
	print(txt)
	if out:
		open(out, "w").write(txt + "\n")


if __name__ == "__main__":
	main()
