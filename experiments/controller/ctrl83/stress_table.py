"""CTRL-83/87 stress readout in the standard orientation (Luiz 28/11): per cell, ONE row per controller —
MPCOF eq-info (row B) on top, then every WNN arm (seeds s1|s2|s3.. + mean μ / total Σ), then the rivals (MPCOF
est-fed, PID firmware, LQI; deterministic, one value).

Columns (Amendment 5, Luiz 28/11): stable % (PRECISION: no divergence AND episode-mean err <= 5 deg) | crash-free %
| err | steady | fails | crashes. crash = divergence (|omega| > 50 rad/s or NaN) OR max tilt > 60 deg; the scorers
expose neither a per-episode max tilt nor (rivals, row B) a per-episode divergence flag, so the two crash columns
print n/a until that Rust export lands (prereg Amendment 5 lists what it needs).

Default (prereg Amendments 2+3, Luiz 28/11): ONLY the joint-OOD cell `all` (Zhang rule since Amdt 3; the
Amendment-2 cell is `all_v1`, --diagnostic) — THE robustness number — plus the
in-range TEST row `nom` for reference. The one-factor cells are diagnostic-only: --diagnostic prints them too.

  stress_table.py [--diagnostic] [--legacy] [arm=prefix ...]
Default arms (CTRL-91b, Luiz 28/11: base reverted to l2bnm): the base l2bnm + its levers l2bnmi / l2bnmr.
--legacy appends the retired rows (l2b, l2bnmw, l2bnmwz). Rows per cell: MPCOF eq-info (row B, THE comparator) on
top, the WNN arms, then MPCOF est-fed (row A), PID firmware, LQI.
"""
import numpy as np, os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)   # its sibling report.py (story-local)
import report as R
from wnn.control_bench.paths import BenchPaths
D = str(BenchPaths.from_env().logs / "ctrl83" / "data")
ARGS = [a for a in sys.argv[1:] if a not in ("--diagnostic", "--legacy")]
DIAG = "--diagnostic" in sys.argv[1:]
LEGACY = "--legacy" in sys.argv[1:]
W = [a.split("=") for a in ARGS] or [("WNN l2bnm (base)", "l2bnm"), ("WNN l2bnmi (+ileak)", "l2bnmi"),
                                     ("WNN l2bnmr (+rate-err)", "l2bnmr")]
if LEGACY:
	W += [("WNN l2b (legacy)", "wnn"), ("WNN l2bnmw (legacy)", "l2bnmw"), ("WNN l2bnmwz (legacy)", "l2bnmwz")]
LABEL = {"nom": "in range (TEST)", "all": "ALL joint-OOD (Zhang)", "all_a70": "all_a70 (Amdt 4, no floor)", "all_v1": "all_v1 (Amdt 2)", "all_a69": "all_a69 (Amdt 3, ABI 69)","allz90": "allz90 (CTRL-90 OOD)", "wear30": "wear ±30%", "lag30": "lag 0.30 s",
         "mass25": "mass spread ±25%", "lag10": "lag 0.10 s", "noise2": "noise ×2"}
CELLS = [("all", LABEL["all"]), ("nom", LABEL["nom"])]
if DIAG:
	CELLS += [(c, LABEL[c] + " (diag)") for c in ("allz90", "all_a70", "all_a69", "all_v1", "wear30", "mass25", "lag30", "lag10", "noise2")]
RIV = [("mpcofA", "MPCOF est-fed (row A)"), ("pid", "PID firmware"), ("lqi", "LQI")]
SEEDS = (1, 2, 3, 4, 5)


def wnn_rows(prefix, c):
	"""Per seed the report row (None = not flown/scored); trailing never-flown seeds are dropped."""
	v = []
	for s in SEEDS:
		f = os.path.join(D, f"{prefix}_s{s}__{c}.npz")
		v.append(R.row(np.load(f)["units"], np.load(f)["eps"]) if os.path.exists(f) else None)
	while v and v[-1] is None and len(v) > 3:
		v.pop()
	return v


def floor_line(c):
	"""The cell's T/W-floor acceptance, read from any cached controller of the cell (all share one selection)."""
	for f in sorted(os.listdir(D)):
		if f.endswith(f"__{c}.npz"):
			fl = json.loads(str(np.load(os.path.join(D, f))["meta"])).get("floor")
			if fl:
				return (f"T/W >= {fl['tw_floor']:g}: {100 * fl['acceptance']:.1f}% of the un-floored draws accepted (worst unit"
				        f" {min(fl['accepted_first100'])}/100); rejected slots resampled from a {fl['pool']}-episode pool, 100/unit")
	return None


print("cell `all` (Amdts 3-5, Zhang x0.8/x1.2 on l2b's ranges, ABI 70) = every episode draws a LOSS-only wear factor"
      " U(0.64, 1.00) per motor + mass ±38% + plant lag T_e ~ U(0.16, 0.24) s + sensor noise ×1.2 + inertia ±20% +"
      " latency 8-12 ms at once, and is flown only if its equal-thrust T/W >= 1.44; every model stays at the nominal"
      " 0.20 s · TEST, 35 CF2.1 units × 100 eps · older cells = all_a70 (wear to x1.44, no floor), all_a69, all_v1"
      " (--diagnostic)")
if floor_line("all"):
	print("  `all` " + floor_line("all"))
print("WNN rows: seeds s1|s2|s3.. then the arm's mean μ / total Σ over the seeds scored (f = flying/not scored) ·"
      " rival rows: one deterministic controller, one value")
print("stable % = PRECISION (no divergence AND episode-mean err <= 5°) · crash = divergence OR max tilt > 60°;"
      " crash columns n/a: needs a per-episode max-tilt + divergence export from the Rust scorers (Amendment 5)")
NA = "n/a"
print(f"{'cell / controller':46s} | {'stable % (precision)':44s} | {'crash-free %':12s} | {'err °':33s} | {'steady °':33s} |"
      f" {'fails /3500':24s} | crashes")
for c, lab in CELLS:
	print("-" * 217)
	bj = os.path.join(D, f"mpcofB__{c}.json")
	if os.path.exists(bj):
		B = json.load(open(bj))["rows"]["B"]
		print(f"{lab + ' · MPCOF eq-info':46s} | {B['stable']:<44.2f} | {NA:12s} | {B['err']:<33.3f} | {B['steady']:<33.3f} |"
		      f" {B['fails']:<24d} | {NA}")
	else:
		print(f"{lab + ' · MPCOF eq-info':46s} | not scored")
	for n, p in W:
		v = wnn_rows(p, c)
		d = [x for x in v if x is not None]
		if not d:
			print(f"{lab + ' · ' + n:46s} | not flown / not scored yet")
			continue
		col = lambda i, fmt: "|".join(fmt.format(x[i]) if x is not None else "f" for x in v)
		m = lambda i: np.mean([x[i] for x in d])
		print(f"{lab + ' · ' + n:46s} | {col(0, '{:.2f}') + '  μ%.2f' % (np.floor(100 * m(0)) / 100):44s} | {NA:12s} | "
		      f"{col(1, '{:.2f}') + '  μ%.3f' % m(1):33s} | {col(2, '{:.2f}') + '  μ%.3f' % m(2):33s} | "
		      f"{col(4, '{:.0f}') + '  Σ%d' % sum(x[4] for x in d):24s} | {NA}")
	for k, n in RIV:
		f = os.path.join(D, f"{k}__{c}.npz")
		if not os.path.exists(f):
			print(f"{lab + ' · ' + n:46s} | not scored")
			continue
		z = np.load(f); r = R.row(z["units"], z["eps"])
		print(f"{lab + ' · ' + n:46s} | {r[0]:<44.2f} | {NA:12s} | {r[1]:<33.3f} | {r[2]:<33.3f} | {r[4]:<24d} | {NA}")
