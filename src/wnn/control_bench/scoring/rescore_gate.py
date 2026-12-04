"""CTRL-114 re-score identity gate: a re-scored all-in cache must reproduce EVERY column its standard cache already has.

  rescore_gate.py <controller id> <new data dir> [<old data dir>]

Compares <new>/<k>__all+pos-mocap-<hash>__10s.{json,npz} with the same names in <old> (default: the live standard caches,
<logs>/ctrl83/data):
  json: stable, err, steady, pos, fails, episodes, units — exact equality (the literature columns are measurement only,
        pinned bit-identical in cargo ctrl110_track_fail_tests / ctrl114_lit_tests);
  npz : every per-unit column the OLD cache has (0..8, or 0..9 with track_fail), np.array_equal (NaN == NaN).
Prints one line: 'ok <k> ...' (exit 0) or '!! <k> ...' (exit 2). READ-ONLY on both dirs.
"""
import json
import sys
from pathlib import Path

import numpy as np

CORE = ("stable", "err", "steady", "pos", "fails", "episodes", "units")


def main():
	k, new = sys.argv[1], Path(sys.argv[2])
	from wnn.control_bench.paths import BenchPaths
	old = Path(sys.argv[3]) if len(sys.argv) > 3 else BenchPaths.from_env().logs / "ctrl83" / "data"
	js = sorted(new.glob(f"{k}__all+pos-mocap-*__10s.json"))
	if len(js) != 1:
		print(f"!! {k}: {len(js)} new caches in {new}")
		return 2
	o = old / js[0].name
	if not o.exists():
		print(f"!! {k}: no standard cache {o} to gate against")
		return 2
	a, b = json.loads(o.read_text()), json.loads(js[0].read_text())
	bad = [f"{f} {a.get(f)!r} -> {b.get(f)!r}" for f in CORE if f in a and a.get(f) != b.get(f)]
	npz_note = "json only (no npz)"
	on, nn = o.with_suffix(".npz"), js[0].with_suffix(".npz")
	if on.exists():
		zo = np.load(on)
		ua, ub = zo["units"].copy(), np.load(nn)["units"]
		c = ua.shape[1]
		# e9e5e1d0 (CTRL-114 fix): RIVAL err_yaw (col 7; rivals have diverged col 5 = -1) was stored in RADIANS
		# ("scorer-native") and is now degrees — the one intended change; compared as degrees(old), still exact.
		if json.loads(str(zo["meta"])).get("err_yaw_units") != "deg" and (ua[:, 5] == -1).all():
			ua[:, 7] = np.degrees(ua[:, 7])
			npz_unit = " (rival err_yaw: old rad -> deg)"
		else:
			npz_unit = ""
		if ub.shape[0] != ua.shape[0] or ub.shape[1] < c or not np.array_equal(ua, ub[:, :c], equal_nan=True):
			diff = [j for j in range(min(c, ub.shape[1])) if not np.array_equal(ua[:, j], ub[:, j], equal_nan=True)]
			bad.append(f"npz columns {diff} of {c} differ (shapes {ua.shape} vs {ub.shape})")
		npz_note = f"npz cols 0..{c - 1} identical{npz_unit}, {ub.shape[1]} now"
	if bad:
		print(f"!! {k}: re-score does NOT reproduce the standard cache: " + "; ".join(bad))
		return 2
	lit = " ".join(f"{f}={b.get(f)!r}" for f in ("track_fail", "n_succ", "tilt", "tilt_succ", "pos_succ") if f in b)
	print(f"ok {k}: stable/err/steady/pos/fails exact; {npz_note} | {lit}")
	return 0


if __name__ == "__main__":
	sys.exit(main())
