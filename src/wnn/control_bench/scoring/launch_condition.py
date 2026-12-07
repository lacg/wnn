"""The MECHANICAL launch condition of a follow-up arm (CTRL-133 / CTRL-134, frozen 07/12/2026 before any CTRL-131 /
CTRL-132 result existed): did a lever "move in the expected direction" at n=3, paired by seed vs its parent?

Reads the standard caches only (TEST, mocap, 35 CF2.1 units x 100 eps), never a gen-line:
  track all-in   <TRACK_DATA>/<k>_s<N>__track_all<pos>_fig8_T<T>.json   (success_pct, rmse_xy)
  hold all-in    <ALLIN_DATA>/<k>_s<N>__all<pos>__10s.json              (err, fails)

The conditions (docs/ctrl133_*_prereg.md, docs/ctrl134_*_prereg.md), Δ = arm − parent on the same seed:
  C1  T=3.5 succ: mean Δ > 0
  C2  T=3.5 succ: Δ > 0 on at least 2 of the 3 seeds
  C3  T=3.5 RMSExy: mean Δ <= 0
  C4  T=5.5 and T=15 succ: mean Δ >= −1.0 point each (the preregs' "no worse")
  C5  hold all-in err: mean Δ <= +0.05 deg
  C6  hold all-in fails: total Δ over the seeds <= +5 (of 10500)
PASS = every condition holds and every cache is present; a missing cache is a FAIL (nothing launches on missing data).

  python -m wnn.control_bench.scoring.launch_condition <arm> --parent <arm> [--seeds 1,2,3] [--pos +pos-mocap-087307d6]
  -> one line per condition + 'VERDICT <arm>: PASS|FAIL'; exit 0 PASS, 1 FAIL.
"""
import argparse
import json
import sys
from pathlib import Path

from wnn.control_bench.paths import BenchPaths

POS = "+pos-mocap-087307d6"
SUCC_TOL_PP = 1.0
HOLD_ERR_TOL_DEG = 0.05
HOLD_FAILS_TOL = 5


def _load(path: Path) -> dict:
	if not path.exists():
		raise FileNotFoundError(str(path))
	return json.loads(path.read_text())


def track(paths, k: str, s: int, T: float, pos: str) -> dict:
	return _load(paths.track_data / f"{k}_s{s}__track_all{pos}_fig8_T{T:g}.json")


def hold(paths, k: str, s: int, pos: str) -> dict:
	return _load(paths.allin_data / f"{k}_s{s}__all{pos}__10s.json")


def deltas(paths, arm: str, parent: str, seeds: list, pos: str) -> dict:
	"""Per-seed Δ (arm − parent) of every quantity a condition reads."""
	d = {"succ3.5": [], "rmse3.5": [], "succ5.5": [], "succ15": [], "err": [], "fails": []}
	for s in seeds:
		for T, key in ((3.5, "3.5"), (5.5, "5.5"), (15.0, "15")):
			a, p = track(paths, arm, s, T, pos), track(paths, parent, s, T, pos)
			d[f"succ{key}"].append(a["success_pct"] - p["success_pct"])
			if T == 3.5:
				d["rmse3.5"].append(a["rmse_xy"] - p["rmse_xy"])
		a, p = hold(paths, arm, s, pos), hold(paths, parent, s, pos)
		d["err"].append(a["err"] - p["err"])
		d["fails"].append(int(a["fails"]) - int(p["fails"]))
	return d


def conditions(d: dict) -> list:
	"""[(name, holds, numbers)] in the prereg's order."""
	mean = lambda v: sum(v) / len(v)
	fmt = lambda v: "[" + ", ".join(f"{x:+.3f}" for x in v) + "]"
	return [
		("C1 T=3.5 succ mean d > 0", mean(d["succ3.5"]) > 0, f"mean {mean(d['succ3.5']):+.2f} pp {fmt(d['succ3.5'])}"),
		("C2 T=3.5 succ d > 0 on >= 2 seeds", sum(x > 0 for x in d["succ3.5"]) >= 2, f"{sum(x > 0 for x in d['succ3.5'])}/{len(d['succ3.5'])} positive"),
		("C3 T=3.5 RMSExy mean d <= 0", mean(d["rmse3.5"]) <= 0, f"mean {mean(d['rmse3.5']):+.4f} m {fmt(d['rmse3.5'])}"),
		("C4 T=5.5 / T=15 succ mean d >= -1 pp", min(mean(d["succ5.5"]), mean(d["succ15"])) >= -SUCC_TOL_PP,
		 f"T=5.5 {mean(d['succ5.5']):+.2f} pp, T=15 {mean(d['succ15']):+.2f} pp"),
		("C5 hold err mean d <= +0.05 deg", mean(d["err"]) <= HOLD_ERR_TOL_DEG, f"mean {mean(d['err']):+.4f} deg {fmt(d['err'])}"),
		("C6 hold fails total d <= +5", sum(d["fails"]) <= HOLD_FAILS_TOL, f"total {sum(d['fails']):+d} {d['fails']}"),
	]


def main() -> int:
	ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
	ap.add_argument("arm")
	ap.add_argument("--parent", required=True)
	ap.add_argument("--seeds", default="1,2,3")
	ap.add_argument("--pos", default=POS)
	a = ap.parse_args()
	seeds = [int(x) for x in a.seeds.split(",")]
	try:
		d = deltas(BenchPaths.from_env(), a.arm, a.parent, seeds, a.pos)
	except FileNotFoundError as e:
		print(f"MISSING cache {e}")
		print(f"VERDICT {a.arm}: FAIL (missing data)")
		return 1
	ok = True
	for name, holds, nums in conditions(d):
		print(f"{'ok  ' if holds else 'FAIL'} {name}: {nums}")
		ok &= holds
	print(f"VERDICT {a.arm}: {'PASS' if ok else 'FAIL'} (vs {a.parent}, seeds {a.seeds})")
	return 0 if ok else 1


if __name__ == "__main__":
	sys.exit(main())
