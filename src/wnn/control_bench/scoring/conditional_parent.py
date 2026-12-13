"""The DECLARED parent rule of a lever that stacks on an earlier lever still in flight (CTRL-150, frozen with its prereg
before any CTRL-149 result exists): which parent the follow-up arm flies on, given the earlier lever's ruling and its
standard TEST caches. Mechanical, like launch_condition (CTRL-133/134); adoption itself stays Luiz's ruling.

Inputs: the earlier lever's arm (e.g. TWTMC, CTRL-149 A1), its base (TWTM), Luiz's ruling on it, seeds s1..s3.
Reads only the standard caches (TEST, mocap, 35 CF2.1 units x 100 eps), Δ = lever − base on the same seed:
  M1 hold all-in 10 s steady: mean Δ < 0 AND Δ < 0 on at least 2 of the 3 seeds   (the lever's hold prediction)
  M2 track all-in T=3.5 succ: mean Δ >= −1.0 point                                  (the guarded component)
Variant:
  STACK    ruling 'adopted'                             -> the follow-up flies on the lever's arm
  COMBINE  ruling 'not-adopted' and M1 and M2 hold      -> "ambiguous": the lever moved hold without the T=3.5 cost
                                                           but was not adopted; one arm = base + lever + follow-up
  ALONE    ruling 'not-adopted' and not (M1 and M2)     -> the lever is refuted on hold (or bought it with T=3.5);
                                                           the follow-up flies on the base
A pending ruling (e.g. 'n=5 first') is not an input: nothing launches until the ruling is adopted / not-adopted.
A missing cache -> NO LAUNCH (exit 1), as launch_condition.

  python -m wnn.control_bench.scoring.conditional_parent <lever arm> --base <arm> --ruling adopted|not-adopted
      [--seeds 1,2,3] [--pos +pos-mocap-087307d6] [--specs stack=PATH,combine=PATH,alone=PATH]
  -> one line per condition + 'VARIANT <name> -> <spec>'; exit 0, or 1 on missing data.
"""
import argparse
import sys

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.scoring import launch_condition as LC

SUCC_TOL_PP = 1.0
CTRL150_SPECS = {
	"stack": "experiments/controller/ctrl150_stack.toml",
	"combine": "experiments/controller/ctrl150_combine.toml",
	"alone": "experiments/controller/ctrl150.toml",
}


def deltas(paths, arm: str, base: str, seeds: list, pos: str) -> dict:
	"""Per-seed Δ (lever − base) of hold steady and T=3.5 success."""
	d = {"steady": [], "succ3.5": []}
	for s in seeds:
		a, b = LC.hold(paths, arm, s, pos), LC.hold(paths, base, s, pos)
		d["steady"].append(float(a["steady"]) - float(b["steady"]))
		a, b = LC.track(paths, arm, s, 3.5, pos), LC.track(paths, base, s, 3.5, pos)
		d["succ3.5"].append(float(a["success_pct"]) - float(b["success_pct"]))
	return d


def conditions(d: dict) -> list:
	"""[(name, holds, numbers)]: M1, M2."""
	mean = lambda v: sum(v) / len(v)
	fmt = lambda v: "[" + ", ".join(f"{x:+.3f}" for x in v) + "]"
	down = sum(x < 0 for x in d["steady"])
	return [
		("M1 hold steady mean d < 0 and d < 0 on >= 2 seeds", mean(d["steady"]) < 0 and down >= 2,
		 f"mean {mean(d['steady']):+.4f} deg {fmt(d['steady'])}, {down}/{len(d['steady'])} down"),
		("M2 T=3.5 succ mean d >= -1 pp", mean(d["succ3.5"]) >= -SUCC_TOL_PP,
		 f"mean {mean(d['succ3.5']):+.2f} pp {fmt(d['succ3.5'])}"),
	]


def variant(ruling: str, conds: list) -> str:
	if ruling == "adopted":
		return "stack"
	if ruling != "not-adopted":
		raise ValueError(f"ruling must be adopted | not-adopted (got {ruling!r}); a pending ruling launches nothing")
	return "combine" if all(holds for _, holds, _ in conds) else "alone"


def _specs(text: str) -> dict:
	if not text:
		return dict(CTRL150_SPECS)
	out = dict(part.split("=", 1) for part in text.split(","))
	if set(out) != set(CTRL150_SPECS):
		raise SystemExit(f"--specs needs exactly {sorted(CTRL150_SPECS)} (got {sorted(out)})")
	return out


def main() -> int:
	ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
	ap.add_argument("arm")
	ap.add_argument("--base", required=True)
	ap.add_argument("--ruling", required=True, choices=["adopted", "not-adopted"])
	ap.add_argument("--seeds", default="1,2,3")
	ap.add_argument("--pos", default=LC.POS)
	ap.add_argument("--specs", default="")
	a = ap.parse_args()
	specs = _specs(a.specs)
	seeds = [int(x) for x in a.seeds.split(",")]
	try:
		conds = conditions(deltas(BenchPaths.from_env(), a.arm, a.base, seeds, a.pos))
	except FileNotFoundError as e:
		print(f"MISSING cache {e}")
		print(f"VARIANT none: NO LAUNCH (missing data for {a.arm} vs {a.base})")
		return 1
	for name, holds, nums in conds:
		print(f"{'ok  ' if holds else 'no  '} {name}: {nums}")
	v = variant(a.ruling, conds)
	print(f"VARIANT {v.upper()} -> {specs[v]} (ruling {a.ruling}; {a.arm} vs {a.base}, seeds {a.seeds})")
	return 0


if __name__ == "__main__":
	sys.exit(main())
