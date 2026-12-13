"""CTRL-150 declared parent rule (wnn.control_bench.scoring.conditional_parent) on synthetic standard caches.

STACK on 'adopted' whatever the caches say; COMBINE on 'not-adopted' when hold steady fell on >= 2/3 seeds (mean < 0)
AND T=3.5 succ is not worse than -1 pp; ALONE otherwise; a missing cache -> NO LAUNCH (exit 1).

Run: PYTHONPATH=src python tests/control_bench_conditional_parent_test.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from wnn.io import research_yaml as ry

POS = "+pos-mocap-087307d6"
LEVER, BASE = "lever_arm", "base_arm"


def _write(root: Path, steady: dict, succ: dict) -> None:
	"""steady / succ: {arm: [s1, s2, s3]}; the other track periods are written equal for both arms."""
	(root / "allin").mkdir(parents=True, exist_ok=True)
	(root / "track").mkdir(parents=True, exist_ok=True)
	for arm in (LEVER, BASE):
		for i, s in enumerate((1, 2, 3)):
			ry.dump({"steady": steady[arm][i], "err": 1.0, "fails": 0}, root / "allin" / f"{arm}_s{s}__all{POS}__10s.yaml")
			for T in (3.5, 5.5, 15.0):
				v = succ[arm][i] if T == 3.5 else 90.0
				ry.dump({"success_pct": v, "rmse_xy": 0.1}, root / "track" / f"{arm}_s{s}__track_all{POS}_fig8_T{T:g}.yaml")


def _run(root: Path, ruling: str) -> tuple[int, str]:
	env = dict(os.environ, ALLIN_DATA=str(root / "allin"), TRACK_DATA=str(root / "track"))
	r = subprocess.run([sys.executable, "-m", "wnn.control_bench.scoring.conditional_parent", LEVER, "--base", BASE,
	                    "--ruling", ruling], env=env, capture_output=True, text=True)
	return r.returncode, r.stdout


def _case(steady_lever: list, succ_lever: list, ruling: str) -> tuple[int, str]:
	with tempfile.TemporaryDirectory() as d:
		root = Path(d)
		_write(root, {LEVER: steady_lever, BASE: [1.0, 1.0, 1.0]}, {LEVER: succ_lever, BASE: [50.0, 50.0, 50.0]})
		return _run(root, ruling)


def test_variants():
	rc, out = _case([1.2, 1.2, 1.2], [40.0, 40.0, 40.0], "adopted")
	assert rc == 0 and "VARIANT STACK -> experiments/controller/ctrl150_stack.toml" in out, out
	rc, out = _case([0.8, 0.9, 1.1], [49.5, 50.0, 50.0], "not-adopted")      # hold down 2/3, T=3.5 -0.17 pp
	assert rc == 0 and "VARIANT COMBINE -> experiments/controller/ctrl150_combine.toml" in out, out
	rc, out = _case([0.8, 1.1, 1.1], [55.0, 55.0, 55.0], "not-adopted")      # hold down 1/3 only
	assert rc == 0 and "VARIANT ALONE -> experiments/controller/ctrl150.toml" in out, out
	rc, out = _case([0.7, 0.7, 0.7], [45.0, 50.0, 50.0], "not-adopted")      # hold down, T=3.5 -1.67 pp
	assert rc == 0 and "VARIANT ALONE" in out, out
	rc, out = _case([0.95, 0.95, 1.2], [50.0, 50.0, 50.0], "not-adopted")    # 2/3 down but mean up
	assert rc == 0 and "VARIANT ALONE" in out, out
	print("✓ STACK on adopted; COMBINE iff hold steady down (mean, >= 2/3) and T=3.5 >= -1 pp; else ALONE")


def test_missing_cache_launches_nothing():
	with tempfile.TemporaryDirectory() as d:
		rc, out = _run(Path(d), "not-adopted")
	assert rc == 1 and "NO LAUNCH" in out, out
	print("✓ a missing cache -> NO LAUNCH (exit 1)")


if __name__ == "__main__":
	test_variants()
	test_missing_cache_launches_nothing()
	print("ALL conditional-parent tests passed")
