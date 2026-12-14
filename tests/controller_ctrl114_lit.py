"""CTRL-114: the two-block (OURS | LITERATURE) table helpers and the per-unit literature aggregation.

  1. att_fail_pct is CEILED (one fail never prints 0.00), the mirror of stable's floor;
  2. pooled_succ weights each seed by its successful-episode count; None when any seed lacks the column;
  3. scoring/lit.lit_unit / lit_summary: per-unit means from the Rust sums, pooled success means, NaN-safe;
  4. lit_overlay merges the re-scored literature columns only when every existing column matches exactly;
  5. with_blocks puts each block name above its first column and a '│' between blocks.
Run: python tests/controller_ctrl114_lit.py
"""
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from wnn.control_bench.tables import formatting as F  # noqa: E402
from wnn.control_bench.tables import text_renderer as TX  # noqa: E402
from wnn.control_bench.tables.experiment_cache import lit_overlay as _lit_overlay  # noqa: E402
from wnn.control_bench.tables.report import Report  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402


def lit_overlay(d: dict, p: Path) -> dict:
	return _lit_overlay(d, p, Report("all-in"))


def test_att_fail_ceiled():
	assert F.att_fail_pct(0, 3500) == 0.0
	assert F.att_fail_pct(1, 35000) == 0.01    # 0.0029 % rounds UP: a fail is never hidden
	assert F.att_fail_pct(857, 3500) == 24.49  # 24.4857..
	assert abs(F.att_fail_pct(857, 3500) - (100 - F.stable_pct(857, 3500, 2))) < 1e-9


def test_pooled_succ():
	raw = lambda ns, tilt, pos: (1.0, 1.0, 0.3, 0, None, 0, ns, tilt, pos)  # noqa: E731
	assert F.pooled_succ([raw(100, 1.0, 0.2), raw(300, 2.0, 0.4)], 8) == (0.2 * 100 + 0.4 * 300) / 400
	assert F.pooled_succ([raw(100, 1.0, 0.2), raw(None, None, None)], 8) is None
	assert F.pooled_succ([(1.0, 1.0, 0.3, 0)], 8) is None   # a runs.log END row has no literature columns


def test_lit_unit_and_summary():
	from wnn.control_bench.scoring import lit as S
	u = S.lit_unit([1.0, 4.0], [3.0, math.radians(4.0), math.radians(3.0), 0.6], 4, "t")
	assert u[:2] == [1, 3]
	assert abs(u[2] - 1.0) < 1e-12 and abs(u[3] - 1.0) < 1e-12 and abs(u[4] - 0.2) < 1e-12
	none = S.lit_unit([4.0, 4.0], [0.0, math.radians(2.0), 0.0, 0.0], 4, "t")
	assert none[1] == 0 and math.isnan(none[3]) and math.isnan(none[4])
	U = np.array([[0, 0, 0] + u, [0, 0, 0] + none])
	s = S.lit_summary(U, 3)
	assert s["track_fail"] == 5 and s["n_succ"] == 3 and abs(s["pos_succ"] - 0.2) < 1e-12
	assert abs(s["tilt"] - (1.0 + 0.5) / 2) < 1e-12


def test_lit_overlay():
	d = dict(controller="x", stable=100.0, err=1.0, steady=0.9, pos=0.25, fails=0, episodes=3500)
	with tempfile.TemporaryDirectory() as td:
		p = Path(td) / "x.yaml"
		ry.dump({**d, "track_fail": 2, "n_succ": 3498, "tilt": 0.6, "tilt_succ": 0.59, "pos_succ": 0.24}, p)
		m = lit_overlay(dict(d), p)
		assert (m["track_fail"], m["n_succ"], m["pos_succ"]) == (2, 3498, 0.24)
		ry.dump({**d, "err": 1.0000001, "n_succ": 3498, "tilt_succ": 0.59, "pos_succ": 0.24}, p)
		assert "n_succ" not in lit_overlay(dict(d), p)   # one existing column moved: not merged
	assert lit_overlay(dict(d), Path("/nonexistent.yaml")) == d


def test_with_blocks():
	keys = ("a", "b", "c", "d")
	blocks = (("OURS", "a", "b"), ("LIT", "c", "d"))
	groups = tuple((b[0], keys.index(b[1])) for b in blocks)
	h, rows, group = TX.with_blocks(["arm", "n", "A", "B", "C", "D"], [["x", "1", "1", "2", "3", "4"]], groups)
	assert h == ["arm", "n", "A", "B", "│", "C", "D"] and rows[0][4] == "│"
	line = TX.render_plain(h, rows).splitlines()[0]
	assert group.index("OURS") == line.index("A") and group.index("LIT") == line.index("C")


if __name__ == "__main__":
	for name, fn in list(globals().items()):
		if name.startswith("test_"):
			fn()
			print("ok", name)
