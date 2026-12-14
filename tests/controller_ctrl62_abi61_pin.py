"""ABI-62 flags OFF == ABI 61, measured across the two builds (CTRL-69).

The CTRL-48 two-build probe (tests/controller_ctrl48_abi44_pin.py: grid ladder, 40 steps
of features, the Lamarckian write-back digest after one short DAgger, the scorer rows),
run in subprocesses on:
  * ABI 61: BASE_COMMIT (the parent of 0d1ba912, CTRL-69 / ABI 62) on its own ABI-61 wheel; unless
    $CTRL62_BASE_PYTHONPATH is set it is provisioned by tests/_base_tree.py (git archive + the wheel);
  * this tree: $CTRL62_NEW_PYTHONPATH (default <repo>/src on the installed wheel);
for every cascade layout an ABI-61 run can fly: no blocks, rate-I (all axes — the
ABI-62 default), rate-I + d-hat, and the CTRL-48 residual. Every dump must be EQUAL.

Run: PYTHONPATH=src python tests/controller_ctrl62_abi61_pin.py   (or python -m pytest tests/<this file>)
"""

from __future__ import annotations

import _dump_protocol as P  # tests/: the child->parent dump line (WNN-12)
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import controller_ctrl48_abi44_pin as pin  # noqa: E402
from _base_tree import base_pythonpath  # noqa: E402

VARIANTS = {"base": [], "rate_i": ["--obs-rate-i"], "cascade_blocks": ["--obs-rate-i", "--obs-cascade-dhat"],
            "dres": ["--obs-cascade-dhat-residual"]}
# The ABI-61 tree: the parent of 0d1ba912 (CTRL-69, controller ABI 62).
BASE_COMMIT = "c700d898"


def _run(variant: str, pythonpath: str) -> dict:
	env = dict(os.environ, PYTHONPATH=pythonpath)
	r = subprocess.run([sys.executable, os.path.abspath(__file__), "--dump", variant], env=env,
	                   capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__)))
	if r.returncode != 0:
		raise RuntimeError(f"{variant} @ {pythonpath}: rc={r.returncode}\n{r.stderr[-3000:]}")
	return P.decode_last_line(r.stdout)


def test_flags_off_is_abi61():
	base_pp = base_pythonpath("CTRL62_BASE_PYTHONPATH", BASE_COMMIT)
	here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
	new_pp = os.environ.get("CTRL62_NEW_PYTHONPATH", here)
	for variant in VARIANTS:
		old = _run(variant, base_pp)
		new = _run(variant, new_pp)
		for key in old:
			assert old[key] == new[key], f"{variant}: {key} moved between ABI 61 and this tree (flags off)"
		print(f"✓ {variant}: thresholds ({len(new['thresholds'])}), features ({len(new['features'])} steps), "
		      f"train digest {new['train_digest']}, scorer rows identical to ABI 61")


if __name__ == "__main__":
	if len(sys.argv) == 3 and sys.argv[1] == "--dump":
		import contextlib, io
		pin.VARIANTS.update(VARIANTS)
		with contextlib.redirect_stdout(io.StringIO()):
			d = pin.dump(sys.argv[2])
		print(P.encode(d))
		sys.exit(0)
	test_flags_off_is_abi61()
	print("\nABI-62 flags-off pin vs ABI 61 passed.")
