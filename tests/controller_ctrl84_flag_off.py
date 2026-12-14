"""CTRL-84 (ABI 71, rebased onto 70 as r70): the cf21 FLAG-OFF pin vs the pre-CTRL-84 build (ABI 70),
measured across the two builds on the flown l2b recipe — the CTRL-87 harness
(tests/controller_ctrl87_flag_off.py → the CTRL-86 harness: the same argv, shrink and dump), with no
MLP head anywhere:
  base: BASE_COMMIT (the parent of 3c28a448, CTRL-84 / ABI 71) on its own ABI-70 wheel; unless
        $CTRL84_BASE_PYTHONPATH is set it is provisioned by tests/_base_tree.py (git archive + the wheel);
  new : $CTRL84_NEW_PYTHONPATH (default <repo>/src on the installed wheel); its ABI must be this tree's
        EXPECTED_ABI and newer than the base's.
Every dump key is EQUAL (tests/_base_tree.assert_flag_off_equal): feature names, fitted thresholds,
calibration token, resolved ctbr, every parsed argument the two trees share, the provenance tokens, 40 steps
of features, the Lamarckian write-back digest after one short DAgger, and the GA-search scorer rows — once on
the CPU scorer (WNN_CONTROLLER_GPU_EVAL=0) and once on the default device (Metal). The refactors CTRL-84 made
in evaluator.py (packed_train_config / new_train_controller / _metrics_from_scored) sit on exactly these
paths. (The cargo twin: ctrl84_mlp_tests.rs.)

Run: PYTHONPATH=src python tests/controller_ctrl84_flag_off.py   (or python -m pytest tests/<this file>)
"""

from __future__ import annotations

import _dump_protocol as P  # tests/: the child->parent dump line (WNN-12)
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import controller_ctrl87_flag_off as H87  # noqa: E402
from _base_tree import assert_flag_off_equal, base_pythonpath  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# The pre-CTRL-84 tree: the parent of 3c28a448 (CTRL-84: MLP baseline head, controller ABI 71).
BASE_COMMIT = "e7d0118c"
BASE_ABI = 70


def _expected_abi() -> int:
	src = open(os.path.join(HERE, "..", "src", "wnn", "control", "_accel.py")).read()
	return int(re.search(r"^EXPECTED_ABI = (\d+)", src, re.M).group(1))


def _new_pythonpath() -> str:
	return os.environ.get("CTRL84_NEW_PYTHONPATH", os.path.join(HERE, "..", "src"))


def _dump_in(pythonpath: str, cpu: bool) -> dict:
	# The device is pinned, never inherited (a module imported earlier may set WNN_CONTROLLER_GPU_EVAL=0).
	env = dict(os.environ, PYTHONPATH=pythonpath, WNN_CONTROLLER_GPU_EVAL="0" if cpu else "1")
	r = subprocess.run([sys.executable, os.path.abspath(H87.__file__), "--dump", "off"], env=env,
	                   capture_output=True, text=True, cwd="/tmp")
	if r.returncode != 0:
		raise RuntimeError(f"off @ {pythonpath}: rc={r.returncode}\n{r.stderr[-3000:]}")
	return P.decode_last_line(r.stdout)


def _check_flag_off(cpu: bool) -> None:
	base_pp = base_pythonpath("CTRL84_BASE_PYTHONPATH", BASE_COMMIT)
	new_abi = _expected_abi()
	old, new = _dump_in(base_pp, cpu), _dump_in(_new_pythonpath(), cpu)
	assert old["_abi"] == BASE_ABI < new["_abi"] == new_abi, (old["_abi"], new["_abi"], new_abi)
	assert old["_src"] != new["_src"], "both dumps imported the same source tree"
	assert set(old) == set(new)
	assert_flag_off_equal(old, new, f"[{'cpu' if cpu else 'default device'}] flag off: ABI {BASE_ABI} vs ABI {new_abi}")
	print(f"✓ [{'cpu' if cpu else 'default device'}] flag off ABI {new_abi} == ABI {BASE_ABI}: "
	      f"{sorted(k for k in old if not k.startswith('_'))}; "
	      f"train digest {new['train_digest']}, scorer err {new['scorer_rows'][0]['mean_attitude_error_deg']}")


def test_flag_off_is_base_abi_cpu():
	_check_flag_off(cpu=True)


def test_flag_off_is_base_abi_default_device():
	_check_flag_off(cpu=False)


if __name__ == "__main__":
	test_flag_off_is_base_abi_cpu()
	test_flag_off_is_base_abi_default_device()
	print(f"\nCTRL-84: cf21 flag-off pin vs ABI {BASE_ABI} passed.")
