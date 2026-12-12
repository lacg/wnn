"""CTRL-84 (ABI 71, rebased onto 70 as r70): the cf21 FLAG-OFF pin vs the INSTALLED wheel's ABI
(70 at the r70 rebase), measured across the two builds on the flown l2b recipe — the CTRL-87 harness
(tests/controller_ctrl87_flag_off.py → the CTRL-86 harness: the same argv, shrink and dump), with no
MLP head anywhere:
  base: $CTRL84_BASE_PYTHONPATH (the base src tree; its wheel = the venv's installed one);
  new : this tree with the ABI-71 wheel first on PYTHONPATH (e.g. an UNPACKED wheel).
The base ABI is READ from the installed wheel, never hard-coded; the new one must be this tree's
EXPECTED_ABI and newer. Every dump key is EQUAL: feature names, fitted thresholds, calibration token,
resolved ctbr, every parsed argument, the provenance tokens, 40 steps of features, the Lamarckian
write-back digest after one short DAgger, and the GA-search scorer rows (default device: Metal unless
WNN_CONTROLLER_GPU_EVAL=0). The refactors this branch made in evaluator.py (packed_train_config /
new_train_controller / _metrics_from_scored) sit on exactly these paths. (The cargo twin:
ctrl84_mlp_tests.rs.)

Run: CTRL84_BASE_PYTHONPATH=/tmp/ctrl84_base70/src \\
     PYTHONPATH=/tmp/ctrl84_site:src python tests/controller_ctrl84_flag_off.py
"""

from __future__ import annotations

import _dump_protocol as P  # tests/: the child->parent dump line (WNN-12)
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import controller_ctrl87_flag_off as H87  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def _installed_abi() -> int:
	"""The venv's installed ram_controller ABI (no PYTHONPATH, run from /tmp)."""
	env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
	r = subprocess.run([sys.executable, "-c", "import ram_controller as c; print(c.ABI_VERSION)"], env=env,
	                   capture_output=True, text=True, cwd="/tmp", check=True)
	return int(r.stdout.strip())


def _expected_abi() -> int:
	src = open(os.path.join(HERE, "..", "src", "wnn", "control", "_accel.py")).read()
	return int(re.search(r"^EXPECTED_ABI = (\d+)", src, re.M).group(1))


def _dump_in(pythonpath: str, cpu: bool = False) -> dict:
	env = dict(os.environ, PYTHONPATH=pythonpath)
	if cpu:
		env["WNN_CONTROLLER_GPU_EVAL"] = "0"
	r = subprocess.run([sys.executable, os.path.abspath(H87.__file__), "--dump", "off"], env=env,
	                   capture_output=True, text=True, cwd="/tmp")
	if r.returncode != 0:
		raise RuntimeError(f"off @ {pythonpath}: rc={r.returncode}\n{r.stderr[-3000:]}")
	return P.decode_last_line(r.stdout)


def test_flag_off_is_installed_abi(cpu: bool) -> None:
	base_pp = os.environ.get("CTRL84_BASE_PYTHONPATH")
	if not base_pp:
		raise SystemExit("set CTRL84_BASE_PYTHONPATH to the base src tree (its wheel = the venv's installed one)")
	new_pp = os.environ["PYTHONPATH"]
	base_abi, new_abi = _installed_abi(), _expected_abi()
	old, new = _dump_in(base_pp, cpu), _dump_in(new_pp, cpu)
	assert new_abi > base_abi, (base_abi, new_abi)
	assert (old["_abi"], new["_abi"]) == (base_abi, new_abi), (old["_abi"], new["_abi"], base_abi, new_abi)
	assert old["_src"] != new["_src"], "both dumps imported the same source tree"
	moved = [k for k in old if not k.startswith("_") and old[k] != new[k]]
	assert not moved, f"flag off moved between ABI {base_abi} and ABI {new_abi}: {moved}"
	print(f"✓ [{'cpu' if cpu else 'default device'}] flag off ABI {new_abi} == installed ABI {base_abi}: "
	      f"{sorted(k for k in old if not k.startswith('_'))}; "
	      f"train digest {new['train_digest']}, scorer err {new['scorer_rows'][0]['mean_attitude_error_deg']}")


if __name__ == "__main__":
	test_flag_off_is_installed_abi(cpu=True)
	test_flag_off_is_installed_abi(cpu=False)
	print(f"\nCTRL-84: cf21 flag-off pin vs the installed ABI {_installed_abi()} passed.")
