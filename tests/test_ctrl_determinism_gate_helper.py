"""scripts/ctrl_determinism_gate.py must run under a leg tree WITHOUT wnn.io (CTRL-148, 12/12/2026).

The gate's `argv` and `fp` steps run under the LEG's src (PYTHONPATH=<leg src>); the old leg is the parent's tree, which
may predate WNN-12 (no wnn.io). The helper's own file I/O therefore must not import the wnn package at module load.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
HELPER = REPO / "scripts" / "ctrl_determinism_gate.py"


def _run(args, pythonpath):
	env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
	env["PYTHONPATH"] = str(pythonpath)
	return subprocess.run([sys.executable, str(HELPER), *args], env=env, capture_output=True, text=True, cwd="/")


def test_argv_runs_without_any_wnn_package(tmp_path):
	base = tmp_path / "base.out"
	base.write_text("[provenance] x\n[argv] --pop 50 --steps 5000 --save-winner a b --test-seeds 1 2 --translation\n")
	p = _run(["argv", str(base), str(tmp_path / "leg")], tmp_path)   # an empty dir: no `wnn` importable at all
	assert p.returncode == 0, p.stderr
	toks = p.stdout.split()
	assert toks[toks.index("--pop") + 1] == "8" and toks[toks.index("--steps") + 1] == "1000"
	assert "--translation" in toks and toks[toks.index("--test-seeds") + 1] == "77770001"


def test_fingerprint_file_round_trip(tmp_path):
	sys.path.insert(0, str(HELPER.parent))
	try:
		import ctrl_determinism_gate as G
	finally:
		sys.path.pop(0)
	fp = {"GRID": {"n": 8, "sha": "bb424637e95cb798", "arch_sha": "eb03dfb62ec8b921"},
	      "NEURONS": {"n": 9, "sha": "0123456789abcdef", "arch_sha": "2f5c132fce2e43a4"}}
	path = str(tmp_path / "fingerprints.yaml")
	G.dump_fp(fp, path)
	assert G.load_fp(path) == fp
	# the research reader reads the helper's file too (the WNN-12 readers stay able to open it)
	ry = pytest.importorskip("wnn.io.research_yaml")
	assert ry.load(path) == fp
