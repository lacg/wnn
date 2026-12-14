"""CTRL-83 (ABI 66): the cf21 FLAG-OFF pin vs ABI 65, measured across the two builds on the
flown l2b recipe — the CTRL-86 harness (tests/controller_ctrl86_flag_off.py: the same argv,
the same shrink, the same dump), re-pointed one ABI up:
  ABI 65: BASE_COMMIT (the parent of 6a4a18d9, CTRL-83 sim fairness / ABI 66) on its own ABI-65 wheel;
          unless $CTRL83_BASE_PYTHONPATH is set it is provisioned by tests/_base_tree.py;
  this:   $CTRL83_NEW_PYTHONPATH (default <repo>/src on the installed wheel, ABI 66 or later).
Every dump is EQUAL (tests/_base_tree.assert_flag_off_equal): feature names, fitted thresholds,
calibration token, resolved ctbr, every parsed argument the two trees share (the new --anchor-mass,
not passed, must resolve to 'true'), the provenance tokens, 40 steps of features, the Lamarckian
write-back digest after one short DAgger and the scorer rows. A second dump of this tree spells
--anchor-mass true out: equal again.
(The scorer-only D1/D3 options have no CLI: they are pinned in cargo, ctrl83_flag_off_pins.)

Run: PYTHONPATH=src python tests/controller_ctrl83_flag_off.py   (or python -m pytest tests/<this file>)
"""

from __future__ import annotations

import _dump_protocol as P  # tests/: the child->parent dump line (WNN-12)
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import controller_ctrl86_flag_off as H  # noqa: E402  the CTRL-86 harness (argv, shrink, dump)
from _base_tree import assert_flag_off_equal, base_pythonpath  # noqa: E402

VARIANTS = {"off": [], "anchor_true": ["--anchor-mass", "true"]}
NEW_KEYS = ("anchor_mass",)
# The ABI-65 tree: the parent of 6a4a18d9 (CTRL-83 sim fairness: design-model lag, --anchor-mass, ABI 66).
BASE_COMMIT = "5bec0045"
BASE_ABI = 65


def dump(variant: str) -> dict:
	H.VARIANTS = {variant: VARIANTS[variant]}
	H.NEW_KEYS = H.NEW_KEYS + NEW_KEYS
	d = H.dump(variant)
	args, ec = H._args(VARIANTS[variant])
	d["_anchor"] = repr((getattr(args, "anchor_mass", None), getattr(ec, "anchor_mass", None)))
	return d


def _dump_in(pythonpath: str, variant: str) -> dict:
	env = dict(os.environ, PYTHONPATH=pythonpath)
	r = subprocess.run([sys.executable, os.path.abspath(__file__), "--dump", variant], env=env,
	                   capture_output=True, text=True, cwd="/tmp")
	if r.returncode != 0:
		raise RuntimeError(f"{variant} @ {pythonpath}: rc={r.returncode}\n{r.stderr[-3000:]}")
	return P.decode_last_line(r.stdout)


def _new_pythonpath() -> str:
	return os.environ.get("CTRL83_NEW_PYTHONPATH", H._here())


def test_flag_off_is_abi65():
	base_pp = base_pythonpath("CTRL83_BASE_PYTHONPATH", BASE_COMMIT)
	old, new = _dump_in(base_pp, "off"), _dump_in(_new_pythonpath(), "off")
	assert old["_abi"] == BASE_ABI < new["_abi"], (old["_abi"], new["_abi"])
	assert old["_src"] != new["_src"], "both dumps imported the same source tree"
	assert set(old) == set(new)
	assert_flag_off_equal(old, new, f"off: ABI {old['_abi']} vs this tree (ABI {new['_abi']})")
	assert new["_anchor"] == "('true', 'true')", new["_anchor"]
	print(f"✓ flag off == ABI 65: names ({len(new['names'])}), thresholds ({len(new['thresholds'])}), token, ctbr, "
	      f"args ({len(new['args'])}), provenance, features ({len(new['features'])} steps), train digest "
	      f"{new['train_digest']}, scorer rows; --anchor-mass resolves to 'true'")


def test_anchor_true_spelled_out():
	off, spelled = _dump_in(_new_pythonpath(), "off"), _dump_in(_new_pythonpath(), "anchor_true")
	for key in H.BEHAVIOUR:
		assert spelled[key] == off[key], f"--anchor-mass true moved {key}"
	print("✓ --anchor-mass true: every behaviour key (provenance included) equal to flag off")


if __name__ == "__main__":
	if len(sys.argv) == 3 and sys.argv[1] == "--dump":
		import contextlib, io
		with contextlib.redirect_stdout(io.StringIO()):
			d = dump(sys.argv[2])
		print(P.encode(d))
		sys.exit(0)
	test_flag_off_is_abi65()
	test_anchor_true_spelled_out()
	print("\nCTRL-83: cf21 flag-off pin vs ABI 65 passed.")
