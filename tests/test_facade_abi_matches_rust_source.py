"""Each Python facade's EXPECTED_ABI equals its crate's `pub const ABI_VERSION` in source.

Feature tests pin `installed == EXPECTED_ABI >= <feature ABI>` (the convention of
controller_ctrl89/92_flag_off); this test closes the remaining gap: a Rust ABI bump
whose facade was not bumped (or vice versa) in the same tree. Pure source read — no
wheel, no GPU.
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ACCEL = ROOT / "src" / "wnn" / "ram" / "strategies" / "accelerator"


def _rust_abi(lib_rs: Path) -> int:
	m = re.search(r"^pub const ABI_VERSION: u32 = (\d+);", lib_rs.read_text(), re.M)
	assert m, f"no ABI_VERSION const in {lib_rs}"
	return int(m.group(1))


def _facade_abi(py: Path) -> int:
	m = re.search(r"^EXPECTED_ABI = (\d+)", py.read_text(), re.M)
	assert m, f"no EXPECTED_ABI in {py}"
	return int(m.group(1))


@pytest.mark.parametrize("facade, lib_rs", [
	("src/wnn/accel.py", ACCEL / "lib.rs"),
	("src/wnn/control/_accel.py", ACCEL / "controller" / "lib.rs"),
], ids=["worker", "controller"])
def test_facade_expected_abi_matches_rust_const(facade, lib_rs):
	assert _facade_abi(ROOT / facade) == _rust_abi(lib_rs)
