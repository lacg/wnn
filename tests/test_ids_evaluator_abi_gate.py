"""Plane WNN-3 #1: the IDS evaluator must reach ram_accelerator ONLY through the ABI-gated facade
(wnn.accel.require_accel), so a stale wheel fails loudly instead of running a flow."""
import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src/wnn/ram/architecture/ids_evaluator.py"


def test_no_bare_ram_accelerator_import():
	tree = ast.parse(SRC.read_text())
	bare = [n.lineno for n in ast.walk(tree)
		if (isinstance(n, ast.Import) and any(a.name == "ram_accelerator" for a in n.names))
		or (isinstance(n, ast.ImportFrom) and n.module == "ram_accelerator")]
	assert bare == [], f"bare `import ram_accelerator` at lines {bare}: use wnn.accel.require_accel()"


def test_require_accel_raises_on_a_stale_wheel(monkeypatch):
	import wnn.accel as accel
	monkeypatch.setattr(accel, "_accel", None)
	monkeypatch.setattr(accel, "_import_error", RuntimeError("ram_accelerator ABI mismatch: installed=1, expected=33"))
	with pytest.raises(ImportError, match="ABI mismatch"):
		accel.require_accel()
