"""The hourly tick's changed rows of the one controller table (scripts/ctrl_changed_rows.py)."""
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("ctrl_changed_rows", Path(__file__).resolve().parents[1] / "scripts" / "ctrl_changed_rows.py")
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def write(path, *rows):
	body = [f"{'arm':10}  n  succ %  │  succ %", "─" * 30, *(f"{a:10}  {n}  {h}  │  {f}" for a, n, h, f in rows)]
	path.write_text("\n".join(["THE controller table", "  HOLD 10 s", *body, "a note"]))
	return str(path)


def test_only_a_changed_a_new_and_a_gone_row_are_named(tmp_path):
	old = write(tmp_path / "o", ("same", 1, " 99.0", "98.0"), ("grew", 1, " 97.0", "96.0"), ("left", 1, " 95.0", "94.0"))
	new = write(tmp_path / "n", ("same", 1, "99.0", "98.0"), ("grew", 2, " 97.5", "96.0"), ("came", 1, " 93.0", "92.0"))
	hold, fig8 = M.changed(old, new).split("\n\n")
	assert hold.startswith("no longer shown: left\nHOLD 10 s\narm") and "97.5" in hold and "93.0" in hold and "same" not in hold
	assert [x.split() for x in fig8.splitlines()[2:]] == [["grew", "96.0"], ["came", "92.0"]]


def test_a_failed_read_is_an_error_not_an_empty_answer(tmp_path):
	(tmp_path / "n").write_text("Traceback")
	with pytest.raises(SystemExit, match="Traceback"):
		M.changed(str(tmp_path / "o"), str(tmp_path / "n"))
