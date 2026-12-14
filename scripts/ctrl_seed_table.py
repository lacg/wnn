#!/usr/bin/env python3
"""THE controller tables — CLI shim (CTRL-124). The implementation moved to wnn.control_bench.tables (one compute path,
text + YAML renderers; the dashboard stores the YAML). Every flag and every printed byte is unchanged; --yaml prints the
dashboard document instead (WNN-17: was --json). Help: ctrl_seed_table.py --help."""
import os
import sys
from pathlib import Path

VENV_PY = Path("/Users/lacg/wnn/wnn/bin/python")


def _bootstrap() -> None:
	"""WNN-12: the caches are YAML (wnn.io, libyaml). The tick runs this with the system python3, which has neither:
	re-run under the wnn venv, with this checkout's src first on sys.path."""
	sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
	try:
		import yaml  # noqa: F401
	except ImportError:
		os.execv(str(VENV_PY), [str(VENV_PY), *sys.argv])


if __name__ == "__main__":
	_bootstrap()
	from wnn.control_bench.tables.cli import main
	main()
