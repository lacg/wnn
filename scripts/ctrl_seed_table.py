#!/usr/bin/env python3
"""THE controller tables — CLI shim (CTRL-124). The implementation moved to wnn.control_bench.tables (one compute path,
text + JSON renderers; the dashboard stores the JSON). Every flag and every printed byte is unchanged; --json prints the
dashboard document instead. Help: ctrl_seed_table.py --help."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wnn.control_bench.tables.cli import main  # noqa: E402

if __name__ == "__main__":
	main()
