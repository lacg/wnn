"""wnn.control_bench.tables: THE controller tables (CTRL-124, promoted from scripts/ctrl_seed_table.py). One compute
path (build_report -> Report of text lines + TableBlocks), two renderers: render_text (byte-identical to the old script,
the tick and every readout) and render_yaml (the dashboard's flow_reports documents, YAML since WNN-17). scripts/ctrl_seed_table.py is a
CLI shim over tables.cli."""
