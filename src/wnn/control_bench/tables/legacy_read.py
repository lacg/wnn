"""The runs.log per-seed tables (END lines, no experiment cache): the M | Y | D box and the B | F pair (moved from
scripts/ctrl_seed_table.py main, CTRL-124)."""
from pathlib import Path

from wnn.control_bench.tables.formatting import parse_seeds
from wnn.control_bench.tables.report import Report
from wnn.control_bench.tables.run_index import load_cells, lookup, parse_log
from wnn.control_bench.tables.seed_rows import build_rows, build_rows_arms, header
from wnn.control_bench.tables.table_block import TableBlock
from wnn.control_bench.tables.table_options import TableOptions

LEGEND = "f = flying (START logged, no END yet) · v = voided (stopped, .out moved to ctrl48/void) · – = not flown"


def order_line(style: str, seeds: list, labels: list) -> str:
	order = ("seeds: " + " | ".join("s%d" % x for x in seeds) + "   (every cell lists the seeds in this order, then the arm's own mean μ / total Σ;") if style == "arms" else ("arms: " + " | ".join(labels) + "   (every cell lists the arms in this order;")
	return order + " fails = count, /3500 per seed; (tb) = tie-breakers only: cells = stored cells of the published winner, min = wall minutes)"


def build_seeds(o: TableOptions) -> Report:
	arms = [tuple(x.split("=", 1)) for x in o.arm]
	ends, starts, minutes = parse_log(Path(o.log).read_text(errors="replace").splitlines())
	seeds = parse_seeds(o.seeds)
	shown = {lookup(p, s, ends, starts)[0] for _, p in arms for s in seeds} - {None}
	log = (ends, starts, minutes, load_cells(shown), None)
	labels = [lab for lab, _ in arms]
	pairs = [tuple(labels.index(x) for x in d.split(":")) for d in o.delta]
	h = header(labels, o.style, pairs)
	rows = build_rows_arms(arms, seeds, log) if o.style == "arms" else build_rows(arms, seeds, log, o.style, pairs)
	pad = len(h) - 6
	refs = [[lab] + v.split(",") + [""] * pad for lab, v in (r.split("=", 1) for r in o.ref)]
	report = Report("seeds")
	report.table(TableBlock(style="pair" if o.style == "pair" else "box", header=tuple(h), rows=tuple(rows),
		title=order_line(o.style, seeds, labels), refs=tuple(refs), notes=(LEGEND,)))
	return report
