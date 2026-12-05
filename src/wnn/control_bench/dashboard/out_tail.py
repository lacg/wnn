"""A flown run's .out as dashboard data (CTRL-124): the GA gen lines -> iterations, the stage-select STAGE TABLE ->
a table document. Format-coupled to phased_ga's prints by design; the stage table reuses probes/stage_table (the ONE
parser the bench already depends on). A parse miss degrades to "no chart", never a wrong metric (END metrics come
from the END line).

    [ControllerGA-Neurons] Gen 01/15: best=0.0000 (=), stable=71.20%, err=3.78°, ... | offspring: stable=69.80%, ...
        | 235.1s (offspring: 234.5s, 0.2 gen/s) [elapsed: 3.9m, ETA: 54.8m] | early-stop in ~6g (patience 0/3, ...)
"""
import re
from datetime import datetime, timedelta

from wnn.control_bench.probes import stage_table
from wnn.control_bench.tables.json_renderer import render_json
from wnn.control_bench.tables.report import Report
from wnn.control_bench.tables.table_block import TableBlock

GEN = re.compile(r"^\[ControllerGA-(\w+)\] Gen (\d+)/(\d+): best=([-\d.]+) .*?stable=([\d.]+)%, err=([\d.]+)°")
OFFSPRING = re.compile(r"\| offspring: stable=([\d.]+)%")
GEN_SECS = re.compile(r"\| ([\d.]+)s \(offspring")
PATIENCE = re.compile(r"\(patience ([\d.]+)/(\d+)")
TS_FMT = "%Y-%m-%dT%H:%M:%SZ"


def _num(rx, line, i=1, kind=float):
	m = rx.search(line)
	return kind(m.group(i)) if m else None


def gen_rows(text: str) -> list:
	"""[{stage, gen, gens, best, stable, err, offspring_stable, secs, patience, patience_max}] in print order."""
	rows = []
	for line in text.splitlines():
		m = GEN.match(line)
		if not m:
			continue
		rows.append({"stage": m.group(1).upper(), "gen": int(m.group(2)), "gens": int(m.group(3)), "best": float(m.group(4)),
			"stable": float(m.group(5)), "err": float(m.group(6)), "offspring_stable": _num(OFFSPRING, line),
			"secs": _num(GEN_SECS, line), "patience": _num(PATIENCE, line), "patience_max": _num(PATIENCE, line, 2, int)})
	return rows


def iterations(text: str, started: str) -> list:
	"""The gen rows as ImportIteration dicts: iteration_num = a global counter across stages; created_at = START + the
	cumulative gen seconds, strictly increasing (the dashboard orders iterations by created_at)."""
	t0 = datetime.strptime(started, TS_FMT)
	out, clock, last = [], 0.0, None
	for i, r in enumerate(gen_rows(text), start=1):
		clock += r["secs"] or 0.0
		at = t0 + timedelta(seconds=int(clock))
		at = max(at, last + timedelta(seconds=1)) if last else at
		last = at
		out.append({"iteration_num": i, "best_ce": r["best"], "best_accuracy": r["stable"], "avg_accuracy": r["offspring_stable"],
			"mean_attitude_error_deg": r["err"], "patience_counter": r["patience"], "patience_max": r["patience_max"],
			"elapsed_secs": r["secs"], "stage": r["stage"], "created_at": at.strftime(TS_FMT)})
	return out


STAGE_HEAD = ("candidate", "val stable %", "val err °", "val steady °", "fit", "p99 °", "R", "")


def stage_table_doc(text: str):
	"""The run's stage-select STAGE TABLE (VAL units: a selection read, never a report number) as a table document;
	None when the .out has none."""
	rows = stage_table.parse(text)
	if not rows:
		return None
	f = lambda v, fmt: "–" if v is None else fmt % v  # noqa: E731
	body = tuple((k, f(r["val_stable"], "%.1f"), f(r["val_err"], "%.2f"), f(r["val_steady"], "%.2f"), f(r["fit"], "%.4f"),
		f(r["p99"], "%.2f"), f(r["R"], "%.1f"), "HEADLINE" if r["headline"] else "") for k, r in rows.items())
	head = stage_table.headline(text)
	report = Report("stage_table")
	report.table(TableBlock(style="plain", header=STAGE_HEAD, rows=body, title="STAGE TABLE — stage-select on the VAL units",
		notes=("[stage-select] HEADLINE = %s" % (head or "?"), "VAL = a selection (tuning) read, never the report number")))
	return render_json(report)
