"""The YAML renderer of a controller Report (CTRL-124; YAML since WNN-17, NO JSON): the document the dashboard stores in
flow_reports and its generic report-table component draws. Same TableBlocks as the text renderer, so the same numbers by
construction. report_doc() builds the document (plain dicts / lists / strings), render_yaml() encodes it (wnn.io
research YAML):

  {kind, blocks: [{type: text, text} | {type: table, style, title, caption, groups:
   [{name, start, span}], header, rows, row_kinds, rules, notes}]}

rows are in printed order; row_kinds tags each row ref / body / foot / tail; rules = row indexes preceded by a rule.
"""
from wnn.control_bench.tables.report import Report
from wnn.control_bench.tables.table_block import TableBlock
from wnn.control_bench.tables.text_renderer import box_order
from wnn.io import research_yaml as ry


def _groups(t: TableBlock) -> list:
	starts = sorted((t.lead + k, name) for name, k in t.groups)
	ends = [s for s, _ in starts[1:]] + [len(t.header)]
	return [{"name": name, "start": s, "span": e - s} for (s, name), e in zip(starts, ends)]


def _sections(t: TableBlock) -> list:
	"""[(kind, rows), ..] in printed order."""
	if t.style == "box":
		body, foot = box_order([list(r) for r in t.rows])
		return [("ref", list(t.refs)), ("body", body), ("foot", foot), ("tail", list(t.tail))]
	return [("ref", list(t.refs)), ("body", list(t.rows))]


def _rows_and_rules(t: TableBlock) -> tuple:
	rows, kinds, rules = [], [], []
	for kind, part in _sections(t):
		if part and rows and t.style == "box":
			rules.append(len(rows))
		rows += [[str(c) for c in r] for r in part]
		kinds += [kind] * len(part)
	if t.style == "plain":
		rules = sorted(t.seps)
	return rows, kinds, rules


def table_doc(t: TableBlock) -> dict:
	rows, kinds, rules = _rows_and_rules(t)
	return {"type": "table", "style": t.style, "title": t.title, "caption": list(t.caption), "groups": _groups(t),
		"header": [str(h) for h in t.header], "rows": rows, "row_kinds": kinds, "rules": rules, "notes": list(t.notes)}


def report_doc(report: Report) -> dict:
	"""The report as the dashboard document (plain data; the encoding is render_yaml's)."""
	blocks = [table_doc(b) if isinstance(b, TableBlock) else {"type": "text", "text": b} for b in report.blocks]
	return {"kind": report.kind, "blocks": blocks}


def render_yaml(report: Report) -> str:
	"""The dashboard document as one YAML document (text, newline-terminated)."""
	return ry.dumps(report_doc(report))
