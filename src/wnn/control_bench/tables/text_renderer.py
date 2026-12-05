"""The text renderer of a controller Report: byte-identical to what scripts/ctrl_seed_table.py printed before
CTRL-124 (render_pair / render_box / render_plain / with_blocks moved verbatim)."""
from wnn.control_bench.tables.report import Report
from wnn.control_bench.tables.table_block import TableBlock


def render_pair(h, rows, refs):
	allr = [h] + refs + rows
	w = [max(len(r[i]) for r in allr) for i in range(len(h))]
	fmt = lambda r: " | ".join(r[i].ljust(w[i]) for i in range(len(h))).rstrip()  # noqa: E731
	return "\n".join([fmt(h)] + [fmt(r) for r in refs] + [fmt(r) for r in rows])


def box_order(rows):
	"""(body, foot): the mean / all-(n) rows go below the body (render_box's layout)."""
	foot = [r for r in rows if r[0].startswith(("mean", "all ("))]
	return [r for r in rows if r not in foot], foot


def render_box(h, rows, refs, tail=()):
	allr = [h] + refs + rows + list(tail)
	w = [max(len(r[i]) for r in allr) + 2 for i in range(len(h))]
	rule = lambda l, m, r, ch="─": l + m.join(ch * x for x in w) + r  # noqa: E731
	line = lambda r: "│" + "│".join((" " + r[i]).ljust(w[i]) if i == 0 else r[i].center(w[i]) for i in range(len(h))) + "│"  # noqa: E731
	out = [rule("┌", "┬", "┐"), line(h), rule("├", "┼", "┤")]
	if refs:
		out += [line(r) for r in refs] + [rule("╞", "╪", "╡", "═")]
	body, foot = box_order(rows)
	out += [line(r) for r in body]
	if foot:
		out += [rule("├", "┼", "┤")] + [line(r) for r in foot]
	if tail:
		out += [rule("├", "┼", "┤")] + [line(r) for r in tail]
	out.append(rule("└", "┴", "┘"))
	return "\n".join(out)


def with_blocks(h, rows, groups, lead=2):
	"""CTRL-114: insert a '│' column before every block but the first (groups = ((name, first data column), ..), data
	columns counted after `lead` label columns) and return (header, rows, group line) — the group line names each block
	above its columns."""
	starts = {k: name for name, k in groups}
	cut = sorted(i for i in starts if i > 0)
	ins = lambda r: [x for j, v in enumerate(r) for x in ((["│"] if j - lead in cut else []) + [v])]  # noqa: E731
	h2, rows2 = ins(h), [ins(r) for r in rows]
	w = [max(len(str(r[i])) for r in [h2] + rows2) for i in range(len(h2))]
	col = lambda k: k + lead + sum(1 for c in cut if c <= k)  # noqa: E731
	pos = [sum(w[:i]) + 2 * i for i in range(len(w))]
	group = ""
	for k, name in sorted(starts.items()):
		group = group.ljust(pos[col(k)]) + name
	return h2, rows2, group.rstrip()


def render_plain(h, rows, seps=()):
	w = [max(len(str(r[i])) for r in [h] + rows) for i in range(len(h))]
	line = lambda r: "  ".join(str(r[i]).ljust(w[i]) if i < 2 else str(r[i]).rjust(w[i]) for i in range(len(h))).rstrip()  # noqa: E731
	out = [line(h), "─" * len(line(h))]
	for k, r in enumerate(rows):
		if k in seps:
			out.append("─" * len(line(h)))
		out.append(line(r))
	return "\n".join(out)


def table_lines(t: TableBlock) -> list:
	"""The printed lines of one table: title, caption, [group line], the table, notes."""
	out = ([t.title] if t.title else []) + list(t.caption)
	h, rows = list(t.header), [list(r) for r in t.rows]
	if t.style == "plain" and t.groups:
		h, rows, group = with_blocks(h, rows, t.groups, t.lead)
		out.append(group)
	if t.style == "plain":
		out.append(render_plain(h, rows, t.seps))
	elif t.style == "box":
		out.append(render_box(h, rows, [list(r) for r in t.refs], [list(r) for r in t.tail]))
	else:
		out.append(render_pair(h, rows, [list(r) for r in t.refs]))
	return out + list(t.notes)


def render_text(report: Report) -> str:
	"""Every block as printed lines, each ended by a newline (exactly the old print() calls)."""
	lines = []
	for b in report.blocks:
		lines += table_lines(b) if isinstance(b, TableBlock) else [b]
	return "".join(line + "\n" for line in lines)
