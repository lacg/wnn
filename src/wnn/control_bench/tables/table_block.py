"""TableBlock: one table of a controller report as data (CTRL-124). The text renderer prints it exactly as
scripts/ctrl_seed_table.py printed it; the JSON renderer gives the dashboard {title, caption, groups, header, rows, notes}."""
from dataclasses import dataclass


@dataclass(frozen=True)
class TableBlock:
	style: str                    # "plain" (render_plain) | "box" (render_box) | "pair" (render_pair)
	header: tuple
	rows: tuple                   # body rows (box: the mean / all-(n) foot rows are moved below the body by the renderer)
	title: str = ""               # printed on its own line above the table when non-empty
	caption: tuple = ()           # lines printed after the title
	notes: tuple = ()             # lines printed after the table
	refs: tuple = ()              # box / pair: the reference rows on top
	tail: tuple = ()              # box: rows below a rule at the bottom
	seps: tuple = ()              # plain: row indexes preceded by a rule
	groups: tuple = ()            # plain: ((block name, first data column), ..) -> the group line + "│" columns
	lead: int = 2                 # plain with groups: label columns before the data columns
