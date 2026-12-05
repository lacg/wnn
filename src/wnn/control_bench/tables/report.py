"""Report: a controller table read as an ordered list of blocks (text lines and TableBlocks), CTRL-124. ONE compute
path builds it; text_renderer prints it byte-identically to the old script, json_renderer serves the dashboard."""
from wnn.control_bench.tables.table_block import TableBlock


class Report:
	def __init__(self, kind: str):
		self.kind = kind          # "all-in" | "track" | "seeds" (the runs.log per-seed tables)
		self.blocks = []

	def text(self, line: str) -> None:
		"""One printed line ('' = the blank line of a bare print())."""
		self.blocks.append(line)

	def table(self, block: TableBlock) -> None:
		self.blocks.append(block)

	def tables(self) -> list:
		return [b for b in self.blocks if isinstance(b, TableBlock)]
