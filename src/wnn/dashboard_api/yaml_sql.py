"""YamlSql: SQL over the dashboard DB's YAML text columns (WNN-13).

flows.config_json, test_summaries.threshold_metadata, genomes.tiers_json, ... hold YAML text since
WNN-13, so SQLite's json_extract / json_set / json_each no longer read them (malformed JSON). This
registers YAML twins on a sqlite3 connection, with json_extract's path syntax ('$.params.seed') and
result types (bool -> 1/0, a mapping/list -> one-line YAML text, a missing key -> NULL):

	con = YamlSql.register(sqlite3.connect(f"file:{DB}?mode=ro", uri=True))
	con.execute("select id from flows where yaml_extract(config_json, '$.params.seed') = 3")
	con.execute("update flows set config_json = yaml_set(config_json, '$.params.ids_split', 'random_3way') ...")
	(yaml_set takes several path/value pairs, like json_set; SQL has no boolean: pass 1/0)

Legacy JSON rows still parse (JSON is a YAML subset), so a query works before, during and after the
row migration. For shell scripts that used the sqlite3 CLI:

	python -m wnn.dashboard_api.yaml_sql [-header] [-separator '|'] DB ["SQL"]   (SQL from stdin if absent)

prints rows like `sqlite3` list mode. A plain LIKE on YAML text is fine for a top-level-unique key:
`config_json not like '%architecture_type: controller%'` (serde_norway / research_yaml write `key: value`).
"""
from __future__ import annotations

import sqlite3
import sys
from functools import lru_cache
from typing import Any, Optional

from wnn.io import research_yaml as ry


class YamlSql:
	"""yaml_extract(text, path) / yaml_set(text, path, value) for one sqlite3 connection."""

	PARSE_CACHE = 512

	def __init__(self):
		self._parse = lru_cache(maxsize=self.PARSE_CACHE)(self._parse_text)

	@staticmethod
	def register(con: sqlite3.Connection) -> sqlite3.Connection:
		"""Add yaml_extract / yaml_set to `con` (deterministic) and return it."""
		funcs = YamlSql()
		con.create_function("yaml_extract", 2, funcs.extract, deterministic=True)
		con.create_function("yaml_set", -1, funcs.set_value, deterministic=True)
		return con

	@staticmethod
	def connect(db: str, read_only: bool = True) -> sqlite3.Connection:
		"""A connection with the YAML functions; `db` is a path or a file: URI."""
		uri = db if db.startswith("file:") else f"file:{db}{'?mode=ro' if read_only else ''}"
		return YamlSql.register(sqlite3.connect(uri, uri=True))

	@staticmethod
	def _parse_text(text: str) -> Any:
		try:
			return ry.loads(text)
		except ry.YAMLError:
			return None

	@staticmethod
	def _keys(path: str) -> list[str]:
		if path == "$":
			return []
		if not path.startswith("$."):
			raise ValueError(f"yaml path must be '$' or '$.a.b', got {path!r}")
		return path[2:].split(".")

	@staticmethod
	def _sql_value(value: Any) -> Any:
		if isinstance(value, bool):
			return int(value)
		if isinstance(value, (dict, list)):
			return ry.dumps_line(value)
		return value

	def extract(self, text: Optional[str], path: str) -> Any:
		"""json_extract over YAML text."""
		if text is None:
			return None
		node = self._parse(text)
		for key in self._keys(path):
			if not isinstance(node, dict) or key not in node:
				return None
			node = node[key]
		return self._sql_value(node)

	def set_value(self, text: Optional[str], *pairs: Any) -> Optional[str]:
		"""json_set over YAML text: yaml_set(doc, path1, value1[, path2, value2 ...]) -> the document
		with each path set (parents created), as YAML."""
		if not pairs or len(pairs) % 2:
			raise ValueError("yaml_set(doc, path, value[, path, value ...])")
		doc = ry.loads(text) if text else {}
		for path, value in zip(pairs[::2], pairs[1::2]):
			doc = self._set_one(doc, self._keys(path), value)
		return ry.dumps(doc)

	@staticmethod
	def _set_one(doc: Any, keys: list[str], value: Any) -> Any:
		if not keys:
			return value
		node = doc
		for key in keys[:-1]:
			node = node.setdefault(key, {})
		node[keys[-1]] = value
		return doc


def _statements(sql: str) -> list[str]:
	out, buf = [], ""
	for piece in sql.split(";"):
		buf += piece + ";"
		if sqlite3.complete_statement(buf):
			if buf.strip(" \t\n;"):
				out.append(buf)
			buf = ""
	if buf.strip(" \t\n;"):
		out.append(buf)
	return out


def _cell(value: Any) -> str:
	if value is None:
		return ""
	if isinstance(value, float):
		return "%.15g" % value
	return str(value)


def main(argv: list[str]) -> int:
	"""sqlite3-CLI-like runner with the YAML functions (list mode)."""
	header, sep, args = False, "|", list(argv)
	while args and args[0].startswith("-"):
		flag = args.pop(0)
		if flag == "-header":
			header = True
		elif flag == "-separator":
			sep = args.pop(0)
		else:
			raise SystemExit(f"unsupported flag {flag}")
	db = args.pop(0)
	sql = args[0] if args else sys.stdin.read()
	con = YamlSql.connect(db, read_only=False)
	for stmt in _statements(sql):
		cur = con.execute(stmt)
		if cur.description:
			if header:
				print(sep.join(d[0] for d in cur.description))
			for row in cur:
				print(sep.join(_cell(v) for v in row))
	con.commit()
	return 0


if __name__ == "__main__":
	sys.exit(main(sys.argv[1:]))
