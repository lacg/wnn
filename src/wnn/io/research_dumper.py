"""ResearchDumper: the libyaml safe dumper with json.dump's data semantics.

- numpy scalars / arrays, tuples and dict/list/str/int/float subclasses dump as their plain values
- mapping keys are stringified exactly as json.dumps did (1 -> '1', True -> 'true', None -> 'null'),
  so a reader that indexes d[str(seed)] keeps working
- floats round-trip bit-exactly (repr); inf / nan dump as .inf / .nan
- no anchors / aliases; block mappings, flow style only for lists of scalars (compact arrays)
- a multi-line string is a literal block ('|'), double-quoted in a one-line dump
- a string the loader's JSON-float rule would read as a number ('1e-07', 'NaN') is quoted
"""
import numpy as np
import yaml

from wnn.io.research_loader import FLOAT_TAG, JSON_FLOAT, JSON_FLOAT_FIRST

MAP_TAG = "tag:yaml.org,2002:map"
SEQ_TAG = "tag:yaml.org,2002:seq"
SCALARS = (str, int, float, bool, type(None), np.generic)


def json_key(key) -> str:
	"""The key text json.dumps would have written."""
	if isinstance(key, str):
		return str.__str__(key)   # a str-Enum key -> its value, as json.dumps (str(key) would give 'Cls.NAME')
	if isinstance(key, (bool, np.bool_)):
		return "true" if key else "false"
	if key is None:
		return "null"
	if isinstance(key, (int, np.integer)):
		return str(int(key))
	if isinstance(key, (float, np.floating)):
		return _json_float_key(float(key))
	raise TypeError(f"keys must be str, int, float, bool or None, not {type(key).__name__}")


def _json_float_key(value: float) -> str:
	if value != value:
		return "NaN"
	if value in (float("inf"), float("-inf")):
		return "Infinity" if value > 0 else "-Infinity"
	return float.__repr__(value)


def _represent_int(dumper, value) -> yaml.Node:
	return dumper.represent_bool(value) if isinstance(value, bool) else dumper.represent_int(int(value))


class ResearchDumper(yaml.CSafeDumper):
	"""CSafeDumper with the representers above."""

	def ignore_aliases(self, data) -> bool:
		return True

	def represent_json_dict(self, data) -> yaml.Node:
		return self.represent_mapping(MAP_TAG, {json_key(k): v for k, v in data.items()})

	def represent_json_list(self, data) -> yaml.Node:
		items = list(data)
		flow = bool(items) and all(isinstance(v, SCALARS) for v in items)
		return self.represent_sequence(SEQ_TAG, items, flow_style=True if flow else None)

	def represent_text(self, data) -> yaml.Node:
		"""A multi-line string: a literal block in a block dump, double-quoted in a one-line (flow) dump."""
		text = str.__str__(data)   # a str subclass (str-Enum: GenomeRole.INIT) dumps its VALUE ('init'), as json.dumps did
		style = None
		if "\n" in text or "\r" in text:
			style = '"' if self.default_flow_style is True else "|"
		return self.represent_scalar("tag:yaml.org,2002:str", text, style=style)

	def represent_ndarray(self, data) -> yaml.Node:
		return self.represent_data(data.tolist())

	def represent_np_scalar(self, data) -> yaml.Node:
		return self.represent_data(data.item())

	@classmethod
	def configure(cls) -> None:
		cls.add_implicit_resolver(FLOAT_TAG, JSON_FLOAT, JSON_FLOAT_FIRST)
		for kind in (dict, list, tuple):
			rep = cls.represent_json_dict if kind is dict else cls.represent_json_list
			cls.add_representer(kind, rep)
			cls.add_multi_representer(kind, rep)
		cls.add_representer(str, cls.represent_text)
		cls.add_multi_representer(str, cls.represent_text)
		cls.add_multi_representer(int, _represent_int)
		cls.add_multi_representer(float, lambda d, v: d.represent_float(float(v)))
		cls.add_multi_representer(np.generic, cls.represent_np_scalar)
		cls.add_representer(np.ndarray, cls.represent_ndarray)


ResearchDumper.configure()
