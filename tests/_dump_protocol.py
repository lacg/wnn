"""Child -> parent line protocol of the cross-tree harnesses (flag-off pins, --dump children), WNN-12.

The child prints ONE line (encode) and the parent parses the last stdout line (decode). Both sides are
one-line flow YAML through wnn.io.research_yaml. A flag-off pin runs its child on an OLD src tree (the
base ABI) that predates wnn.io: that child falls back to its legacy one-line JSON, which decode still
reads (JSON is YAML). The fallback is the only json here and only ever runs on a pre-WNN-12 tree.
"""


def encode(obj) -> str:
	try:
		from wnn.io.research_yaml import dumps_line
	except ImportError:  # WNN-12 exempt: a pre-WNN-12 base tree has no wnn.io
		import json
		return json.dumps(obj)
	return dumps_line(obj)


def decode(text: str):
	try:
		from wnn.io.research_yaml import loads
	except ImportError:  # WNN-12 exempt: a pre-WNN-12 base tree has no wnn.io
		import json
		return json.loads(text)
	return loads(text)


def decode_last_line(stdout: str):
	"""The child's dump: the last line of its stdout."""
	return decode(stdout.strip().splitlines()[-1])
