"""WNN-12: the research YAML helper reads legacy JSON faithfully and round-trips data bit-exactly."""
import json
import math
import struct

import numpy as np
import pytest

from wnn.io import research_yaml as ry

FLOATS = [0.0, -0.0, 1.0, 1e-07, 1.5e300, -2.5e-300, 5e-324, 0.1, 1 / 3, 123456789.123456789,
          1e16, 1e22, 2.0 ** 63, float("inf"), float("-inf"), 3.141592653589793]


def _bits(x: float) -> bytes:
	return struct.pack("<d", x)


def test_float_round_trip_bit_exact():
	back = ry.loads(ry.dumps({"f": FLOATS}))["f"]
	assert [_bits(a) for a in back] == [_bits(b) for b in FLOATS]
	assert math.isnan(ry.loads(ry.dumps(float("nan"))))


def test_legacy_json_numbers_read_as_numbers():
	text = json.dumps({"a": 1e-07, "b": float("inf"), "c": float("-inf"), "d": 1.5e3, "e": 10 ** 20,
	                   "g": [1e5, -1E-5, 2.5E+10]})
	got = ry.loads(text)
	ref = json.loads(text)
	assert got == ref and all(type(got[k]) is type(ref[k]) for k in ref)
	assert ry.loads('{"n": NaN}')["n"] != ry.loads('{"n": NaN}')["n"]


def test_compact_json_and_escapes():
	text = json.dumps({"a": [1, 2, {"b": "xé\n\"y\""}], "k": None, "t": True}, separators=(",", ":"))
	assert ry.loads(text) == json.loads(text)
	assert ry.loads('{"s": "a\\/b\\u00e9"}') == {"s": "a/bé"}


def test_strings_that_look_like_numbers_stay_strings():
	obj = {"s": ["1e-07", "NaN", "Infinity", "yes", "on", "2026-12-11", "1:20", "0x1f", "", "null", "~", "---x"]}
	assert ry.loads(ry.dumps(obj)) == obj
	assert ry.loads(ry.dumps_line(obj)) == obj


def test_dates_stay_strings_when_unquoted():
	assert ry.loads("d: 2026-12-11") == {"d": "2026-12-11"}


def test_numpy_and_tuples_dump_as_plain_values():
	obj = {"a": np.float64(0.1), "b": np.int64(7), "c": np.arange(3, dtype=np.int32), "d": (1, 2),
	       "e": np.bool_(True), "f": np.float32(0.5), "g": np.array([[1.5, 2.5]])}
	assert ry.loads(ry.dumps(obj)) == {"a": 0.1, "b": 7, "c": [0, 1, 2], "d": [1, 2], "e": True, "f": 0.5,
	                                   "g": [[1.5, 2.5]]}


def test_keys_are_stringified_like_json():
	obj = {1: "a", 2.5: "b", True: "c", None: "d", np.int64(3): "e"}
	assert ry.loads(ry.dumps(obj)) == json.loads(json.dumps({1: "a", 2.5: "b", True: "c", None: "d", 3: "e"}))


def test_insertion_order_kept_and_sort_keys_optional():
	obj = {"z": 1, "a": 2, "m": {"y": 1, "b": 2}}
	assert list(ry.loads(ry.dumps(obj))) == ["z", "a", "m"]
	assert list(ry.loads(ry.dumps(obj, sort_keys=True))) == ["a", "m", "z"]


def test_no_aliases():
	shared = [1, 2]
	text = ry.dumps({"a": shared, "b": shared, "c": {"x": shared}})
	assert "&" not in text and "*" not in text


def test_dumps_line_is_one_line():
	obj = {"a": "x\ny", "b": [1, 2.5, None], "c": {"d": "e: f"}}
	line = ry.dumps_line(obj)
	assert "\n" not in line and ry.loads(line) == obj


def test_documents_and_legacy_fallback(tmp_path):
	legacy = tmp_path / "x.json"
	legacy.write_text(json.dumps({"v": 1e-07}))
	assert ry.load(tmp_path / "x.yaml") == {"v": 1e-07}
	assert ry.load(legacy) == {"v": 1e-07}
	written = ry.dump({"v": 2}, legacy)
	assert written == tmp_path / "x.yaml" and ry.load(legacy) == {"v": 2}
	ry.dump({"g": [1, 2]}, tmp_path / "z.yaml.gz")
	assert ry.load(tmp_path / "z.json.gz") == {"g": [1, 2]}
	assert ry.load_or(tmp_path / "missing.yaml", 7) == 7
	with pytest.raises(FileNotFoundError):
		ry.load(tmp_path / "missing.yaml")


def test_streams_legacy_then_yaml(tmp_path):
	(tmp_path / "r.jsonl").write_text("".join(json.dumps({"i": i}) + "\n" for i in range(3)))
	for i in range(3, 6):
		ry.append_record(tmp_path / "r.jsonl", {"i": i, "s": "---\nx", "l": [1, 2]}, lock=True)
	recs = list(ry.load_records(tmp_path / "r.yaml"))
	assert [r["i"] for r in recs] == list(range(6)) and recs[-1]["s"] == "---\nx"


def test_stream_torn_record(tmp_path):
	path = tmp_path / "t.yaml"
	ry.append_record(path, {"a": 1})
	with open(path, "a") as f:
		f.write("---\nb: [1, 2\n")
	assert list(ry.load_records(path, skip_bad=True)) == [{"a": 1}]
	with pytest.raises(ValueError):
		list(ry.load_records(path))


def test_yaml_path_names():
	assert str(ry.yaml_path("a/b.json")) == "a/b.yaml"
	assert str(ry.yaml_path("a/b.jsonl")) == "a/b.yaml"
	assert str(ry.yaml_path("a/b.json.gz")) == "a/b.yaml.gz"
	assert str(ry.yaml_path("a/b.v2.yaml")) == "a/b.v2.yaml"
	assert [str(p) for p in ry.legacy_paths("a/b.yaml.gz")] == ["a/b.json.gz", "a/b.jsonl.gz"]


def test_glob_prefers_yaml_and_keeps_unconverted_legacy(tmp_path):
	(tmp_path / "sub").mkdir()
	(tmp_path / "a.json").write_text("{}")
	(tmp_path / "a.yaml").write_text("{}")
	(tmp_path / "b.json").write_text("{}")
	(tmp_path / "c.jsonl").write_text("")
	(tmp_path / "sub" / "d.json").write_text("{}")
	names = [p.relative_to(tmp_path).as_posix() for p in ry.glob(tmp_path, "*.yaml")]
	assert names == ["a.yaml", "b.json", "c.jsonl"]
	deep = [p.relative_to(tmp_path).as_posix() for p in ry.glob(tmp_path, "**/*.yaml")]
	assert deep == ["a.yaml", "b.json", "c.jsonl", "sub/d.json"]


def test_str_and_int_enums_dump_their_values_like_json():
	"""deploy-1212: a str-Enum (tracker GenomeRole / TrackerStatus) dumped as 'GenomeRole.INIT' (str(enum)) — the
	dashboard API body and every canonical key took the enum's name instead of its value ('init', as json.dumps)."""
	import enum

	from wnn.dashboard_api.dashboard_yaml import DashboardYaml
	from wnn.io.canonical_key import canonical_key_text

	class Role(str, enum.Enum):
		INIT = "init"

	class Level(enum.IntEnum):
		HIGH = 3

	doc = {"role": Role.INIT, Role.INIT: [Role.INIT], "level": Level.HIGH}
	want = {"role": "init", "init": ["init"], "level": 3}
	assert json.loads(json.dumps(doc)) == want
	assert ry.loads(ry.dumps(doc)) == want
	assert DashboardYaml.decode(DashboardYaml.encode(doc)) == want
	assert canonical_key_text(doc) == canonical_key_text(want)
