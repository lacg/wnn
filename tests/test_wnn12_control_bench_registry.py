"""WNN-12: the run registry is a YAML stream; a legacy runs.jsonl is read first, appends go to runs.yaml."""
import json

from wnn.control_bench.registry.run_registry import RunRegistry, init
from wnn.io import research_yaml as ry


def test_legacy_jsonl_then_yaml_last_wins(tmp_path):
	legacy = tmp_path / "runs.jsonl"
	legacy.write_text(json.dumps(dict(kind="arm", arm="A", tag="a_s{s}", seeds=[1, 2], source="t", utc="x")) + "\n")
	reg = RunRegistry(legacy)
	assert reg.tag("A", 2) == "a_s2"
	assert reg.ensure_seed("A", 2, "a82_s2", "t")
	assert (tmp_path / "runs.yaml").exists() and legacy.read_text().count("\n") == 1
	assert RunRegistry(tmp_path / "runs.yaml").tag("A", 2) == "a82_s2"
	assert not reg.ensure_seed("A", 2, "a82_s2", "t")


def test_init_copies_seed_records_once(tmp_path):
	seed = tmp_path / "seed.jsonl"
	seed.write_text(json.dumps(dict(kind="arm", arm="B", tag="b_s{s}", seeds=[1], source="t", utc="x")) + "\n")
	init(tmp_path / "reg" / "runs.yaml", seed)
	assert list(ry.load_records(tmp_path / "reg" / "runs.yaml"))[0]["arm"] == "B"
