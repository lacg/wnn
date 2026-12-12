"""WNN-12 (scripts slice E): marker / cache readers find the .yaml and still read an unconverted legacy .json."""
import importlib.util
import json
import os
import sys


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from wnn.io import research_yaml as ry  # noqa: E402


def _script(name: str):
	spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", f"{name}.py"))
	mod = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(mod)
	return mod


def _markers(tmp_path):
	d = tmp_path / "experiments" / "x_markers"
	d.mkdir(parents=True)
	(d / "old.json").write_text(json.dumps({"tag": "old", "v": 1e-07}))
	ry.dump({"tag": "new", "v": 2.5}, d / "new.yaml")
	(d / "both.json").write_text(json.dumps({"tag": "both", "v": 0}))
	ry.dump({"tag": "both", "v": 1}, d / "both.yaml")
	return d


def test_marker_paths_and_rewrite(tmp_path):
	rs = _script("rescore_first_test_seed")
	d = _markers(tmp_path)
	paths = rs.marker_paths(str(tmp_path / "experiments" / "*_markers" / "*.yaml"))
	assert [os.path.basename(p) for p in paths] == ["both.yaml", "new.yaml", "old.json"]
	assert ry.load(paths[-1]) == {"tag": "old", "v": 1e-07}
	rs.rewrite_marker(paths[-1], {"tag": "old", "v": 3})
	assert not (d / "old.json").exists() and ry.load(d / "old.yaml") == {"tag": "old", "v": 3}


def test_stable_failure_ci_load_marker(tmp_path):
	_markers(tmp_path)
	sfc = _script("stable_failure_ci")
	assert sfc.load_marker(str(tmp_path), "old")["v"] == 1e-07
	assert sfc.load_marker(str(tmp_path), "both")["v"] == 1


def test_count_true_keys_cache_round_trip(tmp_path):
	ctk = _script("count_true_keys")
	legacy = tmp_path / "h743_keys.json"
	legacy.write_text(json.dumps({"b": {"true_keys": 2}, "a": {"true_keys": 1}}))
	cache = ctk.load_cache(str(tmp_path / "h743_keys.yaml"))
	assert cache == {"b": {"true_keys": 2}, "a": {"true_keys": 1}}
	ctk.save_cache(str(tmp_path / "h743_keys.yaml"), cache)
	assert list(ry.load(tmp_path / "h743_keys.yaml")) == ["a", "b"]
