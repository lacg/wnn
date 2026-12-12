"""WNN-12 golden: every hash / cache key that hashed a json.dumps string keeps its exact bytes.

The expected values were captured with the PRE-WNN-12 code (json.dumps at each site) on 11/12/2026.
The test-cache key's own golden is tests/fixtures/test_cache_keys.json (tests/test_test_cache_key.py,
also read by the dashboard), the IDS-86 flag-off digest's is tests/ids86_flag_off_golden.json.
"""
import hashlib

import pytest

from wnn.io.canonical_key import canonical_key_bytes, canonical_key_text, canonical_sha1, canonical_sha256

# (site, value, sort_keys, separators, old json.dumps text, sha256 of it)
SITE_SHAPES = [
	("ids90 identity sha", {"flow": 1, "modes": {"val_cal": {"f1": 0.91, "fpr": 1e-07}}, "n": 3}, True, None,
	 '{"flow": 1, "modes": {"val_cal": {"f1": 0.91, "fpr": 1e-07}}, "n": 3}',
	 "5af67dbdcd0d4a6c9d38426a6774bbd6d56cfefdc3757b645d9aba1c2766306b"),
	("ids95 stratum fingerprint", {"stratum": "t1", "bits": [3, 5, 8], "score": 0.123456789, "anchors": None}, True,
	 None, '{"anchors": null, "bits": [3, 5, 8], "score": 0.123456789, "stratum": "t1"}',
	 "dc021d797e89390400a4ff1546de7876a127b5368e5e511055a2d4f565da35d9"),
	("ids95 combine cache key", [2, "max", [11, 12], [1, 2], {"b": 1}, [0.5], [7], "abcd"], False, None,
	 '[2, "max", [11, 12], [1, 2], {"b": 1}, [0.5], [7], "abcd"]',
	 "3dc28ec7a5b6a8411c11177e1c23d391526dc2b681f2ed0600209ec72543a9c1"),
	("ids57 payload sha", {"z": [1.5, float("inf")], "a": {"n": "x"}}, True, None,
	 '{"a": {"n": "x"}, "z": [1.5, Infinity]}',
	 "d373e27223ecb3b630fc6a58c5c354c3fa3fe072325a609255b2737d84e30d2d"),
	("ids89 t-graft genome hash", [[8, 9], [3, 4], [1, -1, 5]], False, None, "[[8, 9], [3, 4], [1, -1, 5]]",
	 "4091d23c267f1257f22abedf6e06676df076a0ad2848dea76f524893fcd7c0c8"),
]


@pytest.mark.parametrize("site,value,sort_keys,separators,text,sha", SITE_SHAPES, ids=[s[0] for s in SITE_SHAPES])
def test_canonical_text_and_hash_unchanged(site, value, sort_keys, separators, text, sha):
	assert canonical_key_text(value, sort_keys=sort_keys, separators=separators) == text
	assert canonical_key_bytes(value, sort_keys=sort_keys, separators=separators) == text.encode()
	assert canonical_sha256(value, sort_keys=sort_keys, separators=separators) == sha
	assert canonical_sha1(value, sort_keys=sort_keys) == hashlib.sha1(text.encode()).hexdigest()


def test_test_cache_key_canon_value_unchanged():
	from wnn.ram.experiments.test_cache_key import canon_value
	assert canon_value({"b": [1, 2.5, None], "a": {"z": True}}) == '{"a":{"z":true},"b":[1,2.5,null]}'


def test_genome_config_hash_unchanged():
	from wnn.ram.experiments.data_layer import GenomeConfig, TierConfig
	g = GenomeConfig(tiers=[TierConfig(0, 100, 15, 20), TierConfig(1, 400, 10, 12)])
	assert g.compute_hash() == "49b8d9ffb2cf8875"


@pytest.mark.parametrize("spec,tag", [
	("mocap", "+pos-mocap-087307d6"),
	("flow", "+pos-flow-0480e054"),
	("1,0.002,0.001,0.0005,0.01,0.02,0.0,0.0,0.0,0.0,0.0", "+pos-custom-7d76f7b8"),
])
def test_pos_sensor_cache_tag_unchanged(monkeypatch, spec, tag):
	from wnn.control_bench.scoring import stress_cells
	monkeypatch.setenv("ALLIN_POS_SENSOR", spec)
	assert stress_cells.pos_sensor_tag() == tag
