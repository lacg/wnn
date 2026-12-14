"""WNN-12 / WNN-14 golden: the canonical YAML key serializer that replaced json.dumps at every hash /
cache-key site. The keys changed ON PURPOSE (Luiz 11/12/2026); each row pins the NEW text and hash and
keeps the OLD json.dumps text and hash beside it (captured on the pre-WNN-12 code) for
scripts/wnn14_key_map.py and the WNN-14 re-score.
"""
import hashlib
import json

import pytest

from wnn.io.canonical_key import canonical_key_bytes, canonical_key_text, canonical_sha1, canonical_sha256

# (site, value, NEW canonical text, NEW sha256, OLD json.dumps kwargs, OLD sha256)
SITES = [
	("ids90 identity sha", {"flow": 1, "modes": {"val_cal": {"f1": 0.91, "fpr": 1e-07}}, "n": 3},
	 "{flow: 1, modes: {val_cal: {f1: 0.91, fpr: 1.0e-07}}, n: 3}",
	 "4bf152f9884ecac60c3f112fac995dec1fb4ca523acd3fd5d95ec41d16b5f6ce",
	 dict(sort_keys=True), "5af67dbdcd0d4a6c9d38426a6774bbd6d56cfefdc3757b645d9aba1c2766306b"),
	("ids95 stratum fingerprint", {"stratum": "t1", "bits": [3, 5, 8], "score": 0.123456789, "anchors": None},
	 "{anchors: null, bits: [3, 5, 8], score: 0.123456789, stratum: t1}",
	 "b0d5780e4ec078afbbf6f2e3493ac2c56b7125a42a112a756cf5fbd7ab79d710",
	 dict(sort_keys=True), "dc021d797e89390400a4ff1546de7876a127b5368e5e511055a2d4f565da35d9"),
	("ids95 combine cache key", [2, "max", [11, 12], [1, 2], {"b": 1}, [0.5], [7], "abcd"],
	 "[2, max, [11, 12], [1, 2], {b: 1}, [0.5], [7], abcd]",
	 "3045b9cd8c19ffb4b73b0fdc2ca9f08e0e75edec00b79154cce7ac9749a17bd5",
	 dict(), "3dc28ec7a5b6a8411c11177e1c23d391526dc2b681f2ed0600209ec72543a9c1"),
	("ids57 payload sha", {"z": [1.5, float("inf")], "a": {"n": "x"}},
	 "{a: {n: x}, z: [1.5, .inf]}",
	 "44137d77800a623271ee296e22f0d6891a6d351c91f09957dfd75ee20137a6cb",
	 dict(sort_keys=True), "d373e27223ecb3b630fc6a58c5c354c3fa3fe072325a609255b2737d84e30d2d"),
	("ids89 t-graft genome hash (unchanged: a list of ints prints the same)", [[8, 9], [3, 4], [1, -1, 5]],
	 "[[8, 9], [3, 4], [1, -1, 5]]",
	 "4091d23c267f1257f22abedf6e06676df076a0ad2848dea76f524893fcd7c0c8",
	 dict(), "4091d23c267f1257f22abedf6e06676df076a0ad2848dea76f524893fcd7c0c8"),
	("GenomeConfig.compute_hash tiers",
	 [{"tier": 0, "clusters": 100, "neurons": 15, "bits": 20}, {"tier": 1, "clusters": 400, "neurons": 10, "bits": 12}],
	 "[{bits: 20, clusters: 100, neurons: 15, tier: 0}, {bits: 12, clusters: 400, neurons: 10, tier: 1}]",
	 "8896773b2cdac3a1fc5093ad4a0efda3073dec6a10ac39e43a0ac5575deba522",
	 dict(sort_keys=True), None),
]


@pytest.mark.parametrize("site,value,text,sha,old_kwargs,old_sha", SITES, ids=[s[0] for s in SITES])
def test_new_canonical_key(site, value, text, sha, old_kwargs, old_sha):
	assert canonical_key_text(value) == text
	assert canonical_key_bytes(value) == text.encode()
	assert canonical_sha256(value) == sha
	assert canonical_sha1(value) == hashlib.sha1(text.encode()).hexdigest()
	if old_sha is not None:
		assert hashlib.sha256(json.dumps(value, **old_kwargs).encode()).hexdigest() == old_sha


def test_key_is_insertion_order_independent_and_one_line():
	a = {"b": 1, "a": [1.5, "x\ny"], "c": {"z": None, "y": 1e-300}}
	b = {"c": {"y": 1e-300, "z": None}, "a": [1.5, "x\ny"], "b": 1}
	assert canonical_key_text(a) == canonical_key_text(b) and "\n" not in canonical_key_text(a)


def test_test_cache_key_canon_value():
	from wnn.ram.experiments.test_cache_key import canon_value
	assert canon_value({"b": [1, 2.5, None], "a": {"z": True}}) == "{a: {z: true}, b: [1, 2.5, null]}"


def test_genome_config_hash():
	from wnn.ram.experiments.data_layer import GenomeConfig, TierConfig
	g = GenomeConfig(tiers=[TierConfig(0, 100, 15, 20), TierConfig(1, 400, 10, 12)])
	assert g.compute_hash() == "8896773b2cdac3a1"  # was 49b8d9ffb2cf8875 (json.dumps, sort_keys=True)


@pytest.mark.parametrize("spec,tag", [
	("mocap", "+pos-mocap-087307d6"),
	("flow", "+pos-flow-0480e054"),
	("1,0.002,0.001,0.0005,0.01,0.02,0.0,0.0,0.0,0.0,0.0", "+pos-custom-7d76f7b8"),
])
def test_pos_sensor_cache_tag(monkeypatch, spec, tag):
	"""Unchanged by the switch: the resolved kwarg is a flat list of plain floats, which prints alike."""
	from wnn.control_bench.scoring import stress_cells
	monkeypatch.setenv("ALLIN_POS_SENSOR", spec)
	assert stress_cells.pos_sensor_tag() == tag
