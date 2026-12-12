"""Canonical key text for hashes and cache keys (WNN-12).

Several cache keys and content hashes were built by hashing a json.dumps(...) string: the test
cache key's canon_value, the controller pos-sensor cache-name tag ('+pos-mocap-087307d6'), the
ids95 strata fingerprints, the IDS-86 flag-off digest, the ids57 ABI-equivalence payload sha, ...
Those strings are in-memory canonical serializations, not files, and every cache row and every
determinism gate is keyed on their exact bytes. This module is the ONE place that produces them,
byte-identical to the old json.dumps call (tests/test_wnn12_canonical_key.py pins the goldens).
It is not a file format: never write its output to disk as a research file (use research_yaml).
"""
import hashlib
import json


def canonical_key_text(value, sort_keys: bool = False, separators=None) -> str:
	"""Exactly json.dumps(value, sort_keys=sort_keys, separators=separators)."""
	return json.dumps(value, sort_keys=sort_keys, separators=separators)


def canonical_key_bytes(value, sort_keys: bool = False, separators=None) -> bytes:
	"""canonical_key_text(...).encode() — the bytes the old hashes consumed."""
	return canonical_key_text(value, sort_keys=sort_keys, separators=separators).encode()


def canonical_sha256(value, sort_keys: bool = False, separators=None) -> str:
	"""sha256 hex of canonical_key_bytes (callers slice the prefix they always used)."""
	return hashlib.sha256(canonical_key_bytes(value, sort_keys=sort_keys, separators=separators)).hexdigest()


def canonical_sha1(value, sort_keys: bool = False, separators=None) -> str:
	"""sha1 hex of canonical_key_bytes."""
	return hashlib.sha1(canonical_key_bytes(value, sort_keys=sort_keys, separators=separators)).hexdigest()
