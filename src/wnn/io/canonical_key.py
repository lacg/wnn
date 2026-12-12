"""Canonical key text for hashes and cache keys (WNN-12 / WNN-14).

Every cache key / content hash that serializes a value goes through THIS module: one-line flow YAML
from ResearchDumper with sorted keys, repr floats (bit-exact, .inf/.nan), json-style stringified keys,
no aliases and an unbounded width — deterministic for a given value. It replaced json.dumps at every
such site on purpose (Luiz 11/12/2026): the keys CHANGED, and WNN-14 re-scores the caches under the
new keys (scripts/wnn14_key_map.py maps an existing cache's old key to its new one).
tests/test_wnn12_canonical_key.py pins the NEW goldens.
"""
import hashlib

from wnn.io.research_yaml import dumps_line


def canonical_key_text(value) -> str:
	"""The canonical one-line YAML of value (sorted keys)."""
	return dumps_line(value, sort_keys=True)


def canonical_key_bytes(value) -> bytes:
	"""canonical_key_text(value) as UTF-8 bytes — what the hashes consume."""
	return canonical_key_text(value).encode()


def canonical_sha256(value) -> str:
	"""sha256 hex of canonical_key_bytes (callers slice the prefix they always used)."""
	return hashlib.sha256(canonical_key_bytes(value)).hexdigest()


def canonical_sha1(value) -> str:
	"""sha1 hex of canonical_key_bytes."""
	return hashlib.sha1(canonical_key_bytes(value)).hexdigest()
