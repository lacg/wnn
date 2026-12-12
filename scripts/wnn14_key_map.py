#!/usr/bin/env python3
"""WNN-14: map an existing cache / record to its OLD (json.dumps) key and its NEW (canonical YAML) key.

WNN-12 moved every cache-key / content-hash serialization to wnn.io.canonical_key (one-line YAML,
sorted keys), so the keys changed on purpose. The WNN-14 re-score re-computes every cache under the
new key and must show the numbers are unchanged field by field — only the key moved. This tool gives,
for one file, both keys (and, where the file records its own key, whether the recorded one is the
OLD or the NEW). It never renames or edits anything.

	python scripts/wnn14_key_map.py <kind> <file> [--field a.b.c]
kinds:
	test-cache-key   file = a flow's params (the flows.config_json.params doc); --oi to set the OI flag
	pos-sensor-tag   file = YAML/JSON holding a pos-sensor spec string at --field (or pass --spec)
	genome-config    file = a tiers list ([{tier, clusters, neurons, bits}, ...]) — GenomeConfig.compute_hash
	ids57-payload    file = an ids57_abi_equivalence document (checks its recorded payload_sha256)
	ids90-identity   file = an ids90 identity record (checks its recorded sha256)
	ids95-encoder    file = an ids95 encoder record (checks its recorded fingerprint)
	ids95-params     file = a host flow's params (-> host params_sha)
	ids95-map        file = an ids95 graft strata map (-> map_sha256: old = the json.dumps(doc, indent=TAB)
	                 file bytes the derive recorded, new = the YAML file bytes); --derive checks a derive record
	candidate        file = a value at --field used as an ids89/ids94 candidate dedupe key
Output: one YAML document {kind, file, old, new, recorded, recorded_is}.
"""
from __future__ import annotations

import argparse
import hashlib
import json  # WNN-12 exempt: reproduces the pre-WNN-14 json.dumps keys (this tool's whole job)
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from wnn.io import research_yaml as ry  # noqa: E402
from wnn.io.canonical_key import canonical_key_text, canonical_sha1, canonical_sha256  # noqa: E402


def sha256_text(text: str) -> str:
	return hashlib.sha256(text.encode()).hexdigest()


def old_canon_value(value) -> str:
	"""test_cache_key.canon_value before WNN-14 (scalars unchanged, collections compact json)."""
	if value is None:
		return "-"
	if isinstance(value, bool):
		return "1" if value else "0"
	if isinstance(value, (int, float, str)):
		return repr(value) if isinstance(value, float) else str(value)
	return json.dumps(value, sort_keys=True, separators=(",", ":"))


def at_field(doc, field: str | None):
	for part in (field.split(".") if field else []):
		doc = doc[int(part)] if isinstance(doc, list) else doc[part]
	return doc


# ---- one function per kind: (value, args) -> (old, new, recorded) -------------------------------

def k_test_cache_key(value, args):
	from wnn.ram.experiments import test_cache_key as tck
	new = tck.build_test_cache_key(value, args.oi)
	with mock.patch.object(tck, "canon_value", old_canon_value):
		old = tck.build_test_cache_key(value, args.oi)
	return old, new, None


def k_pos_sensor_tag(value, args):
	from wnn.control.pos_sensor_config import parse_pos_sensor
	spec = args.spec or value
	kwarg = parse_pos_sensor(spec).kwarg()
	name = spec if "," not in spec else "custom"
	old = hashlib.sha1(json.dumps(kwarg).encode()).hexdigest()[:8]
	return f"+pos-{name}-{old}", f"+pos-{name}-{canonical_sha1(kwarg)[:8]}", None


def k_genome_config(value, args):
	return sha256_text(json.dumps(value, sort_keys=True))[:16], canonical_sha256(value)[:16], None


def k_ids57_payload(value, args):
	payload = {k: v for k, v in value.items() if k not in ("meta", "payload_sha256")}
	return sha256_text(json.dumps(payload, sort_keys=True)), canonical_sha256(payload), value.get("payload_sha256")


def k_ids90_identity(value, args):
	out = {k: v for k, v in value.items() if k not in ("flow", "sha256")}
	return sha256_text(json.dumps(out, sort_keys=True)), canonical_sha256(out), value.get("sha256")


def k_ids95_encoder(value, args):
	rec = {k: v for k, v in value.items() if k != "fingerprint"}
	return sha256_text(json.dumps(rec, sort_keys=True))[:16], canonical_sha256(rec)[:16], value.get("fingerprint")


def k_ids95_params(value, args):
	return sha256_text(json.dumps(value, sort_keys=True))[:16], canonical_sha256(value)[:16], None


def k_ids95_map(value, args):
	path = ry.find(args.file)
	old = sha256_text(json.dumps(value, indent="\t") + "\n")
	new = hashlib.sha256(path.read_bytes()).hexdigest() if path.name.endswith(".yaml") else None
	recorded = ry.load(args.derive)["map_sha256"] if args.derive else None
	return old, new, recorded


def k_candidate(value, args):
	return json.dumps(value, sort_keys=True), canonical_key_text(value), None


KINDS = {
	"test-cache-key": k_test_cache_key, "pos-sensor-tag": k_pos_sensor_tag, "genome-config": k_genome_config,
	"ids57-payload": k_ids57_payload, "ids90-identity": k_ids90_identity, "ids95-encoder": k_ids95_encoder,
	"ids95-params": k_ids95_params, "ids95-map": k_ids95_map, "candidate": k_candidate,
}


def recorded_is(old, new, recorded) -> str | None:
	if recorded is None:
		return None
	return "old" if recorded == old else "new" if recorded == new else "neither"


def parse_args(argv: list[str]) -> argparse.Namespace:
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("kind", choices=sorted(KINDS))
	ap.add_argument("file", nargs="?", default=None, help="the cache / record (YAML or legacy JSON)")
	ap.add_argument("--field", default=None, help="dotted path to the value inside the file")
	ap.add_argument("--oi", action="store_true", help="test-cache-key: the effective OI flag")
	ap.add_argument("--spec", default=None, help="pos-sensor-tag: the spec instead of a file")
	ap.add_argument("--derive", default=None, help="ids95-map: a derive record to check map_sha256 against")
	return ap.parse_args(argv)


def main(argv: list[str]) -> int:
	args = parse_args(argv)
	value = at_field(ry.load(args.file), args.field) if args.file else None
	old, new, recorded = KINDS[args.kind](value, args)
	print(ry.dumps({"kind": args.kind, "file": args.file, "old": old, "new": new, "recorded": recorded,
	                "recorded_is": recorded_is(old, new, recorded)}), end="")
	return 0


if __name__ == "__main__":
	sys.exit(main(sys.argv[1:]))
