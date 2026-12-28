"""Research YAML: the ONE reader/writer of research files (WNN-12, NO JSON — YAML ONLY).

Documents:
	dump(obj, path)        write one document (atomic: tmp + rename; .gz -> gzip)
	load(path)             read one document; path may name the .yaml or the legacy .json —
	                       the .yaml is preferred, the legacy name read while it is unconverted
	dumps(obj) / loads(text)   the same as text; loads_scalar(text, key) = one top-level value, cheaply; dumps_line(obj) = one-line flow YAML (log/IPC lines)
Streams (the old .jsonl: one record per '---' document):
	append_record(path, rec, lock=False)   lock=True: exclusive flock + fsync (shared registries)
	load_records(path)     legacy .jsonl lines first, then the .yaml stream's documents
Names:
	yaml_path(p)  x.json / x.jsonl -> x.yaml (and .gz kept); legacy_paths(p); find(p); exists(p);
	glob(dir, "*.yaml")  yaml matches + legacy matches not yet converted
Errors: a parse error is YAMLError (yaml.YAMLError) — catch it where json.JSONDecodeError was.

Libyaml only (CSafeLoader / CSafeDumper via ResearchLoader / ResearchDumper). Floats round-trip
bit-exactly; numpy scalars / arrays dump as plain values; keys are stringified as json did.
"""
from __future__ import annotations

import fcntl
import gzip
import os
import re
from pathlib import Path
from typing import Callable, Iterator, Optional

import numpy as np
import yaml

from wnn.io.research_dumper import ResearchDumper
from wnn.io.research_loader import ResearchLoader

YAMLError = yaml.YAMLError

YAML_SUFFIX = ".yaml"
LEGACY_SUFFIXES = (".json", ".jsonl")
DOC_START = re.compile(r"^---(?:[ \t]|$)")
WIDTH = 120
LINE_WIDTH = 1 << 30


# ---- names -------------------------------------------------------------------------------------

def _split_gz(path: Path) -> tuple[Path, str]:
	return (path.with_suffix(""), ".gz") if path.suffix == ".gz" else (path, "")


def yaml_path(path) -> Path:
	"""The YAML name of a research file: x.json / x.jsonl -> x.yaml (a .gz suffix is kept)."""
	base, gz = _split_gz(Path(path))
	if base.suffix in LEGACY_SUFFIXES + (YAML_SUFFIX,):
		base = base.with_suffix("")
	return Path(f"{base}{YAML_SUFFIX}{gz}")


def legacy_paths(path) -> list[Path]:
	"""The legacy JSON names the same file may still have on disk (x.json, x.jsonl[, .gz])."""
	base, gz = _split_gz(yaml_path(path))
	stem = base.with_suffix("")
	return [Path(f"{stem}{suffix}{gz}") for suffix in LEGACY_SUFFIXES]


def find(path) -> Optional[Path]:
	"""The existing file for path: its .yaml name first, else a legacy .json/.jsonl, else None."""
	for cand in [yaml_path(path)] + legacy_paths(path):
		if cand.exists():
			return cand
	return None


def exists(path) -> bool:
	return find(path) is not None


def glob(directory, pattern: str) -> list[Path]:
	"""directory.glob(pattern) for a '*.yaml' pattern, plus the legacy .json/.jsonl matches that have
	no .yaml twin yet (sorted). pattern ends in .yaml or .yaml.gz; '**/' recursion works."""
	directory = Path(directory)
	found = {p: p for p in directory.glob(pattern)}
	for legacy in legacy_paths(pattern):
		for p in directory.glob(str(legacy)):
			found.setdefault(yaml_path(p), p)
	return sorted(found.values())


# ---- text --------------------------------------------------------------------------------------

PLAIN = (str, int, float, bool, type(None), np.generic, np.ndarray)


def coerce(obj, default: Optional[Callable] = None):
	"""json's default= hook: every leaf that is not a plain / numpy value becomes default(leaf)."""
	if default is None or isinstance(obj, PLAIN):
		return obj
	if isinstance(obj, dict):
		return {k: coerce(v, default) for k, v in obj.items()}
	if isinstance(obj, (list, tuple)):
		return [coerce(v, default) for v in obj]
	return default(obj)


def dumps(obj, sort_keys: bool = False, default: Optional[Callable] = None) -> str:
	"""One YAML document as text (block mappings; flow lists of scalars). default: as json's."""
	return yaml.dump(coerce(obj, default), Dumper=ResearchDumper, sort_keys=sort_keys, allow_unicode=True,
	                 default_flow_style=False, width=WIDTH)


def dumps_line(obj, sort_keys: bool = False) -> str:
	"""One-line flow YAML (no trailing newline), for log lines and line protocols."""
	text = yaml.dump(obj, Dumper=ResearchDumper, sort_keys=sort_keys, allow_unicode=True,
	                 default_flow_style=True, width=LINE_WIDTH)
	return text.rstrip("\n").removesuffix("\n...").rstrip("\n")


def loads(text: str):
	"""Parse one YAML (or legacy JSON) document."""
	return yaml.load(text, Loader=ResearchLoader)


def loads_scalar(text: str, key: str):
	"""loads(text)[key] for a scalar under a top-level key, parsing no further than that key: a trained memory's meta carries its whole
	training history (1.5 MB, 2 s to load) behind the few numbers a table needs."""
	loader = ResearchLoader(text)
	try:
		return _scalar_at(loader, key)
	finally:
		loader.dispose()


def _scalar_at(loader, key: str):
	"""Walk the parse events; depth 1 = the top-level mapping, whose scalars alternate key, value."""
	depth, name = 0, None
	while loader.check_event():
		event = loader.get_event()
		if isinstance(event, yaml.CollectionEndEvent):
			depth -= 1
		elif depth == 1 and name is None and isinstance(event, yaml.ScalarEvent):
			name = event.value
			continue
		elif depth == 1 and name == key:
			return _scalar_value(loader, event, key)
		elif isinstance(event, yaml.CollectionStartEvent):
			depth += 1
		if depth == 1:
			name = None   # the value just ended
	raise KeyError(key)


def _scalar_value(loader, event, key: str):
	if not isinstance(event, yaml.ScalarEvent):
		raise ValueError(f"{key} is not a scalar")
	tag = event.tag or loader.resolve(yaml.ScalarNode, event.value, event.implicit)
	return loader.construct_object(yaml.ScalarNode(tag, event.value))


# ---- documents ---------------------------------------------------------------------------------

def open_text(path: Path, mode: str, gz: Optional[bool] = None):
	"""Open a research file as UTF-8 text, through gzip for a .gz name (or when gz=True)."""
	if path.suffix == ".gz" if gz is None else gz:
		return gzip.open(path, mode + "t", encoding="utf-8")
	return open(path, mode, encoding="utf-8")


def load(path):
	"""Read one document from path's .yaml (or its legacy .json while unconverted)."""
	found = find(path)
	if found is None:
		raise FileNotFoundError(f"no {yaml_path(path)} (nor a legacy {', '.join(map(str, legacy_paths(path)))})")
	with open_text(found, "r") as f:
		return yaml.load(f, Loader=ResearchLoader)


def load_or(path, default):
	"""load(path), or default when no file (yaml nor legacy) exists."""
	return load(path) if exists(path) else default


def dump(obj, path, sort_keys: bool = False, default: Optional[Callable] = None) -> Path:
	"""Write one document to path's YAML name atomically (tmp + rename); returns the path written."""
	target = yaml_path(path)
	target.parent.mkdir(parents=True, exist_ok=True)
	tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
	with open_text(tmp, "w", gz=target.suffix == ".gz") as f:
		f.write(dumps(obj, sort_keys=sort_keys, default=default))
	os.replace(tmp, target)
	return target


# ---- streams -----------------------------------------------------------------------------------

def record_text(record, sort_keys: bool = False) -> str:
	"""One stream record: '---' + the document."""
	return "---\n" + dumps(record, sort_keys=sort_keys)


def append_record(path, record, lock: bool = False, sort_keys: bool = False) -> Path:
	"""Append one record to path's YAML stream. lock=True: exclusive flock, flush, fsync."""
	target = yaml_path(path)
	target.parent.mkdir(parents=True, exist_ok=True)
	text = record_text(record, sort_keys=sort_keys)
	with open_text(target, "a") as f:
		if lock:
			fcntl.flock(f, fcntl.LOCK_EX)
		f.write(text)
		f.flush()
		if lock:
			os.fsync(f.fileno())
	return target


def stream_paths(path) -> list[Path]:
	"""Every existing part of a stream, oldest first: legacy .jsonl / .json, then the .yaml."""
	return [p for p in legacy_paths(path) + [yaml_path(path)] if p.exists()]


def load_records(path, skip_bad: bool = False, lock: bool = False) -> Iterator:
	"""Every record of a stream (legacy .jsonl lines, then .yaml documents). skip_bad drops a torn
	record (a writer killed mid-append) instead of raising; lock takes a shared flock per part."""
	for part in stream_paths(path):
		yield from part_records(part, skip_bad, lock)


def part_records(part: Path, skip_bad: bool = False, lock: bool = False) -> Iterator:
	"""The records of ONE stream file (a legacy .jsonl by lines, else '---' documents)."""
	with open_text(part, "r") as f:
		if lock:
			fcntl.flock(f, fcntl.LOCK_SH)
		chunks = _line_chunks(f) if _split_gz(part)[0].suffix == ".jsonl" else _doc_chunks(f)
		for chunk in chunks:
			rec = _parse_chunk(chunk, part, skip_bad)
			if rec is not _BAD:
				yield rec


_BAD = object()


def _parse_chunk(chunk: str, part: Path, skip_bad: bool):
	try:
		return loads(chunk)
	except yaml.YAMLError:
		if skip_bad:
			return _BAD
		raise ValueError(f"{part}: unparsable record {chunk[:200]!r}")


def _line_chunks(f) -> Iterator[str]:
	for line in f:
		if line.strip():
			yield line


def _doc_chunks(f) -> Iterator[str]:
	buf: list[str] = []
	for line in f:
		if DOC_START.match(line):
			if "".join(buf).strip():
				yield "".join(buf)
			buf = [line[3:]]
		else:
			buf.append(line)
	if "".join(buf).strip():
		yield "".join(buf)
