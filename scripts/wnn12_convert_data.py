#!/usr/bin/env python3
"""WNN-12: convert research data files from JSON to YAML IN PLACE (a deploy step — run it deliberately).

	python scripts/wnn12_convert_data.py --root /Users/lacg/wnn/logs --dry-run
	python scripts/wnn12_convert_data.py --root /Users/lacg/wnn/logs

For every x.json / x.jsonl (and .gz) under --root:
  1. parse the legacy file with json (the reference reading),
  2. write x.yaml (x.yaml.gz) with wnn.io.research_yaml — a .jsonl becomes a '---' record stream,
  3. read the YAML back and require it to equal the JSON exactly (types, float bits, NaN, key order),
  4. keep the original mtime, then remove the legacy file.
Resumable: a file is replaced only after its YAML verified, so a rerun continues where a kill stopped.
A doc whose .yaml already exists is dropped only when the .yaml equals it (the resume case); otherwise
it is reported as a CONFLICT and left alone. A stream whose .yaml already exists is merged (legacy
records first) unless the .yaml already starts with the legacy records (resume case).
Never touched: symlinks, tool-mandated JSON (package*.json, tsconfig.json, Contents.json, Claude/VS
Code settings), node_modules / .git / target / venv trees, --exclude globs, unparsable files (reported).
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from wnn.io import research_yaml as ry  # noqa: E402

LEGACY_ENDS = (".json", ".jsonl", ".json.gz", ".jsonl.gz")
TOOL_NAMES = ("package.json", "package-lock.json", "tsconfig.json", "tsconfig.*.json", "Contents.json",
              "settings.json", "settings.local.json", "launch.json", "extensions.json", "jsconfig.json")
SKIP_DIRS = {"node_modules", ".git", "target", "venv", ".venv", "__pycache__", ".claude"}


# ---- discovery ---------------------------------------------------------------------------------

def is_legacy(path: Path) -> bool:
	return path.name.endswith(LEGACY_ENDS)


def excluded(path: Path, root: Path, globs: list[str]) -> bool:
	rel = path.relative_to(root).as_posix()
	return any(fnmatch.fnmatch(path.name, g) for g in TOOL_NAMES) or any(fnmatch.fnmatch(rel, g) for g in globs)


def legacy_files(root: Path, globs: list[str]) -> list[Path]:
	out = []
	for dirpath, dirnames, filenames in os.walk(root):
		dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not (Path(dirpath) / d / "pyvenv.cfg").exists())
		out += [Path(dirpath) / f for f in sorted(filenames) if is_legacy(Path(dirpath) / f)]
	return [p for p in out if not excluded(p, root, globs)]


# ---- reading the reference ---------------------------------------------------------------------

def is_stream(path: Path) -> bool:
	return path.name.endswith((".jsonl", ".jsonl.gz"))


def read_legacy(path: Path):
	"""(records list for a stream | the document) parsed with json, the reference reading."""
	with ry.open_text(path, "r") as f:
		if not is_stream(path):
			return json.load(f)
		return [json.loads(line) for line in f if line.strip()]


# ---- strict equality ---------------------------------------------------------------------------

def same(a, b) -> bool:
	"""a == b with types, float bits (NaN == NaN, -0.0 != 0.0) and dict key ORDER all equal."""
	if type(a) is not type(b):
		return False
	if isinstance(a, float):
		return (math.isnan(a) and math.isnan(b)) or (a == b and math.copysign(1, a) == math.copysign(1, b))
	if isinstance(a, dict):
		return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
	if isinstance(a, list):
		return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
	return a == b


# ---- writing -----------------------------------------------------------------------------------

def write_stream(records: list, target: Path) -> None:
	tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
	with ry.open_text(tmp, "w", gz=target.suffix == ".gz") as f:
		for rec in records:
			f.write(ry.record_text(rec))
	os.replace(tmp, target)


def read_back(target: Path, stream: bool):
	return list(ry.part_records(target)) if stream else ry.load(target)


def convert_one(path: Path, stats: dict, dry_run: bool) -> None:
	stream = is_stream(path)
	target = ry.yaml_path(path)
	try:
		data = read_legacy(path)
	except (ValueError, UnicodeDecodeError, OSError, EOFError) as e:
		return _count(stats, "unparsable", f"{path}: {type(e).__name__}: {str(e)[:120]}")
	plan = _plan(path, target, data, stream)
	if plan in ("conflict", "resume"):
		return _resolve_existing(path, plan, stats, dry_run)
	if dry_run:
		return _count(stats, "would_convert" if plan == "new" else "would_merge", None)
	_write_verified(path, target, plan, data, stream, stats)


def _plan(path: Path, target: Path, data, stream: bool) -> str:
	if not target.exists():
		return "new"
	existing = read_back(target, stream)
	if not stream:
		return "resume" if same(existing, data) else "conflict"
	return "resume" if same(existing[:len(data)], data) else "merge"


def _resolve_existing(path: Path, plan: str, stats: dict, dry_run: bool) -> None:
	if plan == "conflict":
		return _count(stats, "conflict", f"{path}: {ry.yaml_path(path).name} exists and differs — left alone")
	if not dry_run:
		path.unlink()
	_count(stats, "resumed", None)


def _write_verified(path: Path, target: Path, plan: str, data, stream: bool, stats: dict) -> None:
	mtime, size = path.stat().st_mtime, path.stat().st_size
	full = (data + read_back(target, True)) if plan == "merge" else data
	write_stream(full, target) if stream else ry.dump(full, target)
	if not same(read_back(target, stream), full):
		target.unlink()
		return _count(stats, "verify_failed", f"{path}: YAML read-back differs — legacy kept")
	os.utime(target, (mtime, mtime))
	path.unlink()
	stats["bytes_json"] = stats.get("bytes_json", 0) + size
	stats["bytes_yaml"] = stats.get("bytes_yaml", 0) + target.stat().st_size
	_count(stats, "merged" if plan == "merge" else "converted", None)


def _count(stats: dict, key: str, message) -> None:
	stats[key] = stats.get(key, 0) + 1
	if message:
		print(f"[wnn12] {key.upper()}: {message}", flush=True)


# ---- main --------------------------------------------------------------------------------------

def parse_args(argv: list[str]) -> argparse.Namespace:
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--root", required=True, type=Path, help="tree to convert in place")
	ap.add_argument("--dry-run", action="store_true", help="list what would change, write nothing")
	ap.add_argument("--exclude", action="append", default=[], help="glob relative to --root (repeatable)")
	ap.add_argument("--progress-every", type=int, default=200)
	return ap.parse_args(argv)


def main(argv: list[str]) -> int:
	args = parse_args(argv)
	root = args.root.resolve()
	files = [p for p in legacy_files(root, args.exclude) if not p.is_symlink()]
	stats: dict = {}
	t0 = time.time()
	for i, path in enumerate(files, 1):
		convert_one(path, stats, args.dry_run)
		if i % args.progress_every == 0:
			print(f"[wnn12] {i}/{len(files)} ({time.time() - t0:.0f} s)", flush=True)
	print(f"[wnn12] {'DRY RUN ' if args.dry_run else ''}{len(files)} legacy files under {root} in "
	      f"{time.time() - t0:.1f} s: {dict(sorted(stats.items()))}")
	return 1 if stats.get("verify_failed") else 0


if __name__ == "__main__":
	sys.exit(main(sys.argv[1:]))
