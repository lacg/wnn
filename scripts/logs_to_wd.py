#!/usr/bin/env python3
"""Move a folder of logs/ from the internal disk to the WD drive and leave a link in its place (CTRL-182).

  scripts/logs_to_wd.py REL [REL ...] [--live SUBSTRING ...] [--workers 4] [--dry-run]

REL is a path under logs/ (e.g. controller/ctrl48). Every file is copied, flushed, read back uncached and compared
by checksum; the folder is then exchanged with the link in ONE atomic step (renamex_np RENAME_SWAP), so a path never
stops existing. An original is deleted only after its copy matched AND the original is unchanged since the copy.

A folder where a live process holds a file open is refused, unless each such top-level entry matches --live: those
entries stay on the internal disk (in <folder>.local) behind a link, and a later call without --live brings them over.

  scripts/logs_to_wd.py --collapse REL      (REL = controller, ids, or . for logs/ itself; children before parents)

turns a folder that already has a twin on the WD into one link: its real entries are moved first, entries held open
right now stay in <folder>.local behind a link. After it, every NEW entry is created on the WD.

  scripts/logs_to_wd.py --release

brings over whatever still waits on the internal disk (logs.local) and is no longer held open. Safe to repeat.
"""
import argparse
import ctypes
import fcntl
import hashlib
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LOCAL = Path("/Users/lacg/wnn/logs")
WD = Path("/Volumes/20260401-WDBlack-SN850X-2TB/wnn/logs")
RENAME_SWAP = 2
CHUNK = 8 << 20


def swap(a: Path, b: Path) -> None:
	libc = ctypes.CDLL(None, use_errno=True)
	if libc.renamex_np(os.fsencode(a), os.fsencode(b), RENAME_SWAP) != 0:
		raise OSError(ctypes.get_errno(), f"swap {a} <-> {b}")


def digest(path: Path) -> str:
	h = hashlib.sha256()
	with open(path, "rb", buffering=0) as f:
		fcntl.fcntl(f, fcntl.F_NOCACHE, 1)
		while chunk := f.read(CHUNK):
			h.update(chunk)
	return h.hexdigest()


def stamp(path: Path) -> tuple:
	st = os.lstat(path)
	return st.st_size, st.st_mtime_ns


def copy_verified(src: Path, dst: Path) -> tuple:
	"""Copy one file (or link) and prove the copy; returns the source's stamp from before the copy."""
	before = stamp(src)
	dst.parent.mkdir(parents=True, exist_ok=True)
	if src.is_symlink():
		if os.path.lexists(dst):
			dst.unlink()
		os.symlink(os.readlink(src), dst)
		return before
	h = hashlib.sha256()
	with open(src, "rb", buffering=0) as fi, open(dst, "wb", buffering=0) as fo:
		while chunk := fi.read(CHUNK):
			h.update(chunk)
			fo.write(chunk)
		fcntl.fcntl(fo, fcntl.F_FULLFSYNC)
	shutil.copystat(src, dst)
	if digest(dst) != h.hexdigest():
		raise RuntimeError(f"checksum differs: {dst}")
	return before


def tree_files(root: Path) -> list:
	out = []
	for r, dirs, files in os.walk(root):
		out += [Path(r) / f for f in files]
		out += [Path(r) / d for d in dirs if (Path(r) / d).is_symlink()]
	return out


def open_entries(root: Path) -> set:
	"""Top-level entries of root in which a live process holds a file (or its working folder)."""
	text = subprocess.run(["lsof", "-nPwFn"], capture_output=True, text=True).stdout
	pre = f"n{root}/"
	hits = {line[len(pre):].split("/")[0] for line in text.splitlines() if line.startswith(pre)}
	return hits | ({"."} if f"n{root}" in text.splitlines() else set())


def copy_all(src: Path, dst: Path, live: list, done: dict, workers: int) -> None:
	todo = [p for p in tree_files(src)
	        if not any(s in p.relative_to(src).parts[0] for s in live) and done.get(p) != stamp(p)]
	with ThreadPoolExecutor(workers) as ex:
		for p, st in zip(todo, ex.map(lambda p: copy_verified(p, dst / p.relative_to(src)), todo)):
			done[p] = st
	for r, dirs, _ in os.walk(src):      # empty folders too
		for d in dirs:
			q = (Path(r) / d)
			if not q.is_symlink() and not any(s in q.relative_to(src).parts[0] for s in live):
				(dst / q.relative_to(src)).mkdir(parents=True, exist_ok=True)


def remove_verified(old: Path, dst: Path, src: Path, done: dict) -> int:
	"""Delete the originals whose stamp is still the copied one; returns how many had to stay."""
	kept = 0
	for p in tree_files(old):
		if done.get(src / p.relative_to(old)) == stamp(p) and os.path.lexists(dst / p.relative_to(old)):
			p.unlink()
		else:
			kept += 1
			if kept <= 5:
				print(f"  KEPT {p}")
	for r, _, _ in os.walk(old, topdown=False):
		if not os.listdir(r):
			os.rmdir(r)
	return kept


def catch_up(old: Path, dst: Path, src: Path, done: dict, is_live) -> None:
	"""Bring over what was written between the last look and the swap, unless the copy was itself written since."""
	for p in tree_files(old):
		q = p.relative_to(old)
		if is_live(q.parts[0]) or done.get(src / q) == stamp(p):
			continue
		if not os.path.lexists(dst / q) or stamp(dst / q) == done.get(src / q):
			done[src / q] = copy_verified(p, dst / q)


def collapse(rel: str, workers: int, dry: bool) -> bool:
	src, dst = Path(os.path.normpath(LOCAL / rel)), Path(os.path.normpath(WD / rel))
	old = src.with_name(src.name + ".local")
	if src.is_symlink() or os.path.lexists(old) or not dst.is_dir():
		print(f"REFUSED {rel}: already a link, or {old} exists, or no {dst}")
		return False
	live = open_entries(src) - {"."}
	real = [e for e in sorted(os.listdir(src)) if not (src / e).is_symlink() and e not in live]
	print(f"collapse {rel}: {len(real)} real entries to move, held open: {sorted(live)}", flush=True)
	clash = [e for e in real if os.path.lexists(dst / e)]
	other = [e for e in os.listdir(src) if (src / e).is_symlink() and os.path.lexists(dst / e)
	         and os.path.realpath(src / e) != os.path.realpath(dst / e)]
	if clash or other:
		print(f"REFUSED {rel}: a different entry of that name is on the WD: {(clash + other)[:10]}")
		return False
	if dry:
		return True
	if not all([move(os.path.normpath(f"{rel}/{e}"), [], workers, False) for e in real if (src / e).is_dir()]):
		return False
	done = {}
	for e in os.listdir(src):
		p = src / e
		if e in live:
			os.symlink(old / e, dst / e)
		elif p.is_symlink() and os.path.lexists(dst / e):
			done[p] = stamp(p)                       # the link to its own twin: nothing to carry
		else:
			done[p] = copy_verified(p, dst / e)
	os.symlink(dst, old)
	swap(src, old)
	catch_up(old, dst, src, done, lambda e: e in live)
	kept = remove_verified(old, dst, src, done)
	print(f"  DONE {rel}/ is one link now, {kept} files stay in {old.name} until released", flush=True)
	return True


def waiting_links(root: Path, local: Path) -> list:
	"""Links in root (its own level, and one level inside its real folders) that lead back to the internal disk."""
	out = []
	for d in [root] + [e for e in root.iterdir() if e.is_dir() and not e.is_symlink()]:
		out += [e for e in d.iterdir() if e.is_symlink() and not e.name.endswith(".local")
		        and Path(os.path.realpath(e)).is_relative_to(local)]
	return out


def release(workers: int) -> bool:
	local = LOCAL.with_name(LOCAL.name + ".local")
	links = [e for sub in (WD, WD / "controller", WD / "ids") if sub.is_dir() for e in waiting_links(sub, local)]
	held = {line[1:] for line in subprocess.run(["lsof", "-nPwFn"], capture_output=True, text=True).stdout.splitlines()}
	for link in sorted(set(links)):
		real = Path(os.path.realpath(link))
		if any(h == str(real) or h.startswith(f"{real}/") for h in held):
			print(f"WAITS {link.relative_to(WD)}: held open")
			continue
		part, done = link.with_name(link.name + ".part"), {}
		if os.path.lexists(part):
			print(f"REFUSED {link}: {part.name} exists")
			continue
		if real.is_dir():
			part.mkdir()
			copy_all(real, part, [], done, workers)
			copy_all(real, part, [], done, workers)
		else:
			done[real] = copy_verified(real, part)
		swap(link, part)
		part.unlink()                                # the old link
		if real.is_dir():
			catch_up(real, link, real, done, lambda e: False)
			kept = remove_verified(real, link, real, done)
		else:
			kept = int(stamp(real) != done[real])
			if not kept:
				real.unlink()
		print(f"RELEASED {link.relative_to(WD)}, {kept} files kept")
	return True


def move(rel: str, live: list, workers: int, dry: bool) -> bool:
	src, dst = LOCAL / rel, WD / rel
	old = src.with_name(src.name + ".local")
	if src.is_symlink() or not src.is_dir():
		print(f"SKIP {rel}: not a real folder")
		return False
	if os.path.lexists(old) or (dst.exists() and not (dst / ".moving").exists()):
		print(f"REFUSED {rel}: {old if os.path.lexists(old) else dst} already exists")
		return False
	busy = {e for e in open_entries(src) if not any(s in e for s in live)}
	if busy:
		print(f"REFUSED {rel}: held open: {sorted(busy)[:5]}")
		return False
	files = tree_files(src)
	print(f"{rel}: {len(files)} files, {sum(os.lstat(p).st_size for p in files) / 2**30:.2f} GB", flush=True)
	if dry:
		return True
	dst.mkdir(parents=True, exist_ok=True)
	(dst / ".moving").touch()
	done = {}
	copy_all(src, dst, live, done, workers)
	copy_all(src, dst, live, done, workers)          # what changed meanwhile
	for e in os.listdir(src):
		if any(s in e for s in live) and not os.path.lexists(dst / e):
			os.symlink(old / e, dst / e)
	busy = {e for e in open_entries(src) if not any(s in e for s in live)}
	if busy:
		print(f"STOPPED {rel} before the swap: now held open: {sorted(busy)[:5]}")
		return False
	os.symlink(dst, old)
	copy_all(src, dst, live, done, workers)          # last look, right before the swap
	swap(src, old)                                   # src = the link, old = the real folder
	(dst / ".moving").unlink()
	catch_up(old, dst, src, done, lambda e: any(s in e for s in live))
	kept = remove_verified(old, dst, src, done)
	print(f"  DONE {rel} -> WD, {len(done)} files verified, {kept} left in {old.name}", flush=True)
	return True


def main() -> int:
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("rel", nargs="*")
	ap.add_argument("--release", action="store_true")
	ap.add_argument("--collapse", action="store_true")
	ap.add_argument("--live", action="append", default=[])
	ap.add_argument("--workers", type=int, default=4)
	ap.add_argument("--dry-run", action="store_true")
	o = ap.parse_args()
	if o.release:
		return 0 if release(o.workers) else 1
	if o.collapse:
		return 0 if all([collapse(r, o.workers, o.dry_run) for r in o.rel]) else 1
	return 0 if all([move(r, o.live, o.workers, o.dry_run) for r in o.rel]) else 1


if __name__ == "__main__":
	sys.exit(main())
