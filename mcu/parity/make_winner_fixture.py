#!/usr/bin/env python3
"""Build the committed parity fixture from a full controller winner checkpoint.

test_cascade_parity.py reads ONLY the winner's best_genome, spec and meta (argv) —
`load_controller_checkpoint(..., skip_population=True)`. The full C-S2-d winner
(logs/controller/ct40/full/C-S2-d_full_s2_winner.yaml.gz, 276 MB, gitignored run
artifact) also carries the whole final population, so a clean checkout had no winner
and the test died on `None["best_genome"]` (WNN-8). This writes the same checkpoint
without the population (~4 MB), records where it came from (path + sha256 of the
source file) in meta, and refuses to write unless the reloaded best_genome encodes
byte-identically to the source's and the spec/argv are equal.

Run (once, read-only on the source):
  PYTHONPATH=src python mcu/parity/make_winner_fixture.py <full_winner.yaml.gz> \\
      mcu/parity/fixtures/C-S2-d_full_s2_winner_best.yaml.gz
"""

import argparse
import hashlib
import sys
from pathlib import Path


def sha256_of(path: Path) -> str:
	h = hashlib.sha256()
	with open(path, "rb") as f:
		for chunk in iter(lambda: f.read(1 << 20), b""):
			h.update(chunk)
	return h.hexdigest()


def load(path: Path) -> dict:
	from wnn.control.checkpoint_io import load_controller_checkpoint
	ckpt = load_controller_checkpoint(str(path), skip_population=True)
	if ckpt is None:
		raise FileNotFoundError(f"no controller checkpoint at {path}")
	return ckpt


def check_identical(src: dict, out: dict) -> None:
	from wnn.ram.strategies.phased import ControllerGenomeCodec
	codec = ControllerGenomeCodec()
	if codec.encode(src["best_genome"]) != codec.encode(out["best_genome"]):
		raise SystemExit("fixture best_genome does not encode identically to the source")
	if src["spec"] != out["spec"]:
		raise SystemExit("fixture spec differs from the source")
	if src["meta"]["argv"] != out["meta"]["argv"]:
		raise SystemExit("fixture argv differs from the source")


def main():
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("source", type=Path)
	ap.add_argument("out", type=Path)
	a = ap.parse_args()
	from wnn.control.checkpoint_io import save_controller_checkpoint
	src = load(a.source)
	src["meta"] = dict(src["meta"], fixture_source=str(a.source), fixture_source_sha256=sha256_of(a.source))
	a.out.parent.mkdir(parents=True, exist_ok=True)
	written = save_controller_checkpoint(a.out, src)
	check_identical(src, load(written))
	print(f"wrote {written} ({written.stat().st_size} bytes) from {a.source}")


if __name__ == "__main__":
	sys.exit(main())
