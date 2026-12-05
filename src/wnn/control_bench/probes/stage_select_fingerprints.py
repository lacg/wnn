"""CTRL-118 probe (REPORT-ONLY): genome.fingerprint() of every stage-select candidate of a
flown run, read from its stage checkpoints (the top-K each stage streams = exactly the
candidates the union ranking scored, in order). Twins share an fp; `arch` is the
fingerprint without the cells digest, so a same-architecture MEMORY mutant shows the
same arch but a different fp.

  python -m wnn.control_bench.probes.stage_select_fingerprints <ckpt_dir> [<ckpt_dir> ...]

One member is materialized at a time (load_controller_population_member), behind the
shared scoring slot."""
import hashlib
import sys
import time
from pathlib import Path

from wnn.control.checkpoint_io import load_controller_population_member
from wnn.control_bench.experiment.host_guard import scoring_slot
from wnn.control_bench.paths import BenchPaths

STAGES = (("GRID", "stage0_grid.yaml.gz"), ("NEURONS", "stage1_neurons.yaml.gz"),
          ("MEMORY", "stage4_memory.yaml.gz"))
TOP_K = 3


def short(fp) -> str:
	return hashlib.sha256(repr(fp).encode()).hexdigest()[:12]


def report(ckpt_dir: Path) -> None:
	print(f"== {ckpt_dir.name}", flush=True)
	for label, fname in STAGES:
		if not (ckpt_dir / fname).exists():
			continue
		for i in range(TOP_K):
			g = load_controller_population_member(ckpt_dir / fname, i)["genome"]
			cells = "none" if g.cells is None else "cells"
			print(f"   {label}#{i:<2} fp={short(g.fingerprint())} arch={short(g.fingerprint()[:6])} "
			      f"{cells}", flush=True)
			del g


def main(dirs: list) -> None:
	t0 = time.time()
	with scoring_slot(BenchPaths.from_env().scoring_lock):
		print(f"[slot] acquired after {time.time() - t0:.0f}s", flush=True)
		for d in dirs:
			report(Path(d))


if __name__ == "__main__":
	main(sys.argv[1:])
