"""Run ONE command inside the shared controller scoring slot (logs/controller/registry/scoring.lock, the flock the
experiment driver's post-END scorers and the re-score jobs take), at nice 15, so a by-hand probe never scores
concurrently with them. Waits while the slot is busy.

  python -m wnn.control_bench.probes.in_slot -- <python -m ... args>
"""
import subprocess
import sys
import time

from wnn.control_bench.experiment import host_guard as HG
from wnn.control_bench.paths import BenchPaths


def main():
	argv = sys.argv[1:]
	if argv[:1] == ["--"]:
		argv = argv[1:]
	if not argv:
		sys.exit(__doc__)
	t0 = time.time()
	with HG.scoring_slot(BenchPaths.from_env().scoring_lock):
		print(f"[in_slot] slot acquired after {time.time() - t0:.0f}s: {' '.join(argv)}", flush=True)
		rc = subprocess.run(["nice", "-n", "15"] + argv).returncode
	sys.exit(rc)


if __name__ == "__main__":
	main()
