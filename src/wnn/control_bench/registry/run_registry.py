"""RunRegistry: which flown run a controller id names (WNN-7: the registry is DATA, not a source file).

Replaces ctrl83/cells.py's WNN_TAG / EXTRA_WNN / EXTRA_WNN_SEED. That module was imported by every scorer, so adding
an arm meant editing a file a running job had imported: C109Q's scoring had to wait for the unrelated CTRL-108 jobs to
EXIT before its two ids could be added. Here an arm is a line appended to a JSONL file under an flock; readers see a
whole line or nothing, and no running job is disturbed.

Records (one JSON object per line):
  {"kind": "arm",  "arm": A, "tag": "<pattern with {s}>", "seeds": [..], "source": .., "utc": ..}
      declares arm A: its controller ids are A_s<N> for N in seeds, tag = pattern.format(s=N)
  {"kind": "seed", "arm": A, "seed": N, "tag": "<full tag>", "source": .., "utc": ..}
      overrides ONE seed of A (a re-fly, an ABI move: e.g. TR s4/s5 flew on a82)
Resolution: a seed record beats the arm default; among records of the same kind the LAST one wins.

  python -m wnn.control_bench.registry.run_registry init      copy the tracked seed once (refuses an existing file)
  python -m wnn.control_bench.registry.run_registry tag <id>  print the run tag of a controller id
  python -m wnn.control_bench.registry.run_registry list      every controller id -> tag
"""
import fcntl
import json
import os
import shutil
import sys
import time
from pathlib import Path

KINDS = ("arm", "seed")


class RunRegistry:
	def __init__(self, path: Path):
		self.path = Path(path)

	def records(self) -> list:
		if not self.path.exists():
			raise SystemExit(f"run registry {self.path} does not exist: initialise it "
			                 f"(python -m wnn.control_bench.registry.run_registry init)")
		with open(self.path) as f:
			fcntl.flock(f, fcntl.LOCK_SH)
			lines = f.read().splitlines()
		return [self._parse(i, line) for i, line in enumerate(lines, 1) if line.strip()]

	def _parse(self, n: int, line: str) -> dict:
		r = json.loads(line)
		if r.get("kind") not in KINDS or not r.get("arm") or not r.get("tag"):
			raise SystemExit(f"{self.path}:{n}: malformed registry record {line[:200]!r}")
		return r

	def append(self, record: dict) -> None:
		"""One record, atomically w.r.t. every other reader and writer (exclusive flock, one line, fsync)."""
		self._parse(0, json.dumps(record))
		line = json.dumps({**record, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, sort_keys=True)
		self.path.parent.mkdir(parents=True, exist_ok=True)
		with open(self.path, "a") as f:
			fcntl.flock(f, fcntl.LOCK_EX)
			f.write(line + "\n")
			f.flush()
			os.fsync(f.fileno())

	def arms(self) -> dict:
		"""{arm: {"tag": pattern, "seeds": [..], "seed_tags": {N: tag}}} in first-declared order."""
		out = {}
		for r in self.records():
			a = out.setdefault(r["arm"], {"tag": None, "seeds": [], "seed_tags": {}})
			if r["kind"] == "arm":
				a["tag"], a["seeds"] = r["tag"], [int(s) for s in r["seeds"]]
			else:
				a["seed_tags"][int(r["seed"])] = r["tag"]
		return out

	def controller_ids(self) -> tuple:
		return tuple(f"{arm}_s{s}" for arm, a in self.arms().items() for s in a["seeds"])

	def tag(self, arm: str, seed: int) -> str:
		a = self.arms().get(arm)
		if a is None or a["tag"] is None:
			raise KeyError(f"arm {arm!r} is not in the run registry {self.path}")
		return a["seed_tags"].get(int(seed), a["tag"].format(s=int(seed)))

	def ensure_arm(self, arm: str, tag: str, seeds: list, source: str) -> bool:
		"""Declare arm with this default pattern unless it already resolves so; True when a line was appended."""
		a = self.arms().get(arm)
		if a is not None and a["tag"] == tag and set(seeds) <= set(a["seeds"]):
			return False
		merged = sorted(set(seeds) | set(a["seeds"] if a else []))
		self.append(dict(kind="arm", arm=arm, tag=tag, seeds=merged, source=source))
		return True

	def ensure_seed(self, arm: str, seed: int, tag: str, source: str) -> bool:
		"""Pin one seed's tag unless it already resolves to it; True when a line was appended."""
		if self.tag(arm, seed) == tag:
			return False
		self.append(dict(kind="seed", arm=arm, seed=int(seed), tag=tag, source=source))
		return True


def init(path: Path, seed: Path) -> None:
	if path.exists():
		raise SystemExit(f"{path} exists: the registry is initialised once (append, never overwrite)")
	path.parent.mkdir(parents=True, exist_ok=True)
	shutil.copyfile(seed, path)
	print(f"[registry] initialised {path} from {seed} ({len(RunRegistry(path).records())} records)")


def main(argv: list) -> None:
	from wnn.control_bench.paths import BenchPaths
	P = BenchPaths.from_env()
	if argv[:1] == ["init"]:
		init(P.registry, P.registry_seed)
		return
	R = RunRegistry(P.registry)
	if argv[:1] == ["tag"] and len(argv) == 2:
		arm, s = argv[1].rsplit("_s", 1)
		print(R.tag(arm, int(s)))
	elif argv[:1] == ["list"]:
		for k in R.controller_ids():
			arm, s = k.rsplit("_s", 1)
			print(k, R.tag(arm, int(s)))
	else:
		raise SystemExit(__doc__)


if __name__ == "__main__":
	main(sys.argv[1:])
