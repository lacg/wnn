"""Controller DETERMINISM GATE helper (Luiz 17/11/2026) — used by scripts/ctrl_determinism_gate.sh.

  argv  <base.out> <run_dir>          print the gate's phased_ga argv (shell-quoted, one line)
  fp    <run_dir>                     write <run_dir>/fingerprints.yaml from the stage checkpoints
  compare <run_dir> <run_dir> [...]   compare runs; exit 1 on any mismatch

The gate run is the base recipe's EXACT argv (the run's `[argv]` line) shrunk to a small
budget — grid + 3 NEURONS gens, memory skipped, pop 8, 1000-step episodes, 2 VAL units —
on base seed 31337901 and test seeds 77770001-2: outside every report range (the report
units are 99990101..99990400), so a gate never touches a TEST unit.

What must be identical across runs (timing and memory-budget figures are stripped):
  * every GA gen line, GRID WINNER / expand line, stage-select HEADLINE and held-out line;
  * every `[gen-digest]` line (only runs that print them — ABI >= 56 Python);
  * fingerprints.yaml: per stage, sha256 over (genome.fingerprint()) of the saved population.
    `arch_sha` hashes the same genomes with cells ignored. A difference in `sha` alone on a
    label listed in GATE_EXPECT_CELLS_ONLY (e.g. GRID) is reported, not failed: CTRL-56
    (17/11/2026) made the stage-0 checkpoint carry trained cells for its 42 arch-only entries,
    so a pre-CTRL-56 leg and a post-CTRL-56 leg differ there by design.
"""
import copy
import os
import hashlib
import re
import shlex
import sys
from pathlib import Path

import yaml

# The helper's OWN file (fingerprints.yaml, a dict of {label: {n, sha, arch_sha}}) is read and written with plain
# libyaml, NOT wnn.io.research_yaml: `argv` and `fp` run under the LEG's src tree (the old leg = the parent's tree, which
# may predate WNN-12 and have no wnn.io — CTRL-148 12/12/2026: the ABI-89 leg died on `import wnn.io` before flying).
# The leg's tree is only needed for what must be the leg's: its phased_ga and its checkpoint loader (_entries).
_DUMPER = getattr(yaml, "CSafeDumper", yaml.SafeDumper)
_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def dump_fp(fp: dict, path: str) -> None:
	with open(path, "w") as f:
		yaml.dump(fp, f, Dumper=_DUMPER, sort_keys=True)


def load_fp(path: str) -> dict:
	with open(path) as f:
		return yaml.load(f, Loader=_LOADER)

GATE_SEED = "31337901"
GATE_TEST_SEEDS = ["77770001", "77770002"]
SET = {"--pop": "8", "--neurons-gens": "3", "--neurons-patience": "9", "--memory-gens": "1",
       "--eval-episodes": "20", "--memory-eval-episodes": "20", "--test-episodes": "10",
       "--calib-episodes": "30", "--val-units": "2", "--holdout-pop-sample": "2", "--steps": "1000",
       "--check-interval": "1", "--base-seed": GATE_SEED, "--skip-stages": "bits,connections,memory"}
DROP = ("--save-stage-checkpoints", "--save-winner", "--test-seeds")
KEEP = re.compile(r"Gen \d+/\d+:|GRID WINNER|\[expand |\[gen-digest\]|HEADLINE|MULTI-SEED|RESULT —|fit=.* hold=")
# CTRL-163 (20/12/2026): the solo stage-select hold path printed one report-only HELD-OUT block per candidate
# ("[<key>-VALHOLD<unit>]", consumed by nothing); the batched read (one scorer call per val unit) prints none. The hold
# values themselves are compared through the STAGE TABLE rows ("fit=... hold=... R=..."), so those blocks are skipped.
VALHOLD = re.compile(r"HELD-OUT REPORT \[[^\]]*-VALHOLD")
SECTION = re.compile(r"HELD-OUT REPORT \[|STAGE TABLE")
STRIP = [re.compile(p) for p in (
	r"\| [\d.]+s \(offspring[^\]]*\]", r"\[elapsed:[^\]]*\]", r"\(\d+(\.\d+)?s\)", r"\(\d+(\.\d+)?s/gen\)",
	r"\d+(\.\d+)?s/gen", r"in [\d.]+s")]


def build_argv(base_out: str, run_dir: str) -> list:
	toks = [l for l in open(base_out, errors="replace").read().splitlines() if l.startswith("[argv] ")]
	if len(toks) != 1:
		raise SystemExit(f"{base_out}: expected one [argv] line")
	toks = toks[0][len("[argv] "):].split()
	out, i = [], 0
	while i < len(toks):
		t = toks[i]
		if t in SET:
			out += [t, SET[t]]
			i += 2
			continue
		if t in DROP:
			i += 1
			while i < len(toks) and not toks[i].startswith("--"):
				i += 1
			continue
		out.append(t)
		i += 1
	for k, v in SET.items():
		if k not in out:
			out += [k, v]
	return out + ["--test-seeds", *GATE_TEST_SEEDS, "--save-stage-checkpoints", f"{run_dir}/ckpt",
	              "--save-winner", f"{run_dir}/winner.yaml.gz"]


def _entries(run_dir: str) -> list:
	from wnn.control.phased_ga import _stage_entries_from_checkpoints
	try:   # hashes only, never scores: arch-only entries are fine here
		return _stage_entries_from_checkpoints(f"{run_dir}/ckpt", top_k=10_000, allow_arch_only=True)
	except TypeError:   # a pre-CTRL-56 tree (the old leg) has no allow_arch_only and never refuses
		return _stage_entries_from_checkpoints(f"{run_dir}/ckpt", top_k=10_000)


def _arch_fp(g):
	a = copy.copy(g)
	a.cells = None
	return a.fingerprint()


def fingerprints(run_dir: str) -> dict:
	out = {}
	for label, _spec, res in _entries(run_dir):
		pop = list(getattr(res, "final_population", None) or [res.best_genome])
		h, ha = hashlib.sha256(), hashlib.sha256()
		for g in pop:
			h.update(repr(g.fingerprint()).encode() + b"\n")
			ha.update(repr(_arch_fp(g)).encode() + b"\n")
		out[label] = {"n": len(pop), "sha": h.hexdigest()[:16], "arch_sha": ha.hexdigest()[:16]}
	return out


def _fp_mismatches(ref_fp: dict, fp: dict) -> int:
	"""Count fingerprint mismatches; a cells-only difference on an expected label is reported only."""
	expect = {x for x in os.environ.get("GATE_EXPECT_CELLS_ONLY", "").split(",") if x}
	bad = 0
	for label in sorted(set(ref_fp) | set(fp)):
		a, b = ref_fp.get(label), fp.get(label)
		if a == b:
			continue
		cells_only = (a and b and a["n"] == b["n"] and a["sha"] != b["sha"]
		              and a.get("arch_sha") and a.get("arch_sha") == b.get("arch_sha"))
		if cells_only and label in expect:
			print(f"[gate] {label}: CELLS-ONLY fingerprint difference (architecture identical) — expected "
			      f"(GATE_EXPECT_CELLS_ONLY)")
			continue
		print(f"[gate] {label}: checkpoint fingerprints differ{' (cells only)' if cells_only else ''}:\n"
		      f"  A: {a}\n  B: {b}")
		bad += 1
	return bad


def norm_lines(run_dir: str) -> list:
	lines = []
	in_valhold = False
	for l in open(f"{run_dir}/run.out", errors="replace").read().splitlines():
		if SECTION.search(l):
			in_valhold = bool(VALHOLD.search(l))
		if KEEP.search(l) and not in_valhold:
			for p in STRIP:
				l = p.sub("", l)
			lines.append(re.sub(r"\s+", " ", l).strip())
	return lines


def compare(dirs: list) -> int:
	ref = dirs[0]
	ref_lines, ref_fp = norm_lines(ref), load_fp(f"{ref}/fingerprints.yaml")
	bad = 0
	for d in dirs[1:]:
		lines, fp = norm_lines(d), load_fp(f"{d}/fingerprints.yaml")
		has_dig = any("[gen-digest]" in l for l in lines) and any("[gen-digest]" in l for l in ref_lines)
		a = [l for l in ref_lines if has_dig or "[gen-digest]" not in l]
		b = [l for l in lines if has_dig or "[gen-digest]" not in l]
		print(f"[gate] {ref} vs {d}: {len(a)} vs {len(b)} compared lines (digests {'compared' if has_dig else 'NOT both present'})")
		for k, (x, y) in enumerate(zip(a, b)):
			if x != y:
				print(f"[gate] FIRST DIVERGENCE at compared line {k}:\n  A: {x}\n  B: {y}")
				bad += 1
				break
		if len(a) != len(b):
			print(f"[gate] line count differs: {len(a)} vs {len(b)}")
			bad += 1
		nfp = _fp_mismatches(ref_fp, fp)
		if nfp:
			bad += nfp
		else:
			print(f"[gate] checkpoint fingerprints identical: {fp}")
	print("[gate] PASS" if bad == 0 else f"[gate] FAIL ({bad})")
	return 1 if bad else 0


if __name__ == "__main__":
	cmd = sys.argv[1]
	if cmd == "argv":
		print(shlex.join(build_argv(sys.argv[2], sys.argv[3])))
	elif cmd == "fp":
		dump_fp(fingerprints(sys.argv[2]), f"{sys.argv[2]}/fingerprints.yaml")
	elif cmd == "compare":
		sys.exit(compare(sys.argv[2:]))
	else:
		raise SystemExit(__doc__)
