"""The lineage gate: may this run be compared with its parent? (WNN-7)

mode "tree" (the parent ABI == the flying ABI): HEAD:src/wnn/control must be the pinned tree and clean — the old
drivers' tree_ok, unchanged.

mode "determinism" (an ABI move, e.g. TRL2 flew on 83, the remaining seeds fly on 84): `run()` flies
scripts/ctrl_determinism_gate.sh (reused, not copied) three times on the parent s<gate_seed> argv shrunk to the gate
budget — old = the parent ABI's wheel (ref_site) + the parent's src tree (ref_src); new1, new2 = the flying wheel
(new_site, else the installed one) + this checkout's src — then `compare new1 new2 old`. PASS = identical gen lines,
stage-select / held-out lines, gen digests and checkpoint fingerprints. It writes <story dir>/lineage_gate.yaml;
`verdict()` (checked before EVERY run) requires that file to say PASS for the CURRENT .so sha and control tree.
Cost: 3 legs x ~1.5 min wall (the ctrl107 legs took 84 s each), ~1-2 GB, and no other phased_ga alive (the gate
script refuses otherwise).
"""
import os
import subprocess
import time
from pathlib import Path

from wnn.control_bench.experiment import host_guard as H
from wnn.io import research_yaml as ry


def gate_path(paths, spec) -> Path:
	return paths.story_dir(spec.story) / "lineage_gate.yaml"


def _src(site: str, src: str) -> str:
	return f"{site}:{src}" if site else src


def _fly(paths, leg_dir: Path, src: str, base_out: str) -> int:
	script = str(paths.repo / "scripts" / "ctrl_determinism_gate.sh")
	return subprocess.run(["bash", script, "fly", str(leg_dir), src, base_out]).returncode


def run(paths, spec, parent_tag: str) -> dict:
	"""Fly the three legs and compare; writes and returns the verdict."""
	L = spec.lineage
	root = paths.story_dir(spec.story) / f"gate_abi{spec.abi}_ref{L.parent_abi}"   # 15/12: one story may gate two parents (CTRL-158 TWTMP / W2P)
	base_out = str(paths.run_out(parent_tag))
	legs = {"old": _src(L.ref_site, str(Path(L.ref_src))), "new1": _src(L.new_site, str(paths.src)),
	        "new2": _src(L.new_site, str(paths.src))}
	rcs = {leg: _fly(paths, root / leg, src, base_out) for leg, src in legs.items()}
	cmp = subprocess.run(["bash", str(paths.repo / "scripts" / "ctrl_determinism_gate.sh"), "compare",
	                      str(root / "new1"), str(root / "new2"), str(root / "old")],
	                     env={**os.environ, "GATE_SRC": str(paths.src)}, capture_output=True, text=True)
	(root / "compare.log").write_text(cmp.stdout + cmp.stderr)
	env = child_env(paths, L.new_site)
	tree, clean = H.control_tree(str(paths.repo))
	v = dict(passed=all(rc == 0 for rc in rcs.values()) and cmp.returncode == 0, legs=rcs, base=base_out,
	         abi=spec.abi, ref_abi=L.parent_abi, so_sha=H.so_sha(paths.python, env), tree=tree, tree_clean=clean,
	         utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), compare_tail=(cmp.stdout + cmp.stderr)[-600:])
	ry.dump(v, gate_path(paths, spec))
	return v


def child_env(paths, site: str) -> dict:
	return {**os.environ, "PYTHONPATH": _src(site, str(paths.src))}


def verdict(paths, spec, so_sha: str) -> str:
	"""'' when this run is comparable with its parent, else why not."""
	L = spec.lineage
	tree, clean = H.control_tree(str(paths.repo))
	if not clean:
		return "src/wnn/control has uncommitted edits"
	if L.mode == "tree":
		return "" if tree == L.tree else f"src/wnn/control is {tree[:8]}, not the pinned tree {L.tree[:8]}"
	p = gate_path(paths, spec)
	if not ry.exists(p):
		return f"no lineage gate verdict ({p}): run the driver with --gate first (box quiet, ~5 min)"
	v = ry.load(p)
	if not v.get("passed"):
		return f"the lineage gate FAILED ({p}): ABI {spec.abi} does not reproduce ABI {L.parent_abi} flag-off"
	if v.get("ref_abi") != L.parent_abi:
		return f"the lineage gate in {p} checked parent ABI {v.get('ref_abi')}, not this spec's parent ABI {L.parent_abi}: run --gate"
	if v.get("so_sha") != so_sha or v.get("tree") != tree:
		return f"the .so ({so_sha}) or control tree ({tree[:8]}) moved since the gate passed ({v.get('so_sha')}, {v.get('tree', '')[:8]})"
	return ""
