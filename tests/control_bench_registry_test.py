"""WNN-7: the run registry is DATA and reproduces the old ctrl83/cells.py registry exactly.

  1. the tracked seed resolves every id the old cells.py knew to the same tag, in the same ALL_CONTROLLERS order;
  2. resolution rules: a seed record beats the arm default; the last record of a kind wins;
  3. ensure_arm / ensure_seed are idempotent (no line when it already resolves so);
  4. concurrent appends from several processes never interleave or lose a line (flock);
  5. init refuses to overwrite an existing registry.
Run: python tests/control_bench_registry_test.py   (or pytest)
"""
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SEED = ROOT / "experiments" / "controller" / "registry_seed.yaml"
EXPECT = ROOT / "tests" / "fixtures" / "registry_old_cells_expect.yaml"

from wnn.io import research_yaml as ry  # noqa: E402
from wnn.control_bench.registry.run_registry import RunRegistry, init  # noqa: E402


def _copy_seed(td) -> Path:
	seed = ry.find(SEED)   # the tracked seed (its legacy .jsonl name until converted)
	p = Path(td) / f"runs{seed.suffix}"
	shutil.copyfile(seed, p)
	return p


def test_seed_reproduces_old_cells():
	os.environ["WNN_CTRL_REGISTRY"] = str(SEED)
	from wnn.control_bench.registry import controller_ids as ids
	e = ry.load(EXPECT)
	assert list(ids.all_controllers()) == e["all"]
	bad = {k: ids.wnn_tag(k) for k, t in e["tags"].items() if ids.wnn_tag(k) != t}
	assert not bad, list(bad.items())[:3]
	assert [list(r) for r in ids.RIVALS] == e["rivals"]
	assert not ids.is_wnn("mpcofA") and ids.is_wnn("l2bnmp_mocap_trl2_s1")
	# spot pins: the TRL2 base on a83, TR s4 on its a82 override, l2bnmi s6 on a74
	assert "_a83_" in ids.wnn_tag("l2bnmp_mocap_trl2_s1")
	assert "_a82_" in ids.wnn_tag("l2bnmp_mocap_tr_s4") and "_a78_" in ids.wnn_tag("l2bnmp_mocap_tr_s1")
	assert "_a74_" in ids.wnn_tag("l2bnmi_s6")


def test_resolution_rules_and_idempotence():
	with tempfile.TemporaryDirectory() as td:
		R = RunRegistry(_copy_seed(td))
		n0 = len(R.records())
		assert not R.ensure_arm("l2bnmp_mocap_trl2r", R.arms()["l2bnmp_mocap_trl2r"]["tag"], [1, 2, 3], "t")
		assert R.ensure_seed("l2bnmp_mocap_trl2r", 3, "C-X_a84_trl2r_full_s3", "t")
		assert R.tag("l2bnmp_mocap_trl2r", 3) == "C-X_a84_trl2r_full_s3"
		assert "_a83_" in R.tag("l2bnmp_mocap_trl2r", 2)
		assert not R.ensure_seed("l2bnmp_mocap_trl2r", 3, "C-X_a84_trl2r_full_s3", "t")
		# a later arm default never overrides a seed record
		R.append(dict(kind="arm", arm="l2bnmp_mocap_trl2r", tag="C-Y_a99_full_s{s}", seeds=list(range(1, 11)), source="t"))
		assert R.tag("l2bnmp_mocap_trl2r", 3) == "C-X_a84_trl2r_full_s3"
		assert R.tag("l2bnmp_mocap_trl2r", 2) == "C-Y_a99_full_s2"
		assert len(R.records()) == n0 + 2
		assert R.ensure_arm("newarm", "C-Z_a84_newarm_full_s{s}", [1, 2], "t")
		assert "newarm_s2" in R.controller_ids() and R.tag("newarm", 2) == "C-Z_a84_newarm_full_s2"


def _hammer(path, i):
	R = RunRegistry(path)
	for j in range(50):
		R.append(dict(kind="seed", arm="wnn", seed=1, tag=f"P{i}-{j}-" + "x" * 300, source="hammer"))


def test_concurrent_appends():
	with tempfile.TemporaryDirectory() as td:
		p = _copy_seed(td)
		n0 = len(RunRegistry(p).records())
		ps = [mp.Process(target=_hammer, args=(str(p), i)) for i in range(4)]
		for x in ps:
			x.start()
		for x in ps:
			x.join()
		recs = RunRegistry(p).records()   # every line parses: no interleaving
		assert len(recs) == n0 + 200
		assert sum(1 for r in recs if r.get("source") == "hammer") == 200


def test_init_refuses_overwrite():
	with tempfile.TemporaryDirectory() as td:
		p = Path(td) / "reg" / "runs.yaml"
		init(p, SEED)
		assert len(RunRegistry(p).records()) == len(list(ry.load_records(SEED)))
		try:
			init(p, SEED)
		except SystemExit:
			return
		raise AssertionError("init overwrote an existing registry")


if __name__ == "__main__":
	for name, fn in list(globals().items()):
		if name.startswith("test_"):
			fn()
			print(f"✓ {name}")
