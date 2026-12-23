"""CTRL-167: the paper set's FRESH seed set (experiment.seed_base + seed_token) and its 2 slots (experiment.slots).

  1. the fresh seeds differ from the legacy ones: run sN flies --base-seed 167000000 + N, and for N = 1..100 neither that
     base nor the train / test / val seeds derived from it (wnn.seeds.derive_seeds), nor the 20 VAL units, meet the legacy
     31337000 + N set (N = 1..1000) or the 35 TEST units;
  2. they are deterministic: the same spec builds the same argv twice, and the derived seeds are a pure function of N;
  3. the tag / controller id carry the token, never a legacy tag or id of the same recipe;
  4. the spec refuses an unsafe fresh set (token without base, base near the legacy one, no pinned parent seed, an arm
     without the token) and a slot count above the heavy-runner ceiling;
  5. the paper spec (experiments/controller/ctrl167_paper.toml) loads: 4 arms x QUAD + BINARY, seed-major, s1-s30, 2 slots,
     the DWC pairing wired to its base arm (registry/mlp_ids.py PAIRS['dwc']);
  6. slots: a finished run is landed while the other flies; heavy-runner patterns never match pgrep itself.
Run: python tests/control_bench_ctrl167_seed_base_test.py   (or pytest)
"""
import dataclasses as dc
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wnn.control_bench.experiment import arm_argv as AA  # noqa: E402
from wnn.control_bench.experiment import host_guard as H  # noqa: E402
from wnn.control_bench.experiment.driver import ExperimentDriver  # noqa: E402
from wnn.control_bench.experiment.spec import (LEGACY_SEED_BASE, ArmSpec, ExperimentSpec, LineageSpec,  # noqa: E402
                                               ScoringSpec, load)
from wnn.seeds import derive_seeds  # noqa: E402

SPEC = ROOT / "experiments" / "controller" / "ctrl167_paper.toml"
PARENT = "l2bnmp_mocap_trpl2h5otb10twtm"
PTAG = f"C-S2-d_wposx2_a89_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_{PARENT}_full_s1"
TEST_UNITS = set(range(99990101, 99990136))
N_FRESH, N_LEGACY = 100, 1000


def _spec(arms=None, seed_base=167000000, seed_token="ps167", parent_seed=1, queue=(("b", 1), ("b", 2))) -> ExperimentSpec:
	arms = arms or (ArmSpec("b", "ps167_twtmmg_bin", "", add=(("--select-hold", ("gate",)),)),)
	return ExperimentSpec(story="CTRL-167", log_tag="T", prereg="", abi=113, parent_arm=PARENT, arms=arms, queue=queue,
	                      lineage=LineageSpec(parent_abi=113, mode="tree"), scoring=ScoringSpec(),
	                      parent_seed=parent_seed, seed_base=seed_base, seed_token=seed_token)


def _driver(spec) -> ExperimentDriver:
	d = ExperimentDriver.__new__(ExperimentDriver)
	d.spec = spec
	return d


def _derived(bases) -> set:
	return {x for b in bases for x in derive_seeds(b, 0)}


def _val_units(bases, n=20) -> set:
	return {derive_seeds(b, 0)[2] + i for b in bases for i in range(n)}


def test_fresh_seeds_differ_from_legacy():
	sp = _spec()
	fresh = [sp.seed_of(s) for s in range(1, N_FRESH + 1)]
	legacy = [LEGACY_SEED_BASE + s for s in range(1, N_LEGACY + 1)]
	assert fresh[0] == 167000001 and fresh[-1] == 167000100 and len(set(fresh)) == N_FRESH
	assert not set(fresh) & set(legacy), "a fresh base seed equals a legacy one"
	assert not _derived(fresh) & _derived(legacy), "a derived train/test/val seed of the fresh set equals a legacy one"
	assert not _val_units(fresh) & _val_units(legacy), "a fresh VAL unit equals a legacy VAL unit"
	assert not _val_units(fresh) & TEST_UNITS and not _derived(fresh) & TEST_UNITS
	legacy_spec = dc.replace(sp, seed_base=0, seed_token="")
	assert [legacy_spec.seed_of(s) for s in (1, 5)] == [31337001, 31337005]   # every spec before CTRL-167: unchanged


def test_fresh_seeds_are_deterministic():
	sp = _spec()
	assert [derive_seeds(sp.seed_of(s), 0) for s in (1, 2, 30)] == [derive_seeds(sp.seed_of(s), 0) for s in (1, 2, 30)]
	assert load(str(SPEC)).seed_of(7) == load(str(SPEC)).seed_of(7) == 167000007
	argv = (f"--pop 50 --base-seed 31337001 --test-seeds 1 2 --save-stage-checkpoints logs/controller/ctrl48/ckpt_{PTAG} "
	        f"--save-winner logs/controller/ctrl48/{PTAG}_winner.yaml.gz --memory-mode BINARY")
	d = _driver(sp)
	with tempfile.TemporaryDirectory() as td:
		out = Path(td) / f"{PTAG}.out"
		out.write_text(f"[argv] {argv}\n")
		for s in (1, 2):
			tag = AA.arm_tag(PTAG, PARENT, "ps167_twtmmg_bin", 113, s)
			one = AA.build(str(out), PTAG, tag, d.arm_ops("b", s), "/logs")
			assert one == AA.build(str(out), PTAG, tag, d.arm_ops("b", s), "/logs"), "the same run built twice differs"
			assert one[one.index("--base-seed") + 1] == str(167000000 + s) and one.count("--base-seed") == 1
			assert one[-2:] == ["--select-hold", "gate"]


def test_tags_carry_the_token():
	for s in (1, 2, 30):
		tag = AA.arm_tag(PTAG, PARENT, "ps167_twtmmg_bin", 113, s)
		assert tag.endswith(f"_gt_ps167_twtmmg_bin_full_s{s}") and "_a113_" in tag
		old = AA.arm_tag(PTAG, PARENT, "l2bnmp_mocap_trpl2h5otb10twtmmg", 113, s)
		assert tag != old and "ps167" not in old
	d = _driver(load(str(SPEC)))
	assert d.cid("twtmmg_bin", 1) == "ps167_twtmmg_bin_s1" and d.cid("twtmmw2_quad", 30) == "ps167_twtmmw2_quad_s30"
	assert d.declared_seeds("twtmmg_bin") == list(range(1, 31))   # the registry arm declares every queued seed


def _refused(old: str, new: str) -> bool:
	"""Does the paper spec with `old` replaced by `new` fail to load?"""
	text = SPEC.read_text()
	assert text.count(old) == 1, old
	with tempfile.TemporaryDirectory() as td:
		p = Path(td) / "s.toml"
		p.write_text(text.replace(old, new))
		try:
			load(str(p))
		except SystemExit:
			return True
	return False


def test_unsafe_fresh_sets_are_refused():
	assert _refused("seed_base = 167000000", "seed_base = 31337500")    # inside the legacy span
	assert _refused("seed_base = 167000000\n", "")                      # token without base
	assert _refused("\nseed = 1\n", "\n")                               # no pinned parent seed
	assert _refused('seed_token = "ps167"', 'seed_token = "ps168"')     # the arms lack the token
	assert _refused("slots = 1", "slots = 3")                           # above the heavy-runner ceiling
	assert not _refused("slots = 1", "slots = 2")


def test_paper_spec():
	from wnn.control_bench.registry import mlp_ids as M
	s = load(str(SPEC))
	assert s.slots == 1 and s.seed_token == "ps167" and s.parent_seed == 1 and s.parent_arm == PARENT
	assert len(s.arms) == 4 and len(s.queue) == 4 * 30
	assert [a for a, _ in s.queue[:4]] == [f"{n}_{m}" for n in ("twtmmg", "twtmmw2") for m in ("bin", "quad")]
	assert [x for _, x in s.queue] == [n for n in range(1, 31) for _ in range(4)]   # seed-major
	for a in s.arms:
		if a.id.endswith("_quad"):
			bin_ = s.arm(a.id.replace("_quad", "_bin"))
			assert a.pair == bin_.registry_arm and a.remove == ("--write-rule", "--vote-share")
			assert a.replace == (("--memory-mode", ("QUAD_WEIGHTED",)),)
			assert a.add == bin_.add + (("--output-decode", ("antagonist",)),)   # the pair differs in the cells only
	assert M.PAPER_SET_ARM == s.arm("twtmmg_bin").registry_arm and M.PAPER_SET_ARM.startswith(M.PAPER_SET_SEED_TOKEN + "_")
	ids = [k for k in M.PAIR_IDS if k.startswith(("mlpdwcb1_", "mlpdwcb2_"))]   # the queued DWC rows; mlpdwcp* = the CTRL-172
	# pilot seeds, mlpdwcb1x_* = the CTRL-181 stronger DWC: registered, not queued yet (it needs its grid ruling first)
	assert len([k for k in ids if k.startswith("mlpdwcb1_")]) == 30 and len([k for k in ids if k.startswith("mlpdwcb2_")]) == 10
	assert M.base_id("mlpdwcb2_s7") == "ps167_twtmmg_bin_s7" and M.is_dwc("mlpdwcb1_s30") and not M.is_mlp("mlpdwcb2_s11")
	dwc = {k for r in s.rivals for n in r.seeds for k in r.scored_ids(n) if k.startswith("mlpdwc")}
	assert dwc == set(ids) and not s.controllers   # every DWC id is scored by the rival lane, none by hand


class FakeProc:
	def __init__(self, rc):
		self.returncode = rc

	def poll(self):
		return self.returncode


def test_reap_lands_finished_runs_only():
	d = _driver(dc.replace(_spec(), slots=2))
	landed = []
	d.land = lambda arm_id, s, tag, rc: landed.append((tag, rc))
	left = d.reap([("b", 1, "t1", FakeProc(0)), ("b", 2, "t2", FakeProc(None))], block=False)
	assert landed == [("t1", 0)] and [x[2] for x in left] == ["t2"]


def test_heavy_runner_patterns_never_match_pgrep():
	for pat in (H.PHASED_GA, H.TEACHER_FREE, H.IDS_FLOW):
		assert "[" in pat and not pat.startswith("-"), pat   # WNN-17: bracketed, and no leading '-' (a pgrep option)
	assert isinstance(H.heavy_runners(), int)


def test_paper_rivals_retrained_on_the_fresh_seeds():
	"""Luiz 21/12 ~10:05: MLP (c) 2x555 and SF-PPO 3x256 retrained on the paper seeds, paired with the same base sN."""
	from wnn.control_bench.registry import mlp_ids as M
	from wnn.control_bench.tables.constants import MLP_MIN_RE
	s = load(str(SPEC))
	rv = {r.id: r for r in s.rivals}
	rv = {k: v for k, v in rv.items() if k in ("psc5", "pssfr")}
	assert set(rv) == {"psc5", "pssfr"} and all(r.after == "twtmmg_bin" and r.seeds == tuple(range(1, 31)) for r in rv.values())
	for r in rv.values():
		assert all(r.controller_id(n) in M.PAIR_IDS for n in r.seeds)
		assert M.base_id(r.controller_id(7)) == s.arm(r.after).registry_arm + "_s7"   # paired with the same base run sN
	assert rv["psc5"].argv("py", 12)[3:] == ["wnn.control_bench.rivals.mlp_trainer", "--pair", "ps", "--arm", "c5", "--seed", "12"]
	assert "--iterations" in rv["pssfr"].command and rv["pssfr"].command[-1] == str(M.PAIRS["pssf"]["arms"]["r"]["iterations"])
	assert M.PAIRS["ps"]["arms"]["c5"] == M.PAIRS["tr"]["arms"]["c5"] and M.PAIRS["pssf"]["arms"]["r"] == M.PAIRS["trsf"]["arms"]["r"]
	assert 30 in M.all_seeds() and MLP_MIN_RE.search("MLP mlppssfr_s3 TRAIN done (170 min)").group(1) == "mlppssfr_s3"


class FakeDriver:
	"""The parts of ExperimentDriver the rival lane uses."""
	def __init__(self, spec, out_dir):
		self.spec, self.out_dir, self.lines, self.scored, self.done_runs = spec, Path(out_dir), [], [], set()

	def tag(self, arm_id, s):
		return f"{arm_id}_s{s}"

	def cid(self, arm_id, s):
		return f"{arm_id}_s{s}"

	def done_marker(self, tag):
		return type("M", (), {"exists": lambda _s, t=tag: t in self.done_runs})()

	def stopped(self, s):
		return ""

	def log(self, msg):
		self.lines.append(msg)

	def spawn_rival_scoring(self, r, s):
		self.scored.append(r.controller_id(s))


def test_rival_lane_waits_for_its_paired_run_and_lands():
	from wnn.control_bench.experiment.rival_lane import RivalLane
	s = load(str(SPEC))
	with tempfile.TemporaryDirectory() as td:
		d = FakeDriver(s, td)
		lane = RivalLane(d)
		assert [(r.id, n) for r, n in lane.items()[:4]] == [("psc5", 1), ("pssfr", 1), ("dwcb1grid", 1), ("dwcb2", 1)]   # seed-major
		assert not any(lane.ready(r, n) for r, n in lane.items())   # no paired run done yet
		d.done_runs.add("twtmmg_bin_s1")
		r, n = next((r, n) for r, n in lane.items() if lane.ready(r, n))
		assert (r.id, n) == ("psc5", 1)
		lane.flying = (r, n, FakeProc(0), 0.0)
		lane.land()
		assert lane.done_marker(r, n).exists() and d.scored == ["mlppsc5_s1"]
		assert any(l.startswith("MLP mlppsc5_s1 TRAIN done (") for l in d.lines)
		lane.ids_idle = lambda: True
		assert [(x.id, m) for x, m in lane.items() if lane.ready(x, m)] == [("pssfr", 1), ("dwcb1grid", 1), ("dwcb2", 1)]


def _land(lane, r, n, rc=0):
	lane.flying = (r, n, FakeProc(rc), 0.0)
	lane.land()


def test_dwc_gates_grid_pick_fixed_gpu():
	"""B1: grid s1-s3 (VAL only, nothing scored) -> pick (scores s1-s3) -> fixed s4-s30 only once the pick file exists;
	B2 only while IDS is idle."""
	from wnn.control_bench.experiment.rival_lane import RivalLane
	from wnn.control_bench.rivals.dwc import dwc_hp_grid as G
	s = load(str(SPEC))
	rv = {r.id: r for r in s.rivals}
	assert [dict(x) for x in G.GRID] == [dict(lr=lr, epochs=e) for lr in (3e-4, 1e-3) for e in (4, 16)]
	assert rv["dwcb1grid"].seeds == G.GRID_SEEDS and "grid" in rv["dwcb1grid"].command
	assert rv["dwcb1"].seeds == tuple(range(4, 31)) and "fixed" in rv["dwcb1"].command and rv["dwcb2"].seeds == tuple(range(1, 11))
	with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as data:
		import os
		os.environ["CTRL168_DATA"] = data
		import importlib
		from wnn.control_bench.registry import mlp_ids as M
		importlib.reload(M)
		d = FakeDriver(s, td)
		lane = RivalLane(d)
		d.done_runs.update(f"twtmmg_bin_s{n}" for n in range(1, 31))
		lane.ids_idle = lambda: False
		assert not lane.ready(rv["dwcb2"], 1), "B2 started while an IDS flow runs"
		lane.ids_idle = lambda: True
		assert lane.ready(rv["dwcb2"], 1)
		assert not lane.ready(rv["dwcb1pick"], 3) and not lane.ready(rv["dwcb1"], 4)   # no grid yet
		for n in (1, 2, 3):
			_land(lane, rv["dwcb1grid"], n)
		assert d.scored == [], "the grid scored something (it reads VAL only; TEST waits for the pick)"
		assert rv["dwcb1grid"].scored_ids(1) == () and lane.ready(rv["dwcb1pick"], 3)
		_land(lane, rv["dwcb1pick"], 3)
		assert d.scored == ["dwcb1pick_s3"] and rv["dwcb1pick"].scored_ids(3) == ("mlpdwcb1_s1", "mlpdwcb1_s2", "mlpdwcb1_s3")
		assert not lane.ready(rv["dwcb1"], 4), "B1 s4 started before the pick file exists"
		Path(data, "dwcb1_pick.yaml").write_text("picked: 0\n")
		assert lane.ready(rv["dwcb1"], 4) and lane.ready(rv["dwcb1"], 30)
		del os.environ["CTRL168_DATA"]
		importlib.reload(M)


if __name__ == "__main__":
	for name, fn in list(globals().items()):
		if name.startswith("test_"):
			fn()
			print("ok", name)
