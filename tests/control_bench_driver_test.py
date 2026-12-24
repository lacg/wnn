"""WNN-7: the generic experiment driver's pure parts (no training, no scoring, no wheel needed).

  1. arm_tag: ABI token + arm name; arm_argv.build: save paths renamed, replace / add / remove structural, every other
     segment untouched; refusals (flag missing / duplicated / parent tag outside a save path);
  2. the tracked specs load (ctrl109: queue, arms, lineage; ctrl108: score-only entries);
  3. the scoring plan: the C109Q stage list -> the 16 commands per run, envs as the old driver passed them;
  4. the END-line helpers (row, rss_of, wall_of) on a synthetic .out;
  5. the lineage verdict: missing / failed / moved / passing;
  6. CTRL-170 kind teacher_free: the ctrl170 spec loads, each run is its arm command ({seed} substituted), the .out /
     .done live in the story dir, the verdict line is the command's PASS / FAIL / REFERENCE line, kind refusals.
Run: python tests/control_bench_driver_test.py   (or pytest)
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wnn.io import research_yaml as ry  # noqa: E402
from wnn.control_bench.experiment import arm_argv as AA  # noqa: E402
from wnn.control_bench.experiment import lineage_gate as LG  # noqa: E402
from wnn.control_bench.experiment import scoring_plan as SP  # noqa: E402
from wnn.control_bench.experiment.driver import row, rss_of, wall_of  # noqa: E402
from wnn.control_bench.experiment.spec import ArmSpec, load  # noqa: E402
from wnn.control_bench.paths import BenchPaths  # noqa: E402

PTAG = "C-S2-d_wposx2_a83_rf_c200_gt_l2bnmp_mocap_trl2_full_s3"
ARGV = (f"--pop 50 --track-input-range ar=0.1:7,ev=0.01:2 --test-seeds 1 2 3 --save-stage-checkpoints logs/controller/ctrl48/ckpt_{PTAG} "
        f"--max-cells 10 --save-winner logs/controller/ctrl48/{PTAG}_winner.yaml.gz --track fig8 --max-cells 20")


LOGS = "/shared/logs/controller"


def test_anchor_save():
	"""Save paths are anchored at the shared logs root whatever checkout phased_ga runs in (12/12/2026 cwd bug)."""
	assert AA.anchor_save("logs/controller/ctrl48/x.yaml.gz", LOGS) == f"{LOGS}/ctrl48/x.yaml.gz"
	assert AA.anchor_save("/abs/x", LOGS) == "/abs/x"
	try:
		AA.anchor_save("elsewhere/x", LOGS)
	except SystemExit:
		return
	raise AssertionError("accepted a relative save path outside logs/controller/")


def _out(td, argv=ARGV) -> str:
	p = Path(td) / f"{PTAG}.out"
	p.write_text(f"junk\n[argv] {argv}\nmore\n")
	return str(p)


def test_arm_tag():
	t = AA.arm_tag(PTAG, "l2bnmp_mocap_trl2", "l2bnmp_mocap_trl2r", 84, 3)
	assert t == "C-S2-d_wposx2_a84_rf_c200_gt_l2bnmp_mocap_trl2r_full_s3"
	# [parent] seed pinned: a new seed of a flown recipe moves only the seed suffix (and the same arm name may repeat)
	assert AA.arm_tag(PTAG, "l2bnmp_mocap_trl2", "l2bnmp_mocap_trl2", 88, 5) == "C-S2-d_wposx2_a88_rf_c200_gt_l2bnmp_mocap_trl2_full_s5"


def test_parent_seed_build():
	"""A pinned parent seed: the s5 run is the parent's s3 argv with --base-seed moved and the tag renamed, nothing else."""
	from wnn.control_bench.experiment.driver import ExperimentDriver
	from wnn.control_bench.experiment.spec import ExperimentSpec, LineageSpec, ScoringSpec
	argv = ARGV + " --base-seed 31337003"
	arm = ArmSpec("x", "l2bnmp_mocap_trl2", "")
	sp = ExperimentSpec(story="T", log_tag="T", prereg="", abi=88, parent_arm="l2bnmp_mocap_trl2", arms=(arm,),
	                    queue=(("x", 5),), lineage=LineageSpec(parent_abi=88, mode="tree"), scoring=ScoringSpec(),
	                    parent_seed=3)
	d = ExperimentDriver.__new__(ExperimentDriver)
	d.spec = sp
	ops = d.arm_ops("x", 5)
	assert ops.replace == (("--base-seed", ("31337005",)),)
	tag = AA.arm_tag(PTAG, "l2bnmp_mocap_trl2", "l2bnmp_mocap_trl2", 88, 5)
	with tempfile.TemporaryDirectory() as td:
		r = AA.build(_out(td, argv), PTAG, tag, ops, LOGS)
		assert r[r.index("--base-seed") + 1] == "31337005" and f"{LOGS}/ctrl48/ckpt_{tag}" in r and not any(PTAG in x for x in r)
	sp0 = ExperimentSpec(**{**sp.__dict__, "parent_seed": 0})
	d.spec = sp0
	assert d.arm_ops("x", 5) is arm   # unpinned: the arm's own ops, unchanged


def test_build_replace_add_remove():
	tag = AA.arm_tag(PTAG, "l2bnmp_mocap_trl2", "l2bnmp_mocap_trpl2", 84, 3)
	with tempfile.TemporaryDirectory() as td:
		out = _out(td)
		r = AA.build(out, PTAG, tag, ArmSpec("x", "a", "", replace=(("--track-input-range", ("ar=0.1:17,ev=0.01:2",)),)), LOGS)
		assert r[r.index("--track-input-range") + 1] == "ar=0.1:17,ev=0.01:2"
		assert r.count("--max-cells") == 1 and r[r.index("--max-cells") + 1] == "20"   # deduped: last wins
		assert f"{LOGS}/ctrl48/ckpt_{tag}" in r and f"{LOGS}/ctrl48/{tag}_winner.yaml.gz" in r and not any(PTAG in x for x in r)
		a = AA.build(out, PTAG, tag, ArmSpec("x", "a", "", add=(("--alt-integral", ("pi",)),)), LOGS)
		assert a[-2:] == ["--alt-integral", "pi"]
		d = AA.build(out, PTAG, tag, ArmSpec("x", "a", "", remove=("--track",)), LOGS)
		assert "--track" not in d and "fig8" not in d


def test_build_refusals():
	with tempfile.TemporaryDirectory() as td:
		out = _out(td)
		for arm in (ArmSpec("x", "a", "", replace=(("--alt-integral", ("pi",)),)),   # not in the parent
		            ArmSpec("x", "a", "", add=(("--pop", ("8",)),))):                  # already in the parent
			try:
				AA.build(out, PTAG, "T", arm, LOGS)
			except SystemExit:
				continue
			raise AssertionError(f"accepted {arm}")
		bad = _out(td, ARGV + f" --note {PTAG}")
		try:
			AA.build(bad, PTAG, "T", ArmSpec("x", "a", ""), LOGS)
		except SystemExit:
			return
		raise AssertionError("accepted the parent tag outside a save path")


def test_specs_load():
	s = load(str(ROOT / "experiments" / "controller" / "ctrl109.toml"))
	assert s.abi == 84 and s.queue == (("trl2r", 3), ("trpl2", 3)) and s.lineage.mode == "determinism"
	assert s.arm("trpl2").add == (("--alt-integral", ("pi",)),) and s.arm("trpl2").allow_ec == ("alt_integral",)
	assert s.lineage.parent_abi == 83 and s.parent_arm == "l2bnmp_mocap_trl2"
	m = load(str(ROOT / "experiments" / "controller" / "ctrl108.toml"))
	assert [e.id for e in m.controllers] == ["mlptrc5_s3", "mlptrc5_s4", "mlptrc5_s5"] and not m.queue
	assert m.controllers[0].env == (("OMP_NUM_THREADS", "2"),) and m.controllers[0].threads == 6
	c = load(str(ROOT / "experiments" / "controller" / "ctrl155.toml"))   # CTRL-155: an arm may declare ctbr keys it moves
	assert c.arm("trpl2h5otb10twtma").allow_ctbr == ("absolute_banks",) and c.arm("trpl2h5otb10twtmu").allow_ctbr == ()


def test_ctrl127_spec_two_preregs_interleaved_satobs():
	s = load(str(ROOT / "experiments" / "controller" / "ctrl127.toml"))
	assert s.preregs() == ("docs/ctrl128_input_outer_range_prereg.md", "docs/ctrl129_bpf10_prereg.md")
	assert s.queue == (("trpl2h5o", 1), ("trpl2h5b10", 1), ("trpl2h5o", 2), ("trpl2h5b10", 2), ("trpl2h5o", 3), ("trpl2h5b10", 3))
	ob = [x for x in SP.steps("k_s1", "p_s1", s.scoring.stages, s.scoring, 2) if "--student-obs" in x.args]
	assert len(ob) == 1 and ob[0].args == ("k_s1", "--student-obs", "32", "--student-T", "3.5,5.5,hold", "--seed", "116")
	one = load(str(ROOT / "experiments" / "controller" / "ctrl123.toml"))
	assert one.preregs() == ("docs/ctrl123_trpl2h5_attref_now_prereg.md",)


def test_scoring_plan():
	s = load(str(ROOT / "experiments" / "controller" / "ctrl109.toml"))
	st = SP.steps("k_s3", "p_s3", s.scoring.stages, s.scoring, 2)
	assert len(st) == 16 and [x.label for x in st[:4]] == ["TRACK", "TRACK", "ALLIN", "ALLIN"]
	assert st[0].args == ("score", "k_s3", "--T", "15,5.5,3.5", "--cell", "all")
	assert dict(st[2].env) == {"RAYON_NUM_THREADS": "2"}                       # allin: the sensor via its flag
	probes = [x for x in st if x.label == "PROBE"]
	assert len(probes) == 9 and probes[2].args[0] == "report" and dict(probes[2].env).get("ALLIN_POS_SENSOR") == dict(probes[0].env)["ALLIN_POS_SENSOR"] and "RAYON_NUM_THREADS" not in dict(probes[2].env) and not probes[2].nice
	each = SP.steps("m", "", ("track:nom@5.5,3.5/each",), s.scoring, 6)
	assert [x.args[3] for x in each] == ["5.5", "3.5"]
	assert st[0].argv("PY")[:5] == ["nice", "-n", "15", "PY", "-m"]


def test_end_line_helpers():
	with tempfile.TemporaryDirectory() as td:
		p = Path(td) / "r.out"
		p.write_text("[stage-select] HEADLINE stage=MEMORY genome=MEMORY#2 x\n"
		             "[test-seeds] HEADLINE-MEMORY#2 MULTI-SEED stable=99.1±0.2  err=1.23±0.1  steady=0.98±0.1 "
		             "pos=0.21 pos_hold=0.1 dz_hold=0.02 stable_fail=3/3500\n"
		             "  Total wall time: 61.8 min (3708s)\n   6770000000  maximum resident set size\n")
		assert row(p) == ("genome=MEMORY#2 stable=99.1±0.2  err=1.23±0.1  steady=0.98±0.1 pos=0.21 pos_hold=0.1 "
		                  "dz_hold=0.02 stable_fail=3/3500 ")
		assert rss_of(p) == "6.77GB" and wall_of(p) == "61.8 min"


def test_lineage_verdict():
	s = load(str(ROOT / "experiments" / "controller" / "ctrl109.toml"))
	with tempfile.TemporaryDirectory() as td:
		P = BenchPaths(logs=Path(td), repo=ROOT, python=sys.executable)
		orig = LG.H.control_tree
		LG.H.control_tree = lambda repo: ("tree1", True)
		try:
			assert "no lineage gate verdict" in LG.verdict(P, s, "sha1")
			g = LG.gate_path(P, s)
			g.parent.mkdir(parents=True)
			ry.dump(dict(passed=False), g)
			assert "FAILED" in LG.verdict(P, s, "sha1")
			ry.dump(dict(passed=True, so_sha="sha1", tree="tree1", ref_abi=s.lineage.parent_abi + 1), g)
			assert "parent ABI" in LG.verdict(P, s, "sha1")   # 15/12: a PASS for another parent (CTRL-158 TWTMP vs W2P) is not reused
			ry.dump(dict(passed=True, so_sha="sha1", tree="tree1", ref_abi=s.lineage.parent_abi), g)
			assert LG.verdict(P, s, "sha1") == "" and "moved" in LG.verdict(P, s, "sha2")
			LG.H.control_tree = lambda repo: ("tree1", False)
			assert "uncommitted" in LG.verdict(P, s, "sha1")
		finally:
			LG.H.control_tree = orig



def test_ctrl170_teacher_free_spec():
	from wnn.control_bench.experiment.teacher_free_driver import TeacherFreeDriver, verdict_line
	sp = load(str(ROOT / "experiments/controller/ctrl170.toml"))
	assert sp.kind == "teacher_free" and sp.abi == 107 and sp.lineage.mode == "tree"
	assert [a for a, _ in sp.queue] == ["ref_r2lq", "ref_base", "r3q", "r3b", "rpiq", "rpib"] and {s for _, s in sp.queue} == {1}
	with tempfile.TemporaryDirectory() as d:
		P = BenchPaths(logs=Path(d), repo=ROOT, python="python")
		drv = TeacherFreeDriver(sp, paths=P, dry=True)
		assert drv.build("r3q", 1) == ["wnn.control_bench.teacher_free.val_gate", "--arm", "r3q", "--seed", "1", "--threads", "2"]
		assert drv.tag("rpib", 1) == "ctrl170rpib_s1" and drv.done_marker("x").parent == drv.out_dir == Path(d) / "ctrl170"
		assert drv.resolve_problem("r3q", 1, []) == "" and drv.spawn_scoring("r3q", 1) is None
		out = Path(d) / "x.out"
		out.write_text("[ctrl147-gate] trained ...\nPASS  ctrl170r3q_s1  HOLD gate  (a) ...\n[ctrl147-gate] -> y.yaml\n")
		assert verdict_line(out).startswith("PASS  ctrl170r3q_s1")
		bad = sp.arm("r3q").command + ("--val-units", "2")
		try:
			drv.check_invariants("r3q", 1, list(bad))
			raise AssertionError("a SMOKE flag passed the ctrl170 invariants")
		except SystemExit:
			pass


def test_ctrl170_heading_queue_beside_the_paper_set():
	"""slots = 2 on a teacher-free spec: it flies beside another heavy runner, its own runs one at a time (23/12: the
	slots > 1 path called parent_tag, which a teacher-free arm does not have)."""
	from wnn.control_bench.experiment.teacher_free_driver import TeacherFreeDriver
	sp = load(str(ROOT / "experiments/controller/ctrl170_heading.toml"))
	assert sp.slots == 2 and [a for a, _ in sp.queue] == ["r3qh", "r3bh"]
	with tempfile.TemporaryDirectory() as d:
		drv = TeacherFreeDriver(sp, paths=BenchPaths(logs=Path(d), repo=ROOT, python="python"), dry=True)
		flown = []
		drv.fly = lambda arm, s, toks, so: flown.append((arm, s, toks[-3])) or 0
		assert drv.fly_queue("q", "sha", []) == [] and [f[:2] for f in flown] == [("r3qh", 1), ("r3bh", 1)]
		assert drv.build("r3bh", 1)[-4:-2] == ["--heading-weight", "1"]


def test_spec_kind_refusals():
	with tempfile.TemporaryDirectory() as d:
		for body in ('kind = "teacher_free"\n[[arm]]\nid = "a"\nregistry_arm = "x"\n',
		             'kind = "nope"\n', '[[arm]]\nid = "a"\nregistry_arm = "x"\ncommand = ["m"]\n'):
			head, _, arms = body.partition("[[arm]]")
			p = Path(d) / "s.toml"
			p.write_text(f'[experiment]\nstory = "CTRL-0"\nlog_tag = "T"\nabi = 1\n{head}' + (f"[[arm]]{arms}" if arms else ""))
			try:
				load(str(p))
				raise AssertionError(f"accepted {body!r}")
			except SystemExit:
				pass


if __name__ == "__main__":
	for name, fn in list(globals().items()):
		if name.startswith("test_"):
			fn()
			print(f"✓ {name}")


def test_train_env_keeps_the_gpu_scorer():
	"""04/12: child_env forced WNN_CONTROLLER_GPU_EVAL=0 onto phased_ga too -> --select-tail RuntimeError at the
	headline select (per-episode rows are GPU-scorer only). Training gets the GPU scorer, the scorers keep CPU."""
	import os
	from wnn.control_bench.experiment.driver import ExperimentDriver
	with tempfile.TemporaryDirectory() as td:
		os.environ["WNN_CTRL_REGISTRY"] = str(Path(td) / "runs.yaml")
		os.environ["WNN_CONTROLLER_GPU_EVAL"] = "0"   # even an inherited CPU setting must not reach training
		try:
			d = ExperimentDriver(load(str(ROOT / "experiments" / "controller" / "ctrl109.toml")), dry=True)
			assert d.child_env()["WNN_CONTROLLER_GPU_EVAL"] == "0"
			assert "WNN_CONTROLLER_GPU_EVAL" not in d.train_env()
		finally:
			os.environ.pop("WNN_CTRL_REGISTRY", None)
			os.environ.pop("WNN_CONTROLLER_GPU_EVAL", None)


def test_kernel_problem():
	"""CTRL-160: a controller the Metal kernel cannot hold is refused before launch (TWTMMP, 43 rows x window 4)."""
	from types import SimpleNamespace
	from wnn.control_bench.experiment.resolve_check import kernel_problem
	a101 = SimpleNamespace(METAL_MAX_FEATURES=48, METAL_MAX_RING_FLOATS=168)
	a102 = SimpleNamespace(METAL_MAX_FEATURES=48, METAL_MAX_RING_FLOATS=192)
	assert kernel_problem(41, 4, a101) == ""
	assert "172 floats" in kernel_problem(43, 4, a101)
	assert kernel_problem(43, 4, a102) == "" and kernel_problem(48, 4, a102) == ""
	assert kernel_problem(49, 1, a102) != ""


def test_spec_path_is_absolute():
	"""04/12: spawn_scoring runs `python -m ...experiment <spec.path> --score-run` with cwd=/tmp; a relative spec path
	(the driver launched as `... experiments/controller/ctrl109.toml`) made every post-END scoring flow die on start."""
	import os
	old = os.getcwd()
	try:
		os.chdir(ROOT)
		p = load("experiments/controller/ctrl109.toml").path
	finally:
		os.chdir(old)
	assert os.path.isabs(p) and Path(p).exists()


def test_frozen_status_is_exact():
	"""A 'FROZEN-READY' draft is not frozen (C144Q 09/12: the old substring check let the draft through)."""
	from wnn.control_bench.experiment.driver import FROZEN_STATUS
	assert FROZEN_STATUS.search("# T\n\n**Status: FROZEN (Luiz 09/12)** go")
	assert FROZEN_STATUS.search("**Status: FROZEN** go")
	assert FROZEN_STATUS.search("**Status: FROZEN 09/12** go")
	assert not FROZEN_STATUS.search("**Status: FROZEN-READY (draft, 09/12/2026).**")
	assert not FROZEN_STATUS.search("**Status: DRAFT** (FROZEN when Luiz approves)")
	assert not FROZEN_STATUS.search("x **Status: FROZEN** mid-line")
