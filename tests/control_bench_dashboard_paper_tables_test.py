"""The flow page's tables (24/12/2026, Luiz: '-' in every cell and 'ps167_twtmmg_bin' as the label): the paper set reads the
CTRL-176 re-score caches under its spec's position sensor, its rows carry the reader's labels, an unscored parent has no row, and a
unscored teacher-free flow says so, reads 'running' while it flies. Hermetic but for the last test (real caches, skipped off-host)."""
import os
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wnn.control_bench.dashboard import flow_payload as F  # noqa: E402
from wnn.control_bench.dashboard import progress  # noqa: E402
from wnn.control_bench.dashboard.run_history import parse_history  # noqa: E402
from wnn.control_bench.dashboard.teacher_free_reads import NOT_YET  # noqa: E402
from wnn.control_bench.paths import BenchPaths  # noqa: E402

SPEC = tomllib.loads((ROOT / "experiments/controller/ctrl167_paper.toml").read_text())
ARMS = [{"registry_arm": a["registry_arm"]} for a in SPEC["arm"]]


def _paths(tmp_path) -> BenchPaths:
	return BenchPaths(logs=tmp_path, repo=ROOT, python=sys.executable)


def test_sensor_comes_from_the_spec_then_the_tag():
	h = parse_history(["2026-12-23T00:00:00Z START C-S2-d_a118_x_gt_ps167_twtmmg_bin_full_s1 [C167P x] (ABI 118, seed 1)"], "C167P")["C167P"]
	assert F.pos_sensor_of(h, SPEC) == "mocap" and F.pos_sensor_of(h, None) == ""


def test_score_caches_follow_the_abi_and_restore(tmp_path, monkeypatch):
	monkeypatch.delenv("ALLIN_DATA", raising=False)
	monkeypatch.setenv("TRACK_DATA", "/mine")
	with F.score_caches(118, _paths(tmp_path)):
		assert os.environ["ALLIN_DATA"] == str(tmp_path / "ctrl176" / "allin") and os.environ["TRACK_DATA"] == "/mine"
	assert "ALLIN_DATA" not in os.environ and os.environ["TRACK_DATA"] == "/mine"
	with F.score_caches(116, _paths(tmp_path)):
		assert "ALLIN_DATA" not in os.environ


def test_unread_parent_row_goes_and_the_rules_follow():
	rows = [["MPCOF", "1"], ["TWTMMG BINARY", "4"], ["OTB10TWTM (parent)", "0"], ["PID", "1"]]
	doc = {"blocks": [{"type": "table", "title": "SUMMARY x", "header": ["arm", "n"], "rows": rows, "row_kinds": ["body"] * 4, "rules": [1, 3]}]}
	b = F.without_unread_parent(doc)["blocks"][0]
	assert [r[0] for r in b["rows"]] == ["MPCOF", "TWTMMG BINARY", "PID"] and b["rules"] == [1, 2] and len(b["row_kinds"]) == 3


def test_track_labels_match_the_hold_table():
	doc = {"blocks": [{"type": "table", "rows": [["PAPER TWTMMG QUAD (CTRL-167) μn=4"], ["TWTMMG (base) μn=5"], ["PID (diag)"]]}]}
	assert [r[0] for r in F.named_like_the_hold_table(doc, ARMS)["blocks"][0]["rows"]] == ["TWTMMG QUAD μn=4", "TWTMMG (base) μn=5", "PID (diag)"]


def test_teacher_free_flow_runs_and_has_a_note(tmp_path):
	p = _paths(tmp_path)
	out = p.story_dir("CTRL-170") / "ctrl170r3qw_s1.out"
	out.parent.mkdir(parents=True, exist_ok=True)
	out.write_text("[rw] it 100: x\n[rw] it 200: x\n")
	h = parse_history(["2026-12-24T13:27:41Z C170W armed (pid 1, ctrl170_heading_w3.toml): CTRL-170, queue [r3qw:1]",
		"2026-12-24T13:27:42Z START ctrl170r3qw_s1 [C170W R3-Q + heading weight 3] (ABI 118, ~0.4 h, avail 33 GB; run = x)"], "C170W")["C170W"]
	d = F.build_payload(h, None, False, True, p)
	params = d["config"]["params"]
	assert params["log_status"] == "running" and "iteration 200 done" in params["note"], params
	assert [r["kind"] for r in d["reports"]] == ["runs_log", "allin"] and d["reports"][1]["json"]["blocks"][0]["text"] == NOT_YET


def test_real_paper_flow_shows_numbers():
	paths = BenchPaths.from_env()
	if not (paths.logs / "ctrl176" / "allin").is_dir():
		print("real paper caches: skipped (not on this host)")
		return
	h = parse_history(paths.runs_log.read_text(errors="replace").splitlines(), "Q94")["C167P"]
	d = F.build_payload(h, ("ctrl167_paper.toml", SPEC), False, True, paths, {r.seed for r in h.runs})
	want = [progress.short_label(a["registry_arm"]) for a in ARMS]
	assert [r["arm"] for r in d["config"]["params"]["results"]] == want
	text = str([r["json"] for r in d["reports"] if r["kind"] in ("allin", "track")])
	assert "ps167_" not in text and {"allin", "track"} <= {r["kind"] for r in d["reports"]}
