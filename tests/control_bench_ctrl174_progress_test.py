"""CTRL-174: the seed-aggregated progress / results blocks (wnn.control_bench.dashboard.progress)."""
from wnn.control_bench.dashboard import progress as P

SPEC = {"experiment": {"seeds": [1, 2, 3]}, "arm": [{"id": "a", "registry_arm": "arm_a"}, {"id": "b", "registry_arm": "arm_b"}]}
ARMS = [{"id": "a", "registry_arm": "arm_a"}]


def row(arm, seed, status, void=False):
	return {"status": status, "started_at": "2026-12-21T0%d:00:00Z" % seed, "params": {"arm": arm, "seed": seed, "void": void}}


def counts(parts):
	return [(p["label"], p["done"], p["running"], p["failed"], p["total"]) for p in parts]


def test_a_flying_experiment_counts_what_has_not_started():
	rows = [row("arm_a", 1, "completed"), row("arm_a", 2, "running")]
	assert counts(P.run_parts(rows, ARMS, SPEC, True)) == [("arm_a", 1, 1, 0, 3), ("arm_b", 0, 0, 0, 3)]


def test_an_ended_experiment_drops_the_arm_nobody_flew():
	assert counts(P.run_parts([row("arm_a", 1, "completed")], ARMS, SPEC, False)) == [("arm_a", 1, 0, 0, 1)]


def test_a_reflown_seed_counts_once_and_a_void_never():
	rows = [row("arm_a", 1, "failed"), row("arm_a", 1, "completed"), row("arm_a", 2, "completed"), row("arm_a", 2, "cancelled", True)]
	assert counts(P.run_parts(rows, ARMS, None, False)) == [("arm_a", 2, 0, 0, 2)]


def test_an_explicit_queue_wins_over_the_seed_list():
	spec = {**SPEC, "experiment": {"seeds": [1, 2, 3], "queue": ["a:1", "b:2"]}}
	assert P.planned_pairs(spec) == {("arm_a", 1), ("arm_b", 2)}


def test_headline_is_the_summary_tables_own_cells():
	head = ["arm", "n", "stable %", "err °", "pos m", "succ %", "pos m"]
	doc = {"blocks": [{"type": "text", "text": "x"}, {"type": "table", "title": "SUMMARY — mean", "header": head,
		"rows": [["ref", "1", "9", "9", "9", "9", "9"], ["arm_a", "5", "99.68", "1.4", "0.104", "99.97", "0.9"], ["arm_b (parent)", "5", "1", "1", "1", "1", "1"]]}]}
	assert P.headline(doc, ARMS) == [{"arm": "arm_a", "n": "5", "stable": "99.68", "err": "1.4", "pos": "0.104", "succ": "99.97"}]


def test_planned_counts_come_from_the_spec_and_a_launched_tag_leaves_the_list(tmp_path):
	from wnn.control_bench.dashboard.planned import build_planned
	(tmp_path / "x.toml").write_text('[experiment]\nstory = "CTRL-1"\nlog_tag = "C1Q"\nseeds = [1, 2, 3]\n'
		'[[arm]]\nid = "a"\nregistry_arm = "ps167_twtmm_quad"\n[[rival]]\nid = "r"\n[[rival]]\nid = "q"\nseeds = [1]\n')
	(tmp_path / "planned.yaml").write_text('- title: "t"\n  waits_for: "w"\n  spec: [gone.toml, x.toml]\n')
	(e,) = build_planned(set(), tmp_path, tmp_path / "planned.yaml")["experiments"]
	assert [(p["label"], p["total"]) for p in e["progress"]] == [("TWTMM QUAD", 3), ("rivals (training and picks)", 4)]
	assert build_planned({"C1Q"}, tmp_path, tmp_path / "planned.yaml")["experiments"] == []
