"""THE one controller table (Luiz 28/12/2026): the join of the two standard TEST reads, its labels, which R3 rows get in, and where their files are.
Made-up numbers, no cache read."""
import numpy as np
import pytest

from wnn.control_bench.tables import one_table as T
from wnn.control_bench.tables.cli import parser
from wnn.control_bench.tables.constants import (ONE_FAIR_ROWS, ONE_FIG8_COLS, ONE_HOLD_COLS, ONE_LABELS, ONE_NOT_SHOWN, ONE_NOTES, ONE_R3_BASE, ONE_R3_CONTENDERS, ONE_REFERENCE, ONE_TEST_ARMS, ONE_THRUST_NOTE, R3_TEST_ARMS,
	RIVAL_ROWS, SUMMARY_KEYS, TEACHER_FREE_ARMS, TRACK_MLP_ARMS, TRACK_SHORT, TUNED_LABEL)
from wnn.control_bench.tables.full_memory import plain_bytes
from wnn.control_bench.tables.run_index import finished_minutes
from wnn.control_bench.tables.table_options import TableOptions
from wnn.control_bench.tables.teacher_free_rows import teacher_free_summaries
from wnn.control_bench.tables.teacher_free_source import R3_NO_ERROR, R3_TEST, TeacherFreeSource
from wnn.control_bench.tables.track_read import _teacher_free_rows
from wnn.io import research_yaml as ry

BASE, OTHER = "R3-B (CTRL-187)", "R3-B no height hint (CTRL-191)"
NEW_BASE = "R3-B 128 starts (CTRL-196)"
CONTENDERS = ("R3-B 128 starts, nominal hover (CTRL-218)", "R3-B position cuts, 128 starts (CTRL-208)", "R3-B 128 starts, near reward (CTRL-209)",
	"R3-B 128 starts, tilt cuts (CTRL-216)", "R3-B 128 starts, tilted starts (CTRL-211)", "R3-B height cuts, 128 starts (CTRL-212)", "R3-B height+position cuts (CTRL-212)")
NOT_SHOWN = (BASE, OTHER, "R3-B 128 starts, varied drones (CTRL-207)", "R3-B 10 s flights (CTRL-190)", "R3-B 128 starts, no hints (CTRL-196)", "R3-B finer cuts (CTRL-198)", "R3-B finer cuts, 128 starts (CTRL-200)",
	*ONE_NOT_SHOWN)


def hold_doc(*rows, minutes="156"):
	"""A hold read: rows = (label, n, fails, pos). 'pos m' is printed twice, as in the standard table (every episode, then the successful ones)."""
	header = ["arm", "n", "stable %", "err °", "tilt °", "heading °", "pos m", "fails", "succ %", "pos m", "KB", "min"]
	body = [[lab, n, "99.9", "0.1", "0.2", "0.3", pos, fails, "100.0", "9.999", "10", minutes] for lab, n, fails, pos in rows]
	return {"blocks": [{"type": "text"}, {"type": "table", "header": header, "rows": body}]}


def fig8_doc(*labels):
	lit = {"type": "table", "header": ["controller", "succ %", "RMSExy m", "RMSExyz m", "MEDxyz m"], "rows": [[lab, "s " + lab, "r2", "r3", "m"] for lab in labels]}
	att = {"type": "table", "header": ["controller", "tilt vs path °", "heading °"], "rows": [[lab, "t", "h"] for lab in labels]}
	other = {"type": "table", "header": ["controller", "succ %"], "rows": [["a third table", "never read"]]}
	return {"blocks": [lit, att, other]}


def table(hold, fig8):
	return T.one_table(T.cells_by_label(hold, ONE_HOLD_COLS, 1), T.cells_by_label(fig8, ONE_FIG8_COLS, 2))


def labels(*rows):
	"""The rows printed under the reference for these hold rows."""
	return [r[0] for r in table(hold_doc((TUNED_LABEL, "1", "0/3500", "0.1"), *rows), fig8_doc()).rows][1:]


def test_hold_and_figure8_stand_on_one_row():
	t = table(hold_doc((TUNED_LABEL, "1", "0/3500", "0.150"), (NEW_BASE, "9", "5/31500", "0.087"), ("PID", "1", "3/3500", "0.2")),
		fig8_doc(TRACK_SHORT["mpcofB"], NEW_BASE + " μn=9"))
	cell = {r[0]: dict(zip(t.header[1:11], r[1:11])) | {"fig8": r[11:]} for r in t.rows}
	assert list(cell) == ["MPCOF tuned", NEW_BASE, "PID"] and t.seps == (1, 1, 2)
	assert cell["MPCOF tuned"]["pos m"] == "0.150"   # the first of the two pos columns
	assert cell["PID"]["fig8"] == ("–",) * len(ONE_FIG8_COLS)
	assert cell[NEW_BASE]["fig8"] == (f"s {NEW_BASE} μn=9", "r3", "m", "r2", "t", "h")
	assert all(len(r) == len(t.header) for r in t.rows)


@pytest.mark.parametrize("minutes, printed", [("156", "2.6 h"), ("6", "0.1 h"), ("", "–"), ("–", "–"), ("?", "?")])
def test_training_is_printed_in_hours(minutes, printed):
	t = table(hold_doc((NEW_BASE, "9", "0/31500", "0.1"), minutes=minutes), fig8_doc())
	assert t.rows[0][t.header.index("training")] == printed


def test_the_new_columns_stand_beside_the_old_ones():
	assert ONE_HOLD_COLS[:-1] == ("n", "succ %", "stable %", "err °", "tilt °", "heading °", "pos m", "fails", "KB") and ONE_HOLD_COLS[-1] == "min"
	assert tuple(c for c in ONE_FIG8_COLS if c not in ("RMSExy m", "MEDxyz m")) == ("succ %", "RMSExyz m", "tilt vs path °", "heading °")
	assert "RMSExy = " in " ".join(ONE_NOTES) and "MEDxyz = " in " ".join(ONE_NOTES) and "training = " in " ".join(ONE_NOTES)


def test_run_minutes_count_from_the_last_start():
	log = ["2026-12-28T10:00:00Z START ctrl187r3bp_s1 [x] (ABI 118)", "2026-12-28T12:00:00Z START ctrl187r3bp_s1 [x] (ABI 118)",
		"2026-12-28T12:36:00Z END ctrl187r3bp_s1 rc=0 [x] 5  peak memory footprint", "2026-12-28T13:00:00Z START ctrl187r3bp_s2 [x] (ABI 118)",
		"2026-12-28T13:10:00Z END ctrl187r3bp_s2 rc=1 [x]", "2026-12-28T14:00:00Z END ctrl187r3bp_s3 rc=0 [x]"]
	assert finished_minutes(log) == {"ctrl187r3bp_s1": 36.0}


def test_nothing_of_val_is_read_or_printed():
	assert all("val" not in T.read_command(e) for e in ("all-in", "track"))
	assert "VAL" not in " ".join(ONE_NOTES)
	assert not any("__val" in str(TeacherFreeSource(R3_TEST).hold_file(stem.format(s=1))) for stem, _ in R3_TEST_ARMS)


def test_both_reads_name_a_classical_row_the_same():
	assert T._label(TUNED_LABEL) == T._label(TRACK_SHORT["mpcofB"]) == ONE_REFERENCE
	for key, lab in RIVAL_ROWS:
		assert T._label(lab) == T._label(TRACK_SHORT[key])


def test_every_label_is_short_and_names_one_row():
	printed = [lab for _, lab in (*R3_TEST_ARMS, *TRACK_MLP_ARMS)] + [lab for lab, _ in ONE_TEST_ARMS]
	assert len({T._label(lab) for lab in printed}) == len(printed)
	assert all(len(T._label(lab)) <= 41 for lab in printed)


@pytest.mark.parametrize("label", (NEW_BASE, *CONTENDERS, "Geometric tuned", "PID + tilt correction", "LQI"))
@pytest.mark.parametrize("n, fails", [("9", "5/31500"), ("1", "3/3500"), ("1", "?")])
def test_the_base_the_contenders_and_the_papers_classical_rows_always_show(label, n, fails):
	assert labels((label, n, fails, "0.1")) == [label]


@pytest.mark.parametrize("label", NOT_SHOWN)
def test_a_superseded_or_unchosen_row_is_never_shown(label):
	assert labels((label, "9", "0/31500", "0.1")) == []


def test_every_name_in_the_row_rule_is_a_real_row():
	r3 = [lab for _, lab in R3_TEST_ARMS]
	assert ONE_R3_BASE in r3 and all(any(story in lab for lab in r3) for story in ONE_R3_CONTENDERS)
	assert set(ONE_NOT_SHOWN) <= {T._label(lab) for _, lab in (*RIVAL_ROWS, *ONE_FAIR_ROWS, *TRACK_MLP_ARMS)} | {lab for lab, _ in ONE_TEST_ARMS}


def test_a_row_without_a_cell_shows_dashes():
	row = T.join({OTHER: {"n": "3"}}, {})[0]
	assert row[1:] == ("3",) + ("–",) * (len(ONE_HOLD_COLS) + len(ONE_FIG8_COLS) - 1)


def test_r3s_first_recipe_and_an_unscored_arm_have_no_row():
	assert not {lab for _, lab in TEACHER_FREE_ARMS} & {lab for _, lab in TeacherFreeSource(R3_TEST).arms()}
	assert labels(("queued arm", "0", "–", "–")) == []


def test_a_renamed_column_is_an_error():
	with pytest.raises(SystemExit, match="KB"):
		T.cells_by_label({"blocks": [{"type": "table", "header": ["arm", "n"], "rows": []}]}, ("n", "KB"), 1)


def test_the_label_map_has_no_dead_entry():
	known = {TUNED_LABEL, *TRACK_SHORT.values(), *(lab for _, lab in (*RIVAL_ROWS, *TRACK_MLP_ARMS))}
	assert {k for k in ONE_LABELS if k not in known} <= {"TWTMMW2 (CTRL-161 W2 + mid twins; contender)", "MLP (c) 2×555 (= TR compact size)"}


@pytest.fixture
def reads(tmp_path, monkeypatch):
	"""TEST reads of CTRL-187 R3-B: s1 and s7 complete (s7 without its attitude), s2 without its 3.5 s figure-8."""
	monkeypatch.setenv("WNN_CTRL_LOGS", str(tmp_path))
	monkeypatch.setenv("WNN_REPO_ROOT", str(tmp_path))
	d = tmp_path / "ctrl187" / "data" / "test"
	np.savez(tmp_path / "m.npz", output_cells=np.zeros((8000, 3), np.int64), meta=ry.dumps(dict(train_s=1200.0, history=[])))
	(d / "level_attitude").mkdir(parents=True)
	for s, periods in ((1, ("15", "5.5", "3.5")), (2, ("15", "5.5")), (7, ("15", "5.5", "3.5"))):
		name = f"ctrl187r3bp_s{s}_15k"
		ry.dump(dict(err=2.0, steady=1.0, pos=0.2, fails=9, episodes=3500, track_fail=7, n_succ=3493, tilt_succ=2.0, pos_succ=0.1, artifact="m.npz"),
			str(d / f"{name}__all+pos-mocap__10s.yaml"))
		for t in periods:
			ry.dump(dict(success_pct=90.0 + s, rmse3=0.2, fails=10, episodes=3500, track_fail_pct=1.0), str(d / f"{name}__track_all+pos-mocap_fig8_T{t}.yaml"))
	return d


def without_error(d, s, pos=0.3, periods=("15", "5.5", "3.5")):
	new = d.parents[2] / "ctrl210" / "reads"
	new.mkdir(parents=True, exist_ok=True)
	ry.dump(ry.load(d / f"ctrl187r3bp_s{s}_15k__all+pos-mocap__10s.yaml") | dict(pos=pos), str(new / f"ctrl187r3bp_s{s}_15k__noerr+pos-mocap__10s.yaml"))
	for t in periods:
		ry.dump(dict(success_pct=50.0, rmse3=0.2, fails=10, episodes=3500, track_fail_pct=1.0), str(new / f"ctrl187r3bp_s{s}_15k__track_noerr+pos-mocap_fig8_T{t}.yaml"))


def test_the_one_table_asks_for_the_reads_without_the_thrust_error():
	assert all(T.read_command(e)[T.read_command(e).index("--split") + 1] == R3_NO_ERROR for e in ("all-in", "track"))
	assert ONE_THRUST_NOTE in ONE_NOTES and "that the classical rows do not carry" not in " ".join(ONE_NOTES)


def test_an_arm_never_read_without_the_error_has_no_row(reads):
	assert teacher_free_summaries([1], "mocap", 10.0, TeacherFreeSource(R3_NO_ERROR)) == []


def test_the_two_conditions_are_never_in_one_mean(reads):
	without_error(reads, 1), without_error(reads, 7, periods=("15",))   # s7 is half read
	o = TableOptions.from_args(parser().parse_args(["--experiment", "track", "--pos-sensor", "mocap", "--split", R3_NO_ERROR]))
	hold, fig8 = teacher_free_summaries([1], "mocap", 10.0, TeacherFreeSource(R3_NO_ERROR))[0], _teacher_free_rows(o, 5.5, [1])[0]
	assert hold[:2] == [BASE, "1"] and "0.300" in hold and fig8[:2] == [f"{BASE} μn=1", "50.0"]
	assert "0.200" in teacher_free_summaries([1], "mocap", 10.0, TeacherFreeSource(R3_TEST))[0]


def test_a_seed_that_waits_for_its_read_is_named(reads, monkeypatch):
	monkeypatch.setattr(T, "ONE_R3_BASE", BASE)
	without_error(reads, 1)
	assert T.waiting().endswith(f": {BASE} s7.")
	without_error(reads, 7)
	assert T.waiting() == ""


def _attitude(d, *seeds):
	for s in seeds:
		ry.dump(dict(fails=s, err=0.5, tilt=0.4, heading=0.3), str(d / "level_attitude" / f"ctrl187r3bp_s{s}_15k__all+pos-mocap__10s.yaml"))


def test_a_row_pools_every_seed_read_in_full(reads):
	source = TeacherFreeSource(R3_TEST)
	assert source.row_seeds(BASE, (1, 2, 3)) == (1, 7)
	_attitude(reads, 1)
	row = teacher_free_summaries([1], "mocap", 10.0, source)
	assert [r[:2] for r in row] == [[BASE, "2"]] and "?" in row[0] and not any("/7000" in c for c in row[0])   # s7's attitude is missing: unknown, not partial
	_attitude(reads, 7)
	assert "8/7000" in teacher_free_summaries([1], "mocap", 10.0, source)[0]


def test_training_minutes_are_the_runs_and_never_a_partial_mean(reads):
	source, at = TeacherFreeSource(R3_TEST), 1 + 1 + SUMMARY_KEYS.index("min")
	cell = lambda minutes: teacher_free_summaries([1], "mocap", 10.0, source, False, minutes)[0][at]  # noqa: E731
	assert cell({"ctrl187r3bp_s1": 30.0, "ctrl187r3bp_s7": 40.0}) == "35" and cell({"ctrl187r3bp_s1": 30.0}) == "?" and cell(None) == "?"


def test_the_figure8_row_pools_the_same_seeds(reads):
	o = TableOptions.from_args(parser().parse_args(["--experiment", "track", "--pos-sensor", "mocap", "--split", R3_TEST]))
	row = _teacher_free_rows(o, 5.5, [1])
	assert row[0][:2] == [f"{BASE} μn=2", "94.0"] and "?" in row[0]   # the mean of s1 and s7; no attitude read


def test_kb_full_counts_addresses_and_only_the_one_table_asks_for_it(reads):
	np.savez(reads.parents[2] / "m.npz", output_cells=np.array([[n, a, 1] for n in range(4) for a in range(2000)], np.int64),
		output_conns=np.zeros(4 * 24, np.int64), thresholds=np.zeros(370, np.float32), meta=ry.dumps(dict(train_s=1200.0)))
	source, kb = TeacherFreeSource(R3_TEST), 1 + SUMMARY_KEYS.index("kb") + 1
	full = 8000 * 4 + 5 * 4 + 96 * 2 + 370 * 4
	assert teacher_free_summaries([1], "mocap", 10.0, source)[0][kb] == "2"   # 8000 cells x 2 bits
	assert teacher_free_summaries([1], "mocap", 10.0, source, True)[0][kb] == "%.0f" % (full / 1024)
	assert "--full-kb" in T.read_command("all-in") and "--full-kb" not in T.read_command("track")
	assert not parser().parse_args(["--experiment", "all-in"]).full_kb


def test_quad_memories_pay_for_their_values():
	assert plain_bytes(1000, 4, 96, 0, True) - plain_bytes(1000, 4, 96, 0, False) == 250


@pytest.mark.parametrize("value", (1254.4, 7, "a word", None, True, 1e-07))
def test_one_scalar_reads_as_the_whole_document_does(value):
	text = ry.dumps({"argv": ["train_s", {"train_s": 1}], "nested": {"train_s": 2, "x": [3]}, "empty": {}, "train_s": value, "history": [{"train_s": 9}]})
	assert ry.loads_scalar(text, "train_s") == ry.loads(text)["train_s"] == value


def test_one_scalar_missing_or_not_a_scalar():
	with pytest.raises(KeyError):
		ry.loads_scalar(ry.dumps({"a": {"train_s": 1}}), "train_s")
	with pytest.raises(ValueError):
		ry.loads_scalar(ry.dumps({"train_s": [1]}), "train_s")
