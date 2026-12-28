"""THE one controller table (Luiz 28/12/2026): the join of the four standard reads, its labels, and which R3 rows get in. Made-up numbers, no cache read."""
import pytest

from wnn.control_bench.tables import one_table as T
from wnn.control_bench.tables.constants import (ONE_FIG8_COLS, ONE_HOLD_COLS, ONE_LABELS, ONE_R3_STORIES, ONE_REFERENCE, ONE_TEST_ARMS, RIVAL_ROWS,
	TEACHER_FREE_ARMS, TEACHER_FREE_VAL_ARMS, TRACK_MLP_ARMS, TRACK_SHORT, TUNED_LABEL)
from wnn.io import research_yaml as ry

R3 = "R3-B 15k + mass ±38 % + path calm (CTRL-187)"


def hold_doc(*rows):
	"""A hold read: rows = (label, n, fails, pos). 'pos m' is printed twice, as in the standard table (every episode, then the successful ones)."""
	header = ["arm", "n", "stable %", "err °", "tilt °", "heading °", "pos m", "fails", "succ %", "pos m", "KB"]
	body = [[lab, n, "99.9", "0.1", "0.2", "0.3", pos, fails, "100.0", "9.999", "10"] for lab, n, fails, pos in rows]
	return {"blocks": [{"type": "text"}, {"type": "table", "header": header, "rows": body}]}


def fig8_doc(*labels):
	lit = {"type": "table", "header": ["controller", "succ %", "RMSExyz m"], "rows": [[lab, "s " + lab, "r"] for lab in labels]}
	att = {"type": "table", "header": ["controller", "tilt vs path °", "heading °"], "rows": [[lab, "t", "h"] for lab in labels]}
	other = {"type": "table", "header": ["controller", "succ %"], "rows": [["a third table", "never read"]]}
	return {"blocks": [lit, att, other]}


def table(hold, fig8, hold_val, fig8_val):
	return T.one_table(T.cells_by_label(hold, ONE_HOLD_COLS, 1), T.cells_by_label(fig8, ONE_FIG8_COLS, 2),
		T.cells_by_label(hold_val, ONE_HOLD_COLS, 1), T.cells_by_label(fig8_val, ONE_FIG8_COLS, 2))


def val_labels(*rows):
	"""The VAL rows printed for these hold rows (the reference is always read)."""
	t = table(hold_doc((TUNED_LABEL, "1", "0/3500", "0.1")), fig8_doc(TRACK_SHORT["mpcofB"]), hold_doc((TUNED_LABEL, "1", "0/6000", "0.1"), *rows), fig8_doc())
	return [r[0] for r in t.rows if r[0].startswith("VAL  ")][1:]


def test_hold_and_figure8_stand_on_one_row():
	t = table(hold_doc((TUNED_LABEL, "1", "0/3500", "0.150"), ("PID", "1", "3/3500", "0.2")), fig8_doc(TRACK_SHORT["mpcofB"]),
		hold_doc((TUNED_LABEL, "1", "0/6000", "0.1"), (R3, "3", "0/6000", "0.087")), fig8_doc(TRACK_SHORT["mpcofB"], R3 + " μn=3"))
	cell = {r[0]: dict(zip(t.header[1:10], r[1:10])) | {"fig8": r[10:]} for r in t.rows}
	assert list(cell) == ["TEST MPCOF tuned", "TEST PID", "VAL  MPCOF tuned", "VAL  R3-B 15k (CTRL-187)"]
	assert cell["TEST MPCOF tuned"]["pos m"] == "0.150"   # the first of the two pos columns
	assert cell["TEST PID"]["fig8"] == ("–",) * len(ONE_FIG8_COLS)
	assert cell["VAL  R3-B 15k (CTRL-187)"]["fig8"] == (f"s {R3} μn=3", "r", "t", "h")
	assert all(len(r) == len(t.header) for r in t.rows)


def test_both_reads_name_a_classical_row_the_same():
	assert T._label(TUNED_LABEL) == T._label(TRACK_SHORT["mpcofB"]) == ONE_REFERENCE
	for key, lab in RIVAL_ROWS:
		assert T._label(lab) == T._label(TRACK_SHORT[key])


def test_every_label_is_short_and_names_one_row():
	printed = [lab for _, lab in (*TEACHER_FREE_VAL_ARMS, *TRACK_MLP_ARMS)] + [lab for lab, _ in ONE_TEST_ARMS]
	short = [T._label(lab) for lab in printed]
	assert len(set(short)) == len(set(printed))
	assert all(len(s) <= 32 for s in short if not s.startswith("R3-") or any(f"({n})" in s for n in ONE_R3_STORIES))


@pytest.mark.parametrize("n, fails, shown", [("3", "0/6000", True), ("9", "0/18000", True), ("3+f", "0/6000", True), ("3", "1/6000", False), ("3", "10/6000", False),
                                             ("2", "0/4000", False), ("2+f", "0/4000", False), ("3", "?", False), ("3", "–", False), ("0", "–", False), ("?", "0/6000", False)])
@pytest.mark.parametrize("label", (R3, "R3-B 15k + mass + calm, s1-s9 (CTRL-187)"))
def test_contender_rule(label, n, fails, shown):
	assert len(val_labels((label, n, fails, "0.1"))) == shown


def test_a_row_without_a_cell_is_no_contender():
	row = T.join({"R3-B 15k (CTRL-187)": {"n": "3"}}, {})[0]
	assert row[1:] == ("3",) + ("–",) * (len(ONE_HOLD_COLS) + len(ONE_FIG8_COLS) - 1)
	assert not T.is_contender(row)


def test_only_the_named_stories_and_the_tuned_mpcof_enter_val():
	assert val_labels(("est-fed", "1", "0/6000", "0.1"), ("PID", "1", "0/6000", "0.1"), ("R3-Q patience (CTRL-186)", "3", "0/6000", "0.1"),
		("R3-B 15k (reference)", "3", "0/6000", "0.1")) == []


def test_identical_rows_are_printed_once():
	pat, other = "R3-B pat. + mass ±38 % + path calm (CTRL-187)", "R3-B 15k + mass + calm, plain alt (CTRL-191)"
	assert val_labels((R3, "3", "0/6000", "0.1"), (pat, "3", "0/6000", "0.1"), (other, "3", "0/6000", "0.2")) == [
		"VAL  R3-B 15k (CTRL-187)", "VAL  R3-B 15k, plain alt (CTRL-191)"]


def test_r3s_first_recipe_has_no_test_row():
	hold = hold_doc((TUNED_LABEL, "1", "0/3500", "0.1"), *((lab, "3", "0/10500", "0.1") for _, lab in TEACHER_FREE_ARMS), ("queued arm", "0", "–", "–"))
	t = table(hold, fig8_doc(), hold_doc((TUNED_LABEL, "1", "0/6000", "0.1")), fig8_doc())
	assert [r[0] for r in t.rows] == ["TEST MPCOF tuned", "VAL  MPCOF tuned"]


def test_a_renamed_column_is_an_error():
	with pytest.raises(SystemExit, match="KB"):
		T.cells_by_label({"blocks": [{"type": "table", "header": ["arm", "n"], "rows": []}]}, ("n", "KB"), 1)


def test_the_label_map_has_no_dead_entry():
	known = {TUNED_LABEL, *TRACK_SHORT.values(), *(lab for _, lab in (*RIVAL_ROWS, *TRACK_MLP_ARMS))}
	assert {k for k in ONE_LABELS if k not in known} <= {"TWTMMW2 (CTRL-161 W2 + mid twins; contender)", "MLP (c) 2×555 (= TR compact size)"}


@pytest.mark.parametrize("value", (1254.4, 7, "a word", None, True, 1e-07))
def test_one_scalar_reads_as_the_whole_document_does(value):
	text = ry.dumps({"argv": ["train_s", {"train_s": 1}], "nested": {"train_s": 2, "x": [3]}, "empty": {}, "train_s": value, "history": [{"train_s": 9}]})
	assert ry.loads_scalar(text, "train_s") == ry.loads(text)["train_s"] == value


def test_one_scalar_missing_or_not_a_scalar():
	with pytest.raises(KeyError):
		ry.loads_scalar(ry.dumps({"a": {"train_s": 1}}), "train_s")
	with pytest.raises(ValueError):
		ry.loads_scalar(ry.dumps({"train_s": [1]}), "train_s")
