"""The teacher-free END line's numbers (CTRL-174): a CTRL-147 / CTRL-170 run (experiment.teacher_free_driver) ends with
'END <tag> rc=N [<end note>] <verdict line>', the verdict line being val_gate's or ref_score's:

  PASS|FAIL|REFERENCE (not a gate)  <cid>  [HOLD gate]  (a) sf_return R > EMPTY M + 3 SD S = B: <bool> | (b) .. | (c) ..
  [| reported, NOT gated (teacher-referenced): err E deg, stable T%]    ('SMOKE ' may lead: never a gate result)

Two gates print it: the HOLD gate (teacher_free.hold_gate: (b) succ %, (c) pos median m) and the CTRL-147 'd4' gate
(teacher_free.val_gate.verdict: (b) track-fail %, (c) stable % teacher-referenced). Every field is read from the line
alone, each optional; none of them is a house END field (stable= / err= / pos=), so the two never collide.
"""
import re

NUM = r"([\d.]+)"
FLAG = r"(True|False)"
TF_FIELDS = (   # (regex, names): one group per name; a name ending in '?' is a True/False flag
	(r"\] (SMOKE )?(PASS|FAIL|REFERENCE)\b", ("smoke?", "gate_verdict")),
	(r"\(a\) sf_return %s > EMPTY %s \+ 3 SD %s = %s: %s" % (NUM, NUM, NUM, NUM, FLAG),
		("sf_return", "sf_empty_mean", "sf_empty_sd", "sf_bar", "gate_a?")),
	(r"\(b\) succ %s%% >= %s%%: %s" % (NUM, NUM, FLAG), ("succ", "succ_min", "gate_b?")),
	(r"\(c\) pos median %s m <= %s m: %s" % (NUM, NUM, FLAG), ("pos_median", "pos_median_max", "gate_c?")),
	(r"\(b\) track-fail %s%% <= %s%%: %s" % (NUM, NUM, FLAG), ("track_fail", "track_fail_max", "gate_b?")),
	(r"\(c\) stable %s%% >= %s%% \(teacher-referenced\): %s" % (NUM, NUM, FLAG), ("stable_ref", "stable_min", "gate_c?")),
	(r"NOT gated \(teacher-referenced\): err %s deg, stable %s%%" % (NUM, NUM), ("err_ref", "stable_ref")),
)


def _value(name: str, text):
	if name.endswith("?"):
		return text in ("True", "SMOKE ")
	return text if name == "gate_verdict" else float(text)


def _gate(out: dict) -> str:
	"""'hold' (succ / pos median), 'd4' (track-fail / stable) or '' when the line names neither."""
	return "hold" if "pos_median" in out else "d4" if "track_fail" in out else ""


def teacher_free_metrics(text: str) -> dict:
	"""The verdict-line fields of a teacher-free END (absent ones left out); {} for any other END line."""
	if "(a) sf_return " not in text:
		return {}
	out = {}
	for rx, names in TF_FIELDS:
		m = re.search(rx, text)
		for i, name in enumerate(names if m else ()):
			out[name.rstrip("?")] = _value(name, m.group(i + 1))
	out["gate"] = _gate(out)
	return out


__all__ = ["teacher_free_metrics", "TF_FIELDS"]
