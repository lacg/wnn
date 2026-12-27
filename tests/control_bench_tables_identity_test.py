"""CTRL-124 acceptance: the promoted tables (wnn.control_bench.tables) print BYTE-IDENTICAL text to the pre-promotion
scripts/ctrl_seed_table.py (git BASE) over today's caches, for the all-in (standard + mocap), track and tick reads and the
runs.log per-seed tables; and the YAML document carries the same cells as the text (one compute path, two renderers).

Reads the live caches / runs.log read-only (the TRUE-keys counter may append a missing winner to the keys cache, exactly
as the tick does). Run: python tests/control_bench_tables_identity_test.py   (or pytest)
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# Re-baselined 08/12/2026 (Luiz): the LIVE tree (the integration branch the tick and the queues run) still carries the
# monolithic scripts/ctrl_seed_table.py + ctrl_tick_table.sh while main runs this package; every table change is made
# in both, so the package must print the SAME bytes as the live scripts. Retire this test when the live tree adopts the
# package. (Was b925af98, main before the promotion, which every later table edit drifted from.)
# WNN-17 (13/12/2026): re-baselined to the ctrl148-mpcof-alti branch scripts (the live tables + CTRL-148 alt-I rows), the
# last monolithic script; the old script re-execs under the wnn venv and needs PYTHONPATH=<live src> for wnn.io.
# WNN-18 (13/12/2026): the branch was deleted at its merge (WNN-5), so BASE is its tip commit (60cfbcab7^2).
BASE = "98eabfc6c68d54da5c3e8b642e2817ea9610d839"   # ctrl148-mpcof-alti
LIT2 = "/Volumes/20260401-WDBlack-SN850X-2TB/ctrl114-rescore/data2"
ARMS = ("--arm", "TRPL2H5 (base)=_a8[0-9]_.*_gt_l2bnmp_mocap_trpl2h5_full_s{s}$", "--arm",
	"TRPL2H5V=_a8[0-9]_.*_gt_l2bnmp_mocap_trpl2h5v_full_s{s}$", "--arm", "TRPL2 (prev base)=_a8[0-9]_.*_gt_l2bnmp_mocap_trpl2_full_s{s}$")
CASES = (
	("--experiment", "all-in", "--pos-sensor", "mocap", "--seeds", "1-5") + ARMS + ("--focus", "TRPL2H5 (base),TRPL2H5V"),
	("--experiment", "all-in", "--pos-sensor", "mocap"),
	("--experiment", "all-in"),
	("--experiment", "all-in", "--wide"),
	("--experiment", "all-in", "--horizon", "50"),
	("--experiment", "all-in", "--legacy-l2b", "--seeds", "1-3"),
	("--experiment", "track"),
	("--experiment", "track", "--pos-sensor", "mocap"),
	("--experiment", "track", "--pos-sensor", "mocap", "--track-split"),
	("--experiment", "track", "--pos-sensor", "mocap", "--track-seeds"),
	("--experiment", "track", "--pos-sensor", "mocap", "--cell", "nom", "--track-T", "15,3.5"),
	("--experiment", "track", "--pos-sensor", "mocap", "--track-shapes", "pentagram:0.5,zigzag,waypoints"),
	("--arm", "M=_a7[34]_.*_gt_l2bnmp_full_s{s}$", "--arm", "I=_a7[034]_.*_gt_l2bnmi_full_s{s}$", "--seeds", "1-10"),
	("--arm", "M=_a7[34]_.*_gt_l2bnmp_full_s{s}$", "--arm", "I=_a7[034]_.*_gt_l2bnmi_full_s{s}$", "--seeds", "1-10",
	 "--style", "pair", "--ref", "MPCOF eq-info=100.00,0.691,0.165,0.357,0"),
	("--arm", "M=_a7[34]_.*_gt_l2bnmp_full_s{s}$", "--arm", "I=_a7[034]_.*_gt_l2bnmi_full_s{s}$", "--arm",
	 "R=_a7[03]_.*_gt_l2bnmr_full_s{s}$", "--seeds", "1-5", "--style", "arms"),
	("--arm", "M=_a7[34]_.*_gt_l2bnmp_full_s{s}$", "--arm", "I=_a7[034]_.*_gt_l2bnmi_full_s{s}$", "--seeds", "1-4",
	 "--delta", "I:M", "--delta", "M:I"),
)
TICKS = (("--pos-sensor", "mocap"), ())
# Deliberate changes after the promotion (CTRL-121, 05/12/2026): POS_ARMS gained the TRPL2H5 / TRPL2H5V mocap rows and
# runs.log RECALC-END lines count as ENDs, so the mocap all-in reads (CASES 0-1) and the mocap tick now print MORE rows
# than BASE. They are excluded from byte identity here and covered by test_recalc_end_counts_as_end instead.
# WNN-17: --wide only — the monolithic script put the summary's new stable % into the wide reference / rival rows, which
# shifted them one column right of the EXP_COLUMNS header (att-fail %); the package keeps them aligned.
# CTRL-192 (Luiz 27/12/2026): every figure-8 read — trk-stbl / err / steady left the table, tilt vs path / heading came in
# (tests/control_bench_ctrl192_path_attitude_test.py), so no figure-8 text can equal BASE any more; both ticks print that table.
# CTRL-193 (Luiz 27/12/2026): the hold tables too — err / steady against the position law left, attitude from level flight after arrival came in
# (tests/control_bench_ctrl193_level_attitude_test.py).
POST_PROMOTION = {c for c in CASES if c[1] in ("all-in", "track")} | {("tick", t) for t in TICKS}


# The last line of each definition in the BASE script; the package's value is assigned right after it.
BASE_ENDS = (("TRACK_ARM_LABEL", b'("l2bnmp_mocap_trpl2h5otb10twtmh", "TWTMH (CTRL-151 A3 hold select)"))\n'),
	("TRACK_ARM_ORDER", b'"TWTMH (CTRL-151 A3 hold select)") + TRACK_ARM_ORDER\n'))


def _with_head_labels(blob: bytes) -> bytes:
	"""Arm short names and their display order are policy too (a ruling renames the base: CTRL-157, 16/12/2026): give the
	BASE script the package's TRACK_ARM_LABEL and TRACK_ARM_ORDER, so only the table implementation is compared."""
	from wnn.control_bench.tables import constants
	for name, end in BASE_ENDS:
		assert blob.count(end) == 1, f"BASE {name} anchor moved"
		blob = blob.replace(end, end + f"{name} = {getattr(constants, name)!r}\n".encode())
	return blob


def _old_tree(td: Path) -> Path:
	"""The BASE table script in a scratch tree (the tick cd's to its own parent and runs scripts/ctrl_seed_table.py).
	The tick WRAPPER is HEAD's on both sides: which arms the tick shows is policy that follows Luiz's rulings (13/12 22:10:
	TWTMD/TWTMI/TWTMH out); this test pins the TABLE implementation (BASE script vs the package), not the arm list."""
	(td / "scripts").mkdir()
	blob = subprocess.run(["git", "-C", str(ROOT), "show", f"{BASE}:scripts/ctrl_seed_table.py"], capture_output=True, check=True).stdout
	(td / "scripts" / "ctrl_seed_table.py").write_bytes(_with_head_labels(blob))
	(td / "scripts" / "ctrl_tick_table.sh").write_bytes((ROOT / "scripts" / "ctrl_tick_table.sh").read_bytes())
	return td


def _run(cmd, env) -> bytes:
	r = subprocess.run(cmd, capture_output=True, env=env, timeout=1200)
	return r.stdout + b"\n[rc=%d]\n" % r.returncode + r.stderr.split(b"\n")[-2:][0]


def _drop_succ(text: bytes) -> bytes:
	"""Luiz 21/12: the summary gained succ % beside track-fail %, which BASE lacks. Cut that one column (8 characters) out
	of the package's text, so every other byte is still compared."""
	out, at = text.decode().split("\n"), None
	for i, line in enumerate(out):
		if "│  succ %  track-fail %" in line and line.startswith("arm "):
			at = line.index("  succ %")
			out[i - 1] = out[i - 1].replace("LITERATURE — succ eps" + " " * 8, "LITERATURE — succ eps").rstrip()
		at = None if not line else at
		if at is not None:
			out[i] = line[:at] + line[at + 8:]
	return "\n".join(out).encode()


# 23/12 (Luiz): the size column counts the STORED cells (QUAD: all but WEAK_TRUE); BINARY numbers are the same, so only
# the captions differ from BASE.
CAPTIONS = ((b"cells = stored cells (BINARY: TRUE; QUAD: all but WEAK_TRUE, the unwritten value); KB = WNN cells x 2 bits, "
	b"addresses not included, ", b"KB = WNN TRUE cells x 2 bits, "),
	(b"(fp32), DWC its whole circuit (truth tables, wiring, thresholds, action table);", b"(fp32);"), (b"cells = stored cells of", b"cells = TRUE keys of"))


def _drop_teacher_free(text: bytes) -> bytes:
	"""Luiz 25/12 (CTRL-170): the summary gained the teacher-free block (its rows, the rule that closes it, one caption
	line), which BASE lacks. Cut exactly those lines."""
	from wnn.control_bench.tables.constants import TEACHER_FREE_ARMS, TEACHER_FREE_NOTE, TEACHER_FREE_TRACK_NOTE
	out, in_block = [], False
	for line in text.decode().split("\n"):
		row = line.startswith(tuple(label for _, label in TEACHER_FREE_ARMS))
		track_row = line.startswith(tuple("│ " + label for _, label in TEACHER_FREE_ARMS))   # the figure-8 boxes (prereg 20)
		if not (row or track_row or line in (TEACHER_FREE_NOTE, TEACHER_FREE_TRACK_NOTE) or (in_block and line.startswith("─"))):
			out.append(line)
		in_block = row
	return "\n".join(out).encode()


def _as_base(text: bytes) -> bytes:
	"""The package's text with its deliberate changes since BASE undone, for the byte comparison."""
	for new, old in CAPTIONS:
		text = text.replace(new, old)
	return _drop_succ(_drop_teacher_free(text))


def _envs():
	"""Both sides read the SAME caches: the tick wrapper's own default (the CTRL-176 re-score) is relative to its tree."""
	from wnn.control_bench.paths import BenchPaths
	paths = BenchPaths.from_env()
	base = {k: v for k, v in os.environ.items() if k != "CTRL114_LIT_DATA"}
	base |= {"ALLIN_DATA": str(paths.allin_data), "TRACK_DATA": str(paths.track_data)}
	return (("default", base), ("data2", {**base, "CTRL114_LIT_DATA": LIT2}))


def test_text_identity():
	with tempfile.TemporaryDirectory() as td:
		old = _old_tree(Path(td))
		bad = []
		for tag, env in _envs():
			for args in CASES:
				a = _run(["python3", str(old / "scripts/ctrl_seed_table.py"), *args], env)
				b = _as_base(_run(["python3", str(ROOT / "scripts/ctrl_seed_table.py"), *args], env))
				if a != b and args not in POST_PROMOTION:
					bad.append((tag, args))
			for args in TICKS:
				a = _run(["bash", str(old / "scripts/ctrl_tick_table.sh"), *args], env)
				b = _as_base(_run(["bash", str(ROOT / "scripts/ctrl_tick_table.sh"), *args], env))
				if a != b and ("tick", args) not in POST_PROMOTION:
					bad.append((tag, "tick", args))
		assert not bad, bad
		print("text identity: %d reads x 2 env, byte-identical (%d post-promotion reads excluded)"
		      % (len(CASES) + len(TICKS) - len(POST_PROMOTION), len(POST_PROMOTION)))


def test_recalc_end_counts_as_end():
	"""CTRL-121: a --recalc-headline re-pick's RECALC-END line is the run's finished TEST read (err, steady, pos, fails)."""
	from wnn.control_bench.tables.run_index import parse_log
	tag = "C-S2-d_wposx2_a85_x_gt_l2bnmp_mocap_trpl2h5v_full_s2"
	line = ("2026-12-05T18:27:42Z C121Q RECALC-END " + tag + " rc=0: [recalc] PICK logs/ckpt val_units=20 select=p99 "
	        "headline=GRID#0 stage=GRID report(35 units): stable=92.03% err=4.383°  steady=4.42°  jerk=0.0030  mono_viol=17  "
	        "alt=0.094m  pos=0.285m  dx=0.161m  dy=0.167m  pos_hold=0.174m  dz_hold=0.046m  effort=1.957 fails=279/3500")
	start = "2026-12-05T17:14:40Z C121Q RECALC-START " + tag + " [re-pick]"
	ends, _, minutes = parse_log([start, line])
	assert ends == {tag: (4.383, 4.42, 0.285, 279)}, ends
	assert round(minutes[tag]) == 73, minutes
	failed = line.replace(" rc=0:", " rc=1:")
	assert parse_log([failed])[0] == {}
	print("RECALC-END parsed as an END")


def _text_rows_match(doc: dict, text: str) -> int:
	"""Every YAML table cell appears, in order, on the text line of its row: the same numbers in both renderers."""
	lines, checked, at = text.splitlines(), 0, 0
	for b in doc["blocks"]:
		if b["type"] == "text":
			assert b["text"] in lines, b["text"][:80]
			continue
		for row in b["rows"]:
			cells = [c for c in row if c.strip()]
			while at < len(lines) and not _in_order(cells, lines[at]):
				at += 1
			assert at < len(lines), ("row not found in text", row)
			checked += 1
	return checked


def _in_order(cells, line) -> bool:
	pos = 0
	for c in cells:
		pos = line.find(c, pos)
		if pos < 0:
			return False
		pos += len(c)
	return True


def test_yaml_same_numbers():
	from wnn.control_bench.tables.cli import build_report, parser
	from wnn.control_bench.tables.table_options import TableOptions
	from wnn.control_bench.tables.text_renderer import render_text
	from wnn.control_bench.tables.yaml_renderer import render_yaml, report_doc
	from wnn.io import research_yaml as ry
	n = 0
	for args in CASES:
		report = build_report(TableOptions.from_args(parser().parse_args(list(args))))
		doc = ry.loads(render_yaml(report))
		assert doc == report_doc(report), args   # the encoding round-trips the document exactly
		n += _text_rows_match(doc, render_text(report))
	assert n > 100, n
	print("yaml vs text: %d table rows, every cell in the text row in order" % n)


if __name__ == "__main__":
	test_recalc_end_counts_as_end()
	test_text_identity()
	test_yaml_same_numbers()
