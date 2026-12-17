#!/usr/bin/env python3
"""unswt table for the hourly tick (Luiz 21/11/2026), same box format and cell as ids_width_tick_table.py.

Columns: ctrl = IDS-56 ms01-encon (production unswt, 7492/7496/7500) | D | BC | V02 = Plane IDS-74 one-setting
A/Bs | Eon = Plane IDS-73 cut E, dedupe on (7600-7602, re-queued by Luiz) | Eoff = IDS-73 cut E, dedupe off (IDS73b).
Cell = GA ga_neurons, best_f1, test_point final, margin_val_cal, TEST.
Classical rows = untuned RF/XGB, VAL-calibrated threshold, mean±SD over seeds r20419-23 on temporal_3way TEST,
from docs/baselines/unsw_3way/bl_temporal_3way_{thermo16,thermo16_cutE_dedupe,raw}.yaml (16b cut E = the same input as Eon).
"""
import sqlite3
import statistics
import sys
from pathlib import Path
import os as _os
from pathlib import Path as _Path


def _bootstrap() -> None:
	"""WNN-12: wnn.io needs libyaml + the wnn package; the tick runs this with the system python3 -> re-run under the wnn
	venv, with this checkout's src first on sys.path (same as scripts/ctrl_seed_table.py)."""
	sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
	try:
		import yaml  # noqa: F401
	except ImportError:
		venv = "/Users/lacg/wnn/wnn/bin/python"
		_os.execv(venv, [venv, *sys.argv])


_bootstrap()
from wnn.io import research_yaml as ry

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ids_width_tick_table as T  # noqa: E402  (cell, hours, render: one implementation)

CONTROLS = {20421: 7492, 20422: 7496, 20423: 7500}
ARMS = ("ctrl", "D", "BC", "V02", "Eon", "Eoff")
ARM_NAME = {
	"D": "IDS74-unswt-%-ms01-encon-D-r{seed}", "BC": "IDS74-unswt-%-ms01-encon-BC-r{seed}",
	"V02": "IDS74-unswt-%-ms01-encon-V02-r{seed}", "Eon": "IDS73-unswt-%-ms01-encon-cutE-r{seed}",
	"Eoff": "IDS73b-unswt-%-ms01-cutEoff-r{seed}",  # 7615-7617 (Eon repeats) cancelled 21/11
}
BASELINES = HERE.parent / "docs" / "baselines" / "unsw_3way"  # tracked copy of logs/ids/unsw_headroom_1611/bl_*_3way_*.yaml (03/12)


# Lever screens (Luiz 22/11): paired vs the ADOPTED IDS-73 E + dedupe-on flows 7600-7602.
LEVER_CONTROLS = {20421: 7600, 20422: 7601, 20423: 7602}
LEVER_ARMS = ("E", "C", "D24", "D16", "MDL", "E64")
LEVER_NAME = {
	"C": "IDS64-unswt-%-cutE-rktrain-r{seed}", "D24": "IDS65-unswt-%-cutE-b24-r{seed}",
	"D16": "IDS65-unswt-%-cutE-b16-r{seed}", "MDL": "IDS72-unswt-%-cutMDL-r{seed}",
	"E64": "IDS72-unswt-%-64bWb-%-cutE-r{seed}",
}
# IDS-87b (02/12): the IDS-86 graft transferred to unswt — graft-only flows sourced from E (7600-7602), paired vs E.
GRAFT_ARMS = ("E", "G", "RA", "RW")
LEVER_NAME.update({"G": "IDS87b-G-unswt-%-r{seed}-src%", "RA": "IDS87b-RA-unswt-%-r{seed}-src%",
	"RW": "IDS87b-RW-unswt-%-r{seed}-src%"})
GRAFT_PLANE = {"E": "IDS-73", "G": "IDS-87", "RA": "IDS-87", "RW": "IDS-87"}
GRAFT_LEGEND = ("E = adopted production unswt (7600-7602) · G = focused graft (strata_t1) · RA = anchored-random graft · "
	"RW = random graft — all graft-only on E's GA winners (prereg docs/ids87_unswt_graft_transfer_prereg.md)")
# IDS-94 (06/12): IDS-87b extended to n=5 (new E hosts r20424/25 = 7723/7724, graft-only G/RA/RW named IDS94-*) and
# the AB-t / A-t transfer arms (graft-only on every E host). G on r20421-23 is the IDS-87b flow.
N5_CONTROLS = {20421: 7600, 20422: 7601, 20423: 7602, 20424: "IDS73-unswt-%-cutE-r20424", 20425: "IDS73-unswt-%-cutE-r20425"}
N5_GRAFT_ARMS = ("E", "G", "RA", "RW")
N5_T_ARMS = ("G", "ABt", "At")
N5_NAMES = {a: ("IDS87b-%s-unswt-%%-r{seed}-src%%" % a, "IDS94-%s-unswt-%%-r{seed}-src%%" % a) for a in ("G", "RA", "RW")}
N5_NAMES.update({a: ("IDS94-%s-unswt-%%-r{seed}-src%%" % a,) for a in ("ABt", "At")})
N5_PLANE = {"E": "IDS-73", "G": "IDS-87", "RA": "IDS-87", "RW": "IDS-87", "ABt": "IDS-94", "At": "IDS-94"}
N5_LEGEND = ("E = adopted production unswt (7600-7602 + IDS-94 hosts 7723/7724) · G/RA/RW = IDS-87b graft arms (s4/s5 = IDS-87b "
	"Amendment 1, graft-only) · ABt = AB on unswt (T ladder + S floor + T quota {ct_srv_dst, ct_src_dport_ltm} x2) · At = ladder only "
	"(no quota) — prereg docs/ids_unswt_gw_ab_transfer_prereg.md; IDS-94 reads AB-t vs G at n=3 first (s1-s3) AFTER the IDS-87b n=5 verdict")
COLS5 = ("arm", "story", "F1 %  s1 | s2 | s3 | s4 | s5 | mean", "ΔF1", "FPR %  s1 | s2 | s3 | s4 | s5 | mean", "ΔFPR",
	"acc %  s1 | s2 | s3 | s4 | s5 | mean", "Δacc", "cells", "hours")
LEVER_PLANE = {"E": "IDS-73", "C": "IDS-64", "D24": "IDS-65", "D16": "IDS-65", "MDL": "IDS-72", "E64": "IDS-72"}
LEVER_LEGEND = ("E = adopted production unswt (cut E + dedupe on, 7600-7602) · C = train_only feature ranking · "
	"D24 / D16 = ~910 x 24b / ~1970 x 16b neurons at equal cells · MDL = MDLP cuts (no bit budget) · E64 = cut E at 64-bit encoder")


def flow_for(db, arm: str, seed: int):
	if arm == "ctrl":
		return db.execute("select id, status, started_at, completed_at from flows where id=?", (CONTROLS[seed],)).fetchone()
	if arm == "E":
		return db.execute("select id, status, started_at, completed_at from flows where id=?", (LEVER_CONTROLS[seed],)).fetchone()
	if arm in LEVER_NAME:
		return db.execute("select id, status, started_at, completed_at from flows where name like ? and status != 'cancelled' "
			"order by id asc limit 1", (LEVER_NAME[arm].format(seed=seed),)).fetchone()
	return db.execute("select id, status, started_at, completed_at from flows where name like ? and status != 'cancelled' "
		"order by id asc limit 1", (ARM_NAME[arm].format(seed=seed),)).fetchone()


def classical_rows() -> list[tuple]:
	rows = []
	for enc, label in (("thermo16", "16b"), ("thermo16_cutE_dedupe", "16b cut E"), ("raw", "raw top-20")):
		recs = list(ry.load_records(BASELINES / f"bl_temporal_3way_{enc}.yaml"))
		for model in ("xgb", "rf"):
			rs = [r for r in recs if r["model"] == model]
			ms = lambda k: "%.2f±%.2f" % (statistics.mean(r[k] for r in rs), statistics.stdev(r[k] for r in rs))  # noqa: E731
			nodes = statistics.mean(r["nodes"] for r in rs)
			size = "%.0fK nodes" % (nodes / 1e3) if nodes < 1e6 else "%.2fM nodes" % (nodes / 1e6)
			rows.append((f"{model.upper()} {label}", ms("test_f1"), ms("test_fpr").replace("±", "±"), ms("test_acc"), size, "—", "—"))
	return rows


STATE_WORD = {"queued": "q", "flying": "fly", "paused": "pause", "–": "–", "no-row": "?"}
METRICS = (("f1", "F1 %", "%.2f", True), ("fpr", "FPR %", "%.2f", False), ("acc", "acc %", "%.2f", True))
PLANE = {"ctrl": "IDS-56", "D": "IDS-74", "BC": "IDS-74", "V02": "IDS-74", "Eon": "IDS-73", "Eoff": "IDS-73"}
LEGEND = ("ctrl = production unswt until 22/11 (IDS-56 encon) · D = desirability · BC = balance_classes off · "
	"V02 = vote share 0.02 · Eon / Eoff = cut E, dedupe on / off (Eon ADOPTED 22/11)")
COLS = ("arm", "story", "F1 %  s1 | s2 | s3 | mean", "ΔF1", "FPR %  s1 | s2 | s3 | mean", "ΔFPR",
	"acc %  s1 | s2 | s3 | mean", "Δacc", "cells", "hours")


def arm_cells(db, arm: str, seeds: tuple = None) -> list[dict]:
	return [T.cell_values(db, arm, s) for s in (seeds or tuple(CONTROLS))]


def n5_flow_for(db, arm: str, seed: int):
	"""IDS-94 section: E = the host (id or name pattern); graft arms = first non-cancelled flow matching a name pattern."""
	if arm == "E":
		host = N5_CONTROLS[seed]
		if isinstance(host, int):
			return db.execute("select id, status, started_at, completed_at from flows where id=?", (host,)).fetchone()
		pats = (host,)
	else:
		pats = tuple(p.format(seed=seed) for p in N5_NAMES[arm])
	for pat in pats:
		row = db.execute("select id, status, started_at, completed_at from flows where name like ? and status != 'cancelled' "
			"order by id asc limit 1", (pat,)).fetchone()
		if row:
			return row
	return None


def seeds_and_mean(cells: list[dict], key: str, fmt: str) -> str:
	words = [fmt % c["raw"][key] if "raw" in c else STATE_WORD.get(c.get("state", "–"), c.get("state", "–")) for c in cells]
	done = [c["raw"][key] for c in cells if "raw" in c]
	return " | ".join(words + [fmt % (sum(done) / len(done)) if done else "–"])


def paired_delta(cells: list[dict], ctrl: list[dict], key: str, higher_better: bool) -> str:
	pairs = [(c["raw"][key], k["raw"][key]) for c, k in zip(cells, ctrl) if "raw" in c and "raw" in k]
	if not pairs:
		return "–"
	d = [a - b for a, b in pairs]
	better = sum((x > 0) if higher_better else (x < 0) for x in d)
	return "%+.2f (%d/%d)" % (sum(d) / len(d), better, len(d))


def mean_cells(cells: list[dict]) -> str:
	done = [c["raw"]["cells"] for c in cells if "raw" in c]
	return "%.2fM" % (sum(done) / len(done) / 1e6) if done else "–"


def arm_row(arm: str, cells: list[dict], ctrl: list[dict], plane: dict = None, ctrl_arm: str = "ctrl") -> tuple:
	hours = [float(c["hours"]) for c in cells if "raw" in c]
	row = [arm, (plane or PLANE)[arm]]
	for key, _label, fmt, higher in METRICS:
		row += [seeds_and_mean(cells, key, fmt), "—" if arm == ctrl_arm else paired_delta(cells, ctrl, key, higher)]
	return tuple(row + [mean_cells(cells), "%.1f" % (sum(hours) / len(hours)) if hours else "–"])


def classical_arm_rows() -> list[tuple]:
	return [(name, "IDS-9", f1, "", fpr, "", acc, "", size, "") for name, f1, fpr, acc, size, _b, _h in classical_rows()]


def box(rows: list[tuple], split_after: int, cols: tuple = COLS) -> str:
	widths = [max(len(r[i]) for r in rows + [cols]) + 2 for i in range(len(cols))]
	rule = lambda l, m, r, ch="─": l + m.join(ch * w for w in widths) + r  # noqa: E731
	line = lambda r: "│" + "│".join((" " + r[i]).ljust(widths[i]) if i < 2 else r[i].center(widths[i]) for i in range(len(cols))) + "│"  # noqa: E731
	out = [rule("┌", "┬", "┐"), line(cols), rule("├", "┼", "┤")]
	out += [line(r) for r in rows[:split_after]] + [rule("╞", "╪", "╡", "═")] + [line(r) for r in rows[split_after:]]
	return "\n".join(out + [rule("└", "┴", "┘")])


def main():
	T.ARMS, T.SEEDS, T.CONTROLS, T.ARM_NAME, T.flow_for = ARMS, tuple(CONTROLS), CONTROLS, ARM_NAME, flow_for
	db = sqlite3.connect(T.DB, uri=True)
	cells = {a: arm_cells(db, a) for a in ARMS}
	classical = classical_arm_rows()
	wnn = [arm_row(a, cells[a], cells["ctrl"]) for a in ARMS]
	print("unswt (temporal_3way, 16b) · TEST · cell = GA best_f1 · margin_val_cal · seeds r20421-23 · mean = over the "
		"arm's finished seeds · Δ = PAIRED mean vs ctrl (seeds better / paired) · classical = mean±SD · q = queued, fly = running")
	print(LEGEND)
	print(box(classical + wnn, len(classical)))
	lever = {a: arm_cells(db, a) for a in LEVER_ARMS}
	rows = [arm_row(a, lever[a], lever["E"], LEVER_PLANE, "E") for a in LEVER_ARMS]
	print()
	print("unswt LEVER SCREENS (22/11) · same cell and columns · Δ = PAIRED mean vs E (seeds better / paired)")
	print(LEVER_LEGEND)
	print(box(classical + rows, len(classical)))
	graft = {a: arm_cells(db, a) for a in GRAFT_ARMS}
	rows = [arm_row(a, graft[a], graft["E"], GRAFT_PLANE, "E") for a in GRAFT_ARMS]
	print()
	print("unswt GRAFT TRANSFER (IDS-87b, 02/12) · same cell and columns · Δ = PAIRED mean vs E (seeds better / paired)")
	print(GRAFT_LEGEND)
	print(box(classical + rows, len(classical)))
	print_n5(db, classical)


def print_n5(db, classical: list[tuple]) -> None:
	"""IDS-87b at n=5 (G/RA/RW vs E) and IDS-94 (AB-t / A-t vs G), five seeds r20421-25."""
	T.flow_for = n5_flow_for
	seeds = tuple(N5_CONTROLS)
	cells = {a: arm_cells(db, a, seeds) for a in ("E", "G", "RA", "RW", "ABt", "At")}
	rows = [arm_row(a, cells[a], cells["E"], N5_PLANE, "E") for a in N5_GRAFT_ARMS]
	print()
	print("unswt IDS-87b at n=5 (IDS-94 hosts r20424/25) · same cell · Δ = PAIRED mean vs E (seeds better / paired)")
	print(N5_LEGEND)
	print(box(classical + rows, len(classical), COLS5))
	rows = [arm_row(a, cells[a], cells["G"], N5_PLANE, "G") for a in N5_T_ARMS]
	print()
	print("unswt IDS-94 T-stratum transfer · same cell · Δ = PAIRED mean vs G (seeds better / paired) · AB-t vs At = the quota's share (information)")
	print(box(classical + rows, len(classical), COLS5))


if __name__ == "__main__":
	main()
