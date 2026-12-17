"""IDS-95/96/97 tick table: the E hosts on cicids / ciciot vs the 5-seed classical rows (Luiz 08/12: printed only on change).

WNN cells = TEST best_f1 of the GA Neurons 'final' checkpoint, reporting mode margin_val_cal (house reporting cell), plus
margin_fixed0 beside it (the 0.5 threshold: on ciciot it holds FPR far lower). Classical rows = RF / XGB mean±SD over
r20419-23 from logs/ids/ids95_baselines (scripts/ids95_seed_baselines.py, VAL-calibrated, TEST); the TRAIN-only top-20
raw rows (= the IDS-95 hosts' feature list, decision D10) and the same-input 64b cut-E thermometer rows.
hours = flow wall clock, started -> completed (Luiz 16/12), finished runs only: a live value would make the table "change" at
every tick, and the tick's IDS block already prints the running flow's elapsed. '>' = the flow was restarted mid-search, so
the hours before the restart are missing. gens = GA generations flown.
Usage: python3 scripts/ids95_tick_table.py
"""
import sqlite3
import statistics as st
import os
import sys
from datetime import datetime
from pathlib import Path


def _bootstrap() -> None:
	"""WNN-12: wnn.io needs libyaml + the wnn package; the tick runs this with the system python3 -> re-run under the wnn
	venv, with this checkout's src first on sys.path (same as scripts/ctrl_seed_table.py)."""
	sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
	try:
		import yaml  # noqa: F401
	except ImportError:
		venv = "/Users/lacg/wnn/wnn/bin/python"
		os.execv(venv, [venv, *sys.argv])


_bootstrap()
from wnn.io import research_yaml as ry

DB = "file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"
BL = Path(__file__).resolve().parent.parent / "logs" / "ids" / "ids95_baselines"
DATASETS = (("ciciot", "CIC-IoT subsample"), ("cicids", "CICIDS2017"))
SEEDS = (20421, 20422, 20423)
CLASSICAL = (("raw_train_only", "raw top-20 (TRAIN-only)"), ("thermo64_info_gain_mc_train_only", "64b cut E (same input)"))
MODES = ("margin_val_cal", "margin_fixed0")
# IDS-96 (08/12): ciciot capacity arm, 7741 with max_neurons 500, paired vs E r20421.
# IDS-95 grafts (posted by logs/ids/ids95_grafts/graft_waiter_v3/v4 after each dataset's 3rd host): GWx + RA per seed.
GRAFT_ARMS = ("GWx", "RA")
GRAFT_EXP = "Focused Graft (K-fold search)"
# Luiz 17/12: the same flow's after-grid best_f1 TEST cell under each GA row (the GA can end below its own grid: 7771).
GRID_EXP = "Grid Search (neurons x bits)"
EXTRA = {"ciciot": (("E500 r20421 (IDS-96)", "IDS96-E500-ciciot-%-r20421"),)}
# IDS-97 (11/12, prereg docs/ids97_vs15_cs100_prereg.md): same-seed one-key clones of each E host, paired vs that host.
# VS15 = ids_vote_share 0.02 -> 0.15 (ciciot); CS100 = max_neurons 250 -> 50 (cicids).
# P / P48 / Pshuf (ciciot) = RF-importance connectivity prior, the same at 48 bits, shuffled control; CP100 = CS100 + P (cicids).
SEED_ARMS = {ds: tuple((arm, f"IDS97-{arm}-{ds}-%-r{{seed}}") for arm in arms)
	for ds, arms in (("ciciot", ("VS15", "P", "P48", "Pshuf")), ("cicids", ("CS100", "CP100")))}


def classical_rows(ds: str) -> list:
	rows = []
	for enc, label in CLASSICAL:
		recs = list(ry.load_records(BL / f"bl_{ds}_random_3way_{enc}.yaml"))
		for model in ("rf", "xgb"):
			v = [r for r in recs if r["model"] == model]
			if v:
				rows.append((f"{model.upper()} {label}", _ms(v, "test_f1"), _ms(v, "test_fpr")))
	return rows


def _ms(v: list, key: str) -> str:
	xs = [r[key] for r in v]
	return f"{st.mean(xs):.2f}±{st.stdev(xs) if len(xs) > 1 else 0:.2f}"


def run_length(db, fid: int, started: str, completed: str, experiment: str) -> tuple:
	"""(hours text, generations) of a finished flow; '>' marks a search that resumed after a restart."""
	hours = (datetime.fromisoformat(completed) - datetime.fromisoformat(started)).total_seconds() / 3600
	first, last = db.execute("select min(i.iteration_num), max(i.iteration_num) from iterations i join experiments e "
		"on e.id = i.experiment_id where e.flow_id = ? and e.name = ?", (fid, experiment)).fetchone()
	return f"{'>' if (first or 1) > 1 else ''}{hours:.1f}", last or 0


def host_cells(db, pattern: str, experiment: str = "GA Neurons") -> tuple:
	"""(status text, {mode: (f1, fpr)}, (neurons, cells) | None, (hours, gens) | None) for the newest flow whose name matches the LIKE pattern (the experiment's
	'final' best_f1 TEST cell: GA Neurons for an E host, the Focused Graft search for a graft flow)."""
	row = db.execute("select id, status, started_at, completed_at from flows where name like ? order by id desc limit 1",
		(pattern,)).fetchone()
	if not row:
		return "–", {}, None, None
	fid, status = row[0], row[1]
	meta = db.execute("select ts.threshold_metadata, ts.logical_neurons, ts.logical_cells from test_summaries ts join experiments e on e.id = ts.experiment_id "
		"where e.flow_id = ? and e.name = ? and ts.test_point = 'final' and ts.genome_type = 'best_f1'",
		(fid, experiment)).fetchone()
	if not meta:
		return f"{fid} {status}", {}, None, None
	d = ry.loads(meta[0])
	size = (meta[1], meta[2]) if meta[1] is not None else None
	length = run_length(db, fid, row[2], row[3], experiment) if row[2] and row[3] else None
	return f"{fid} done", {m: (d[m]["f1"] * 100, d[m]["fpr"] * 100) for m in MODES if m in d}, size, length


def row_text(label: str, cells: dict, size: tuple | None, length: tuple | None) -> str:
	vc, f0 = cells.get("margin_val_cal"), cells.get("margin_fixed0")
	a = (f"{vc[0]:>13.2f} {vc[1]:>14.2f}" if vc else f"{'':>13} {'':>14}")
	b = (f"{f0[0]:>12.2f} {f0[1]:>13.2f}" if f0 else f"{'':>12} {'':>13}")
	c = f"{size[0]:>7} {size[1] / 1e6:>8.2f}" if size else f"{'':>7} {'':>8}"
	h = f"{length[0]:>6} {length[1]:>5}" if length else ""
	return f"{label:40} {a} │ {b} │ {c} │ {h}".rstrip()


def render(db) -> str:
	out = []
	for ds, title in DATASETS:
		out.append(f"{title} random_3way, TEST (WNN = E host / graft best_f1; classical = 5 seeds r20419-23)")
		out.append(f"{'row':40} {'F1 % val_cal':>13} {'FPR % val_cal':>14} │ {'F1 % fixed0':>12} {'FPR % fixed0':>13}"
			f" │ {'neurons':>7} {'cells M':>8} │ {'hours':>6} {'gens':>5}")
		for label, f1, fpr in classical_rows(ds):
			out.append(f"{label:40} {f1:>13} {fpr:>14} │ {'':>12} {'':>13} │ {'':>7} {'':>8} │")
		hosts = []
		for seed in SEEDS:
			hosts.append((f"E r{seed}", f"IDS95-E-{ds}-%-r{seed}", "GA Neurons"))
			hosts += [(f"  {arm} r{seed} (graft)", f"IDS95-{arm}-{ds}-r{seed}-src%", GRAFT_EXP) for arm in GRAFT_ARMS]
			hosts += [(f"  {arm} r{seed} (IDS-97)", pat.format(seed=seed), "GA Neurons") for arm, pat in SEED_ARMS.get(ds, ())]
		hosts += [(label, pat, "GA Neurons") for label, pat in EXTRA.get(ds, ())]
		for label, pattern, exp in hosts:
			state, cells, size, length = host_cells(db, pattern, exp)
			out.append(row_text(f"{label} ({state})", cells, size, length))
			if exp == "GA Neurons":
				_, grid, grid_size, _ = host_cells(db, pattern, GRID_EXP)
				if grid:
					out.append(row_text("    after grid, same flow", grid, grid_size, None))
		out.append("")
	return "\n".join(out).rstrip()


if __name__ == "__main__":
	print(render(sqlite3.connect(DB, uri=True)))
