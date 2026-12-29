"""CTRL-210's table (docs/ctrl210_no_thrust_error.md section 4): the standard columns of the R3-B memories with and without the thrust error, side by side, and the share of the
gap to MPCOF tuned and to the PID with the tilt correction that the error explains. Reads files only; a seed counts once all four tasks are read in both conditions.
  python -m wnn.control_bench.mismatch.no_thrust_error_table"""
import os

from wnn.control_bench.mismatch import plan
from wnn.control_bench.mismatch.no_thrust_error import out_dir, stem
from wnn.control_bench.tables.formatting import with_level
from wnn.control_bench.tables.track_read import _track_load
from wnn.io import research_yaml as ry

STORIES = ("ctrl196", "ctrl187", "ctrl190")
PERIODS = ("15", "5.5", "3.5")
HOLD = (("succ %", 2), ("stable %", 2), ("err °", 3), ("tilt °", 3), ("heading °", 3), ("pos m", 3))
FIG8 = (("succ %", 2), ("RMSExyz m", 3), ("tilt vs path °", 2), ("heading °", 2))
COLUMNS = tuple(("hold", c, d) for c, d in HOLD) + tuple((t, c, d) for t in PERIODS for c, d in FIG8)
RIVALS = (("MPCOF tuned", "ctrl176/allin/mpcofBt", "ctrl176/track/mpcofB"), ("PID + tilt corr.", "ctrl204/test/allin/pidabp", "ctrl204/test/track/pidabp"))


def hold_cells(path) -> dict:
	d = with_level(ry.load(path), path)
	level, n = d["level"], d["episodes"]
	return dict(zip((("hold", c) for c, _ in HOLD), (100 * (1 - d["track_fail"] / n), 100 * (1 - level["fails"] / n), level["err"], level["tilt"], level["heading"], d["pos"]), strict=True))


def fig8_cells(path, t: str) -> dict:
	d = _track_load(path)   # its success_pct is rounded near 100 (2 lost of 3500 = 99.9), so the exact count is used
	return dict(zip(((t, c) for c, _ in FIG8), (100 * (1 - d["fails"] / d["episodes"]), d["rmse3"], d["tilt_path"], d["heading"]), strict=True))


def cells(hold, fig8) -> "dict | None":
	"""Every column of one controller; None while a file is missing. `fig8`: period -> path."""
	from wnn.control_bench.scoring.level_attitude import out_path
	paths = [hold, *fig8.values()]
	if not all(ry.exists(p) for p in paths) or not all(ry.exists(out_path(hold) if p is hold else p.parent / "path_attitude" / p.name) for p in paths):
		return None
	return {k: v for part in (hold_cells(hold), *(fig8_cells(p, t) for t, p in fig8.items())) for k, v in part.items()}


def rival(hold_stem: str, track_stem: str) -> dict:
	logs = plan.BenchPaths.from_env().logs
	return cells(logs / f"{hold_stem}+ai-pi__all{plan.SENSOR}__10s.yaml", {t: logs / f"{track_stem}__track_all{plan.SENSOR}+ai-pi_fig8_T{t}.yaml" for t in PERIODS})


def pairs(arm) -> dict:
	"""seed -> (with the error, without it)."""
	from pathlib import Path
	out = {}
	for s in arm.seeds:
		old, new, name = plan.published_stem(arm, s), Path(out_dir()), f"{arm.registry}_s{s}_15k"
		with_error = cells(Path(old + "__all+pos-mocap__10s.yaml"), {t: Path(f"{old}__track_all+pos-mocap_fig8_T{t}.yaml") for t in PERIODS})
		without = cells(new / f"{stem(name, 'hold')}.yaml", {t: new / f"{stem(name, t)}.yaml" for t in PERIODS})
		if with_error and without:
			out[s] = (with_error, without)
	return out


def mean(rows: list) -> dict:
	return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}


def worse_by(column: str, ours: float, theirs: float) -> float:
	"""How much worse `ours` is, > 0 = worse; only the % columns are better when they go up."""
	return theirs - ours if column.endswith("%") else ours - theirs


def share(column: str, with_error: float, without: float, theirs: float) -> str:
	"""The part of the gap to the rival that goes with the error; '–' where R3-B with it is not worse."""
	gap = worse_by(column, with_error, theirs)
	return "–" if gap <= 1e-9 else f"{100 * worse_by(column, with_error, without) / gap:.0f} %"


def table(arm, found: dict, rivals: dict) -> list:
	before, after = (mean([p[i] for p in found.values()]) for i in (0, 1))
	out = [f"{arm.name}, n = {len(found)} (s{', s'.join(map(str, found))})", f"{'task':5s} {'column':15s} {'with error':>10s} {'without':>9s} {'better on':>10s}" +
		"".join(f" {lab:>17s} {'explained':>9s}" for lab in rivals)]
	for t, c, digits in COLUMNS:
		k, better, same = (t, c), sum(worse_by(c, *(p[i][t, c] for i in (0, 1))) > 0 for p in found.values()), sum(p[0][t, c] == p[1][t, c] for p in found.values())
		out.append(f"{t:5s} {c:15s} {before[k]:10.{digits}f} {after[k]:9.{digits}f} {f'{better}/{len(found)}' + (f' ={same}' if same else ''):>10s}" +
			"".join(f" {r[k]:17.{digits}f} {share(c, before[k], after[k], r[k]):>9s}" for r in rivals.values()))
	return out


def main():
	rivals = {lab: rival(h, t) for lab, h, t in RIVALS}
	print("CTRL-210: R3-B on the standard TEST, 35 drones x 100 flights per seed and task, with and without the random +-10 % error on its hover thrust. The rivals never carry it.\n"
		"better on = seeds that are better without the error ('=k': k seeds the same). explained = the share of the gap to that rival that goes when the error goes; – = no gap, more than 100 % = R3-B is then ahead.")
	for arm in (a for story in STORIES for a in plan.R3_ARMS if a.story == story):
		found = pairs(arm)
		print("\n" + ("\n".join(table(arm, found, rivals)) if found else f"{arm.name}: no seed complete"))


if __name__ == "__main__":
	os.environ.setdefault("ALLIN_POS_SENSOR", "mocap")
	main()
