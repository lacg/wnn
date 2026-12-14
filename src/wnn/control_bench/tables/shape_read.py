"""The CTRL-146 PATH-TASK block of the track read (--track-shapes, docs/ctrl146_path_tasks_prereg.md): an OPTIONAL
block after the figure tables, never a change to them. One table per shape read (track.py --shape caches, grouped by
their own 'shape' key: no tag is re-derived here); see constants.SHAPE_THRESH."""
from wnn.control_bench.tables.classical import classical
from wnn.control_bench.tables.constants import (ALTI, EXPERIMENTS, SHAPE_HEAD, SHAPE_NOTE, SHAPE_THRESH, TRACK_ARM_ORDER,
	TRACK_MLP_ARMS, TRACK_RIVALS, TRACK_SHORT)
from wnn.control_bench.tables.report import Report
from wnn.control_bench.tables.table_block import TableBlock
from wnn.control_bench.tables.table_options import TableOptions
from wnn.control_bench.tables.track_read import _is_track_mlp, _track_arm, _track_sfx, med3_cell, track_data
from wnn.io import research_yaml as ry


def _shape_caches(sfx: str) -> dict:
	"""shape name -> {controller id: cache} of every track.py --shape cache of this cell / sensor."""
	out = {}
	data = track_data()
	for q in (ry.glob(data, f"*__track_{sfx}_*.yaml") if data.exists() else []):
		pi = f"{sfx}{ALTI}_" in q.name
		if "_fig8_T" in q.name or "+att-" in q.name or ("+ai-" in q.name and not pi):
			continue
		d = ry.load(q)
		if d.get("shape"):   # CTRL-148: a pi re-score keys as '<k>+ai-pi' (classical() prefers it)
			out.setdefault(d["shape"], {})[q.name.split("__")[0] + (ALTI if pi else "")] = d
	return out


def _fmt(v, fmt: str) -> str:
	return "–" if v is None or v != v else fmt % v


def _mission_cells(d: dict) -> list:
	m = d.get("mission", {}).get("per_radius", {})
	cells = [_fmt(m.get(t, {}).get("mission_success_pct"), "%.1f") for t in SHAPE_THRESH]
	ok = [x for x in m.get(SHAPE_THRESH[0], {}).get("t_settle_s", []) if x == x]
	return cells + [_fmt(sum(ok) / len(ok) if ok else None, "%.2f")]


def _shape_cells(d: dict, mission: bool) -> list:
	sa = d.get("succ_at_m", {})
	cells = [_fmt(d.get("success_pct"), "%.1f")] + [_fmt(sa.get(t), "%.1f") for t in SHAPE_THRESH]
	cells += [_fmt(d.get("rmse_xy"), "%.3f"), _fmt(d.get("med_xy"), "%.3f"), med3_cell(d), _fmt(d.get("err"), "%.2f")]
	return cells + (_mission_cells(d) if mission else [])


def _mean(per_seed: list, get):
	v = [x for x in (get(d) for d in per_seed) if x is not None and x == x]
	return sum(v) / len(v) if v else None


def _settle_mean(d: dict, t: str):
	v = [x for x in d.get("mission", {}).get("per_radius", {}).get(t, {}).get("t_settle_s", []) if x == x]
	return sum(v) / len(v) if v else None


def _mission_mean(per_seed: list) -> dict:
	pr = {}
	for t in SHAPE_THRESH:
		ms = _mean(per_seed, lambda d, t=t: d.get("mission", {}).get("per_radius", {}).get(t, {}).get("mission_success_pct"))
		st = _mean(per_seed, lambda d, t=t: _settle_mean(d, t))
		pr[t] = {"mission_success_pct": ms, "t_settle_s": [st] if st is not None else []}
	return {"per_radius": pr}


def _shape_mean(per_seed: list) -> dict:
	"""The arm's mean over its scored seeds (each metric over the seeds that have it)."""
	out = {k: _mean(per_seed, lambda d, k=k: d.get(k)) for k in ("success_pct", "rmse_xy", "med_xy", "err")}
	if all("med3" in d for d in per_seed):   # ABI 94: one seed cache from before Σe3 -> '?'
		out["med3"] = _mean(per_seed, lambda d: d.get("med3"))
	out["succ_at_m"] = {t: _mean(per_seed, lambda d, t=t: d.get("succ_at_m", {}).get(t)) for t in SHAPE_THRESH}
	out["mission"] = _mission_mean(per_seed)
	return out


def _shape_header(mission: bool) -> list:
	h = ["controller", "succ %"] + [f"succ@{t}m %" for t in SHAPE_THRESH] + ["RMSExy m", "MEDxy m", "MEDxyz m", "err °"]
	return h + ([f"mission@{t}m %" for t in SHAPE_THRESH] + ["settle@0.15 s"] if mission else [])


def _wnn_rows(by_k: dict, mission: bool) -> list:
	arms = {}
	for k, d in by_k.items():
		if k.endswith(ALTI) or k == "mpcofB" or k in dict(TRACK_RIVALS) or _is_track_mlp(k):
			continue
		arms.setdefault(_track_arm(k)[0], []).append(d)
	rank = {lab: i for i, lab in enumerate(TRACK_ARM_ORDER)}
	return [[f"{lab} μn={len(arms[lab])}"] + _shape_cells(_shape_mean(arms[lab]), mission)
		for lab in sorted(arms, key=lambda x: (rank.get(x, 99), x))]


def _mlp_rows(by_k: dict, mission: bool) -> list:
	rows = []
	for pre, lab in TRACK_MLP_ARMS:
		ds = [d for k, d in by_k.items() if k.startswith(pre + "_s")]
		if ds:
			rows.append([f"{lab} μn={len(ds)}"] + _shape_cells(_shape_mean(ds), mission))
	return rows


def _classical_rows(by_k: dict, keys: list, mission: bool) -> list:
	"""CTRL-148: one row per classical controller (k, label) with a cache, the pi re-score preferred (see classical)."""
	rows = []
	for k, lab in keys:
		d, nsfx = classical(by_k, k)
		if d is not None:
			rows.append([lab + nsfx] + _shape_cells(d, mission))
	return rows


def _shape_rows(by_k: dict, mission: bool) -> list:
	"""Reference row B, the WNN arms (mean over seeds), the rivals, the MLP arms."""
	rows = _classical_rows(by_k, [("mpcofB", TRACK_SHORT["mpcofB"])], mission)
	rows += _wnn_rows(by_k, mission)
	rows += _classical_rows(by_k, [(k, TRACK_SHORT.get(k, lab)) for k, lab in TRACK_RIVALS], mission)
	return rows + _mlp_rows(by_k, mission)


def build_shapes(o: TableOptions, report: Report) -> Report:
	"""CTRL-146: append the path-task block (one table per --track-shapes read) to the track report."""
	sfx = _track_sfx(o.cell or EXPERIMENTS["track"]["cell"], o.pos_sensor)
	caches = _shape_caches(sfx)
	report.text("")
	report.text(SHAPE_HEAD.format(sfx=sfx))
	for shape in [x.strip() for x in o.track_shapes.split(",") if x.strip()]:
		mission = shape.startswith("waypoints")
		rows = _shape_rows(caches.get(shape, {}), mission)
		report.text("")
		if rows:
			report.table(TableBlock(style="box", header=tuple(_shape_header(mission)), rows=tuple(rows), title=f"shape {shape}"))
		else:
			report.text(f"shape {shape} — not scored yet")
	report.text(SHAPE_NOTE)
	return report
