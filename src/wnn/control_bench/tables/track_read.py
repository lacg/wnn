"""The figure-8 TRACKING read (CTRL-101): the MPCOF row-B reference, one row per WNN arm, the rivals, the
[alt-integral] rival rows, the MLP slot, then the LITERATURE context (moved from scripts/ctrl_seed_table.py main_track,
CTRL-124)."""
import re
from pathlib import Path

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.scoring.path_attitude import out_path as attitude_path
from wnn.control_bench.tables.constants import (ALTI, ALTI_LEGEND, EXPERIMENTS, NO_ALTI, REF_TAG,
	TEACHER_FREE_SENSOR, TRACK_ARM_LABEL, TRACK_ARM_ORDER, TRACK_COLS,
	TRACK_FAILS_I, TRACK_LIT_NOTE, TRACK_LITERATURE, TRACK_MEAN_KEYS, TRACK_MERGED_COLS, TRACK_MLP_ARMS, TRACK_OURS_NOTE,
	TRACK_RIVALS, TRACK_SHORT, TRACK_SUCC_NOTE)
from wnn.io import research_yaml as ry
from wnn.control_bench.tables import fair_rows
from wnn.control_bench.tables.report import Report
from wnn.control_bench.tables.table_block import TableBlock
from wnn.control_bench.tables.table_options import TableOptions
from wnn.control_bench.tables.teacher_free_source import TeacherFreeSource


def track_data() -> Path:
	return BenchPaths.from_env().track_data


def _track_sfx(cell: str, pos: str = None) -> str:
	"""'<cell>' or '<cell>+pos-<pos>-<hash>' of the track.py caches (stress_cells.pos_sensor_tag); one hash only."""
	if not pos:
		return cell
	# CTRL-103: a rival re-scored with the altitude integrator carries '+ai-<mode>' after the sensor tag (same sensor);
	# CTRL-117: a rival read on the unled G5 reference carries '+att-now' (same sensor); CTRL-152: '+ref-<mode>' (a rival on
	# another reference; same sensor; its caches never match '<sfx>_fig8_' so the standard read skips them); CTRL-152 /
	# WNN-18: '+tpo-<w>' / '+k-..' (RivalVariant.tag, a rival flown at another omega / knobs; same sensor) likewise.
	data = track_data()
	hs = {_cut(p.name.split("__track_")[1].split("_fig8_")[0], ("+ai-", "+att-", REF_TAG, "+tpo-", "+k-"))
	      for p in ry.glob(data, f"*__track_{cell}+pos-{pos}-*_fig8_T*.yaml")} if data.exists() else set()
	if len(hs) > 1:
		raise SystemExit("ctrl_seed_table: %d different '%s' track caches %s (an edited preset?) — keep one" % (len(hs), pos, sorted(hs)))
	return hs.pop() if hs else f"{cell}+pos-{pos}-none"


def _cut(name: str, tags: tuple) -> str:
	"""name up to the first of the variant tags (the sensor part of a track cache suffix)."""
	for t in tags:
		name = name.split(t)[0]
	return name


def _track_cache(k: str, sfx: str, t: float):
	"""CTRL-114 §3.2: on the figure-8 read fails == track-fail exactly (a non-crashed episode always reaches the window),
	so a pre-CTRL-110 cache displays track_fail_pct from fails — a display fallback, not a re-score."""
	p = track_data() / f"{k}__track_{sfx}_fig8_T{t:g}.yaml"
	return _track_load(p) if ry.exists(p) else None


def _track_load(p: Path) -> dict:
	"""One track cache, with the §3.2 track-fail display fallback (see _track_cache)."""
	d = ry.load(p)
	if d.get("track_fail_pct") is None and d.get("fails") is not None and d.get("episodes"):
		d["track_fail_pct"] = 100.0 * d["fails"] / d["episodes"]
	att = attitude_path(p)   # CTRL-192: the attitude read that repeats this flight
	if ry.exists(att):
		a = ry.load(att)
		d["tilt_path"], d["heading"] = a["tilt_path"], a["heading"]
	return d


def _track_cells(s, md: int = 3) -> list:
	"""md = decimals of the metre columns (3 = mm, the compact table; Luiz 03/12)."""
	if s is None:
		return ["–"] * len(TRACK_COLS)
	f = lambda v, d: "–" if v is None or v != v else f"{v:.{d}f}"   # Luiz 09/12: no "nan" — a success-conditioned mean with 0 succ eps is "–"  # noqa: E731
	tfp = s.get("track_fail_pct")
	return [f(s.get("success_pct"), 1), f(s.get("rmse3"), md), f(s.get("rmse_xy"), md), f(s.get("med_xy"), md),
	        med3_cell(s, md), f(s.get("max3"), md), _attitude_cell(s, "tilt_path"), _attitude_cell(s, "heading"),
	        f"{s.get('fails', '–')}/{s.get('episodes', '–')}", "?" if tfp is None else f(tfp, 2)]


def med3_cell(s, md: int = 3) -> str:
	"""MEDxyz m (ABI 94): '?' = a cache without the key (scored before Σe3 existed), '–' = no successful episode."""
	if "med3" not in s:
		return "?"
	v = s["med3"]
	return "–" if v is None or v != v else f"{v:.{md}f}"


def _attitude_cell(s, key: str) -> str:
	"""CTRL-192: '?' = the attitude read of this flight is missing (in a mean row: of one of the seeds)."""
	return "?" if s.get(key) is None else f"{s[key]:.2f}"


def _track_arm(name: str):
	"""cache controller id -> (arm label, seed) ; e.g. l2bnmp_mocap_tr_s2 -> ('TR (tracking)', 2)."""
	m = re.match(r"^(.*)_s(\d+)$", name)
	base, seed = (m.group(1), int(m.group(2))) if m else (name, 0)
	for pre, lab in TRACK_ARM_LABEL:
		if base == pre:
			return lab, seed
	return base, seed


def _track_mean_row(label: str, per_seed: dict, seeds: list) -> list:
	"""Luiz 03/12: the per-seed cells wrapped the terminal at n=5 — WNN rows show the MEAN over the arm's scored seeds
	(label gets 'μn=N'); fails = mean per seed (out of 3500, comparable to the single-run rival rows). nan seeds skipped."""
	have = [per_seed[s] for s in seeds if per_seed.get(s) is not None]
	if not have:
		return [label] + ["–"] * len(TRACK_COLS)
	mean = {}
	for k in TRACK_MEAN_KEYS:
		v = [d.get(k) for d in have if d.get(k) is not None and d.get(k) == d.get(k)]
		mean[k] = sum(v) / len(v) if v else None
	mean["episodes"] = have[0].get("episodes", "–")
	for k in ("track_fail_pct", "tilt_path", "heading"):
		if any(d.get(k) is None for d in have):
			mean[k] = None   # one seed cache without the column: the mean is unknown, not partial
	if any("med3" not in d for d in have):
		del mean["med3"]   # one seed cache from before Σe3: '?' (unknown), never a partial mean
	cells = _track_cells(mean)
	cells[TRACK_FAILS_I] = "–" if mean["fails"] is None else f"{mean['fails']:.0f}"
	return [f"{label} μn={len(have)}"] + cells


def _track_seed_row(label: str, per_seed: dict, seeds: list) -> list:
	"""per_seed: seed -> cache dict. Each metric cell = the seeds' values joined by ' | ' ('–' if missing)."""
	cols = [_track_cells(per_seed.get(s)) for s in seeds]
	for c in cols:   # fails as a count (episodes in the header)
		c[TRACK_FAILS_I] = c[TRACK_FAILS_I].split("/")[0]
	return [label] + [" | ".join(c[i] for c in cols) for i in range(len(TRACK_COLS))]


def _is_track_mlp(k: str) -> bool:
	"""A CTRL-108 MLP track cache (its own row at the bottom, never a WNN arm)."""
	return any(k.startswith(pre + "_s") for pre, _ in TRACK_MLP_ARMS)


def _track_all_seeds(sfx: str, rivals: set) -> list:
	"""Every WNN seed with a track cache of this sfx at any T (n=5 extension, 03/12); [1, 2, 3] when none."""
	seeds = set()
	data = track_data()
	if data.exists():
		for p in ry.glob(data, f"*__track_{sfx}_fig8_T*.yaml"):
			k = p.name.split("__")[0]
			m = re.match(r"^.*_s(\d+)$", k)
			if k not in rivals and not _is_track_mlp(k) and m:
				seeds.add(int(m.group(1)))
	return sorted(seeds) or [1, 2, 3]


def _track_mlp_rows(o: TableOptions, sfx: str, t: float, seeds: list) -> list:
	"""CTRL-108: one row per paired MLP arm, the same mean / per-seed layout as a WNN arm (seeds = the WNN arms' pool)."""
	rows = []
	for pre, lab in TRACK_MLP_ARMS:
		per_seed = {s: _track_cache(f"{pre}_s{s}", sfx, t) for s in seeds}
		if all(v is None for v in per_seed.values()):
			continue   # CTRL-141 (Luiz 08/12): hidden until scored
		rows.append((_track_seed_row if o.track_seeds else _track_mean_row)(lab, per_seed, seeds))
	return rows


def teacher_free_seed_cells(p: Path) -> dict:
	"""One stored figure-8 read as {TRACK_COLS name: printed cell}."""
	return dict(zip(TRACK_COLS, _track_cells(_track_load(p))))


def _teacher_free_rows(o: TableOptions, t: float, seeds: list) -> list:
	"""CTRL-170 (Luiz 25/12): one row per teacher-free arm with a figure-8 TEST read (teacher_free/track_test_read.py), on
	that read's own cell only; the same mean / per-seed layout as a WNN arm."""
	cell = o.cell or EXPERIMENTS["track"]["cell"]
	if o.pos_sensor != TEACHER_FREE_SENSOR or cell != "all":
		return []
	rows, source = [], TeacherFreeSource(o.split)
	for arm, lab in source.arms():
		own = list(source.row_seeds(lab, seeds))
		files = {s: source.track_file(arm.format(s=s), cell, t) for s in own}
		per_seed = {s: _track_load(p) for s, p in files.items() if ry.exists(p)}
		if per_seed:
			rows.append((_track_seed_row if o.track_seeds else _track_mean_row)(lab, per_seed, own))
	return rows


def _track_wnn_arms(sfx: str, t: float, rivals: set) -> tuple:
	"""label -> {seed: cache} for every WNN arm scored at this T, plus the labels in display order."""
	data = track_data()
	wnn = sorted(p for p in ry.glob(data, f"*__track_{sfx}_fig8_T{t:g}.yaml") + ry.glob(data, f"*__track_{sfx}_fig8_T{t:g}__clamp*.yaml")
	             if p.name.split("__")[0] not in rivals and not _is_track_mlp(p.name.split("__")[0])) if data.exists() else []
	arms = {}
	for p in wnn:
		lab, seed = _track_arm(p.name.split("__")[0])
		arms.setdefault(lab, {})[seed] = _track_load(p)
	rank = {lab: i for i, lab in enumerate(TRACK_ARM_ORDER)}
	return arms, sorted(arms, key=lambda lab: (rank.get(lab, 99), lab))


def _one_row(k: str, sx: str, lab: str, t: float) -> list:
	return [lab] + _single_cells(_track_cache(k, sx, t))


def _single_cells(d) -> list:
	"""One single-score read's cells, fails without its denominator."""
	cells = _track_cells(d)
	return [cells[i] if i != TRACK_FAILS_I else cells[i].split("/")[0] for i in range(len(TRACK_COLS))]


def _read_cells(p) -> list:
	return _single_cells(None if p is None else _track_load(p))


def _classical_row(k: str, sfx: str, lab: str, t: float) -> list:
	"""CTRL-148: the pi re-score ('+ai-pi') under the plain label, else the no-integral cache + NO_ALTI."""
	if _track_cache(k, f"{sfx}{ALTI}", t) is not None:
		return _one_row(k, f"{sfx}{ALTI}", lab, t)
	return _one_row(k, sfx, lab + NO_ALTI, t)


def _track_rows(o: TableOptions, sfx: str, t: float, rivals: set) -> tuple:
	"""The rows of one T (reference, WNN arms, rivals, [alt-integral] rival rows, MLP slot) and the seeds pooled."""
	arms, order = _track_wnn_arms(sfx, t, rivals)
	seeds = TeacherFreeSource(o.split).track_seeds(sorted({s for d in arms.values() for s in d}) or [1])
	# CTRL-148 (Luiz 13/12 07:00): ONE row per classical controller, the pi re-score (the TWTM teacher's altitude law);
	# the no-integral and +pole3 variants left the standard table.
	rows = [_classical_row("mpcofB", sfx, TRACK_SHORT["mpcofB"], t)]
	rows += [(_track_seed_row if o.track_seeds else _track_mean_row)(lab, arms[lab], seeds) for lab in order]
	rows += _teacher_free_rows(o, t, seeds)
	classical = lambda k, lab: _classical_row(k, sfx, lab, t)  # noqa: E731
	rows += fair_rows.track_rows(t, classical, _read_cells) if TeacherFreeSource(o.split).is_r3_test else [classical(k, TRACK_SHORT.get(k, lab)) for k, lab in TRACK_RIVALS]
	rows += _track_mlp_rows(o, sfx, t, seeds)
	return rows, seeds


def _track_key(label: str) -> str:
	return label.split(" μn=")[0]


def _track_join_on_label(per_t: list) -> tuple:
	"""label key -> [per-T cell list] (missing T = '–'), the display names (μn from the first T that has it), the order."""
	order, cells, names = [], {}, {}
	for i, rows in enumerate(per_t):
		for r in rows:
			k = _track_key(r[0])
			if k not in cells:
				order.append(k)
				cells[k] = [["–"] * len(TRACK_MERGED_COLS) for _ in per_t]
			if k not in names or (" μn=" in r[0] and " μn=" not in names[k]):
				names[k] = r[0]
			cells[k][i] = [r[1 + j] for _, j in TRACK_MERGED_COLS]
	return order, cells, names


def _track_merged_rows(per_t: list) -> list:
	"""One row per controller; metric m's cell = its per-T values joined by ' | ', right-aligned per period."""
	order, cells, names = _track_join_on_label(per_t)
	nt = len(per_t)
	w = [[max(len(cells[k][t][m]) for k in order) for t in range(nt)] for m in range(len(TRACK_MERGED_COLS))]
	return [[names[k]] + [" | ".join(cells[k][t][m].rjust(w[m][t]) for t in range(nt)) for m in range(len(TRACK_MERGED_COLS))]
	        for k in order]


def merged_mean_cells(per_period: list) -> dict:
	"""label -> {column: cell} of stored reads, each the mean over the row's seeds, the periods side by side. per_period: one {label: {seed: file}} per period."""
	rows = [[_track_mean_row(lab, {s: _track_load(p) for s, p in files.items()}, list(files)) for lab, files in by_label.items()] for by_label in per_period]
	columns = [c.split(" ", 1)[1] for c, _ in TRACK_MERGED_COLS]   # without the block's name, LIT or OURS
	return {_track_key(r[0]): dict(zip(columns, r[1:])) for r in _track_merged_rows(rows)}


def _track_head(o: TableOptions, sfx: str, rivals: set, split: bool) -> str:
	return (f"experiment: track ({sfx}), {EXPERIMENTS['track']['desc']}; success-conditioned means, fails = lost track (D7 1.0 m) or sim diverged, "
	      f"out of {TeacherFreeSource(o.split).seed_episodes} episodes per seed{' (VAL)' if TeacherFreeSource(o.split).is_val else ''}; " + ("WNN rows list seeds as " + " | ".join(f"s{s}" for s in _track_all_seeds(sfx, rivals)) if o.track_seeds
	      else "WNN rows = MEAN over the arm's scored seeds (μn=N; fails = mean per seed; --track-seeds for the per-seed view)")
	      + ("" if split else "; metres for RMSExy / RMSExyz / MEDxy / MEDxyz (RMSExyz = the 3-D RMSE, RMSE3 of --track-split; MEDxyz = "
	        "the mean 3-D distance, '?' = a cache scored before it); "
	        "--track-split for one table per T with all columns (RMSE3, max)"))


def _split_tables(periods, per_t, sfx, report: Report) -> None:
	for t, (rows, seeds) in zip(periods, per_t):
		report.text("")
		report.table(TableBlock(style="box", header=("controller", *TRACK_COLS), rows=tuple(rows),
			title=f"T = {t:g} s ({sfx}) — WNN seeds pooled: " + " | ".join(f"s{s}" for s in seeds)))


def _merged_tables(periods, per_t, sfx, report: Report) -> None:
	seeds = sorted({s for _, ss in per_t for s in ss})
	report.text("")
	report.text("every cell = T " + " | ".join(f"{t:g} s" for t in periods) + f" ({sfx}) — WNN seeds pooled: " + " | ".join(f"s{s}" for s in seeds))
	merged = _track_merged_rows([r for r, _ in per_t])
	nlit = sum(1 for c, _ in TRACK_MERGED_COLS if c.startswith("LIT"))
	# CTRL-114: the two blocks as two stacked tables (one table was ~190 columns wide)
	report.table(TableBlock(style="box", header=tuple(["controller"] + [c[4:] for c, _ in TRACK_MERGED_COLS[:nlit]]),
		rows=tuple(r[:1 + nlit] for r in merged), title="LITERATURE block"))
	report.table(TableBlock(style="box", header=tuple(["controller"] + [c[5:] for c, _ in TRACK_MERGED_COLS[nlit:]]),
		rows=tuple(r[:1] + r[1 + nlit:] for r in merged), title="ATTITUDE block (perfect = 0)"))


def build_track(o: TableOptions) -> Report:
	"""CTRL-101: the MPCOF row-B reference (B88 = CTRL-88 tuned) on top, then one row per WNN arm (mean over seeds, or
	the seeds inline with --track-seeds), the rivals, the [alt-integral] rival rows, the MLP slot; then the LITERATURE
	block (context only). Default: ONE table with the periods side by side; --track-split / --track-seeds: one per T."""
	report = Report("track")
	cell = o.cell or EXPERIMENTS["track"]["cell"]
	periods = [float(x) for x in (o.track_T or "15,5.5,3.5").split(",")]
	rivals = {"mpcofB"} | {k for k, _ in TRACK_RIVALS}
	sfx = _track_sfx(cell, o.pos_sensor)
	split = o.track_split or o.track_seeds
	report.text(_track_head(o, sfx, rivals, split))
	per_t = [_track_rows(o, sfx, t, rivals) for t in periods]
	(_split_tables if split else _merged_tables)(periods, per_t, sfx, report)
	if any(_teacher_free_rows(o, t, seeds) for t, (_, seeds) in zip(periods, per_t)):
		report.text(TeacherFreeSource(o.split).track_note)
	for line in (ALTI_LEGEND, TRACK_SUCC_NOTE, TRACK_LIT_NOTE, TRACK_OURS_NOTE, "",
		"LITERATURE (real flight, different hardware / sensing — context, not a comparison; T = 15 / 5.5 / 3.5):"):
		report.text(line)
	for lab, v in TRACK_LITERATURE:
		report.text(f"  {lab}: {v}")
	return report
