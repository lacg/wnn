"""Row builders of the controller tables: per-seed cells, paired means, unpaired totals, the arms layout, the compact
SUMMARY / PER SEED rows and the single-score reference / rival rows (moved verbatim from scripts/ctrl_seed_table.py,
CTRL-124). `log` = (ends, starts, minutes, cells, exp) as before."""
import statistics

from wnn.control_bench.tables.classical import classical
from wnn.control_bench.tables.constants import (ALTI, COLUMNS, EXP_COLUMNS, MLP_ARMS, RAW_I, REF_ROW, RIVAL_ROWS, SEED_KEYS,
	SIZE_COLS, SUMMARY_KEYS, TIEBREAK, TUNED_LABEL, TUNED_REF_ROW, UNIT, UNITS_EPS)
from wnn.control_bench.tables.formatting import (att_fail_pct, fmt_cell, fmt_tb, mean_min, mean_or_dash, mean_tb, opt, pooled_succ,
	raw_of, stable_pct, succ_pct, track_fail_pct)
from wnn.control_bench.tables.full_memory import mean_full_kb
from wnn.control_bench.tables.mlp_size import kb_of_cells
from wnn.control_bench.tables.run_index import lookup


def seed_values(arms, seed, log):
	"""Per arm: dict of formatted metric strings + the raw row (or the state word)."""
	ends, starts, minutes, cells, exp = log
	out = []
	for _, pat in arms:
		tag, state = lookup(pat, seed, ends, starts)
		if tag is None:
			out.append({"state": state})
			continue
		if exp is not None:
			if tag not in exp:
				out.append({"state": "p", **fmt_tb(cells.get(tag), minutes.get(tag))})
				continue
			row = raw_of(exp[tag])
		else:
			row = ends[tag]
		out.append({**fmt_cell(row), **fmt_tb(cells.get(tag), minutes.get(tag)), "tag": tag})
	return out


def mean_values(per_seed):
	"""PAIRED means over the seeds where every arm WITH RESULTS finished (arms with none show '–');
	stable floored from pooled fails."""
	cols = list(zip(*per_seed.values()))
	active = [a for a, col in enumerate(cols) if any("raw" in c for c in col)]
	common = [cells for cells in per_seed.values() if all("raw" in cells[a] for a in active)]
	if not common:
		return None, 0
	n = len(common)
	out = []
	for a in range(len(cols)):
		if a not in active:
			out.append({"state": "–"})
			continue
		rows = [cells[a]["raw"] for cells in common]
		tb = mean_tb([cells[a] for cells in common])
		fails = sum(r[3] for r in rows)
		out.append({"raw": tuple(statistics.mean(r[i] for r in rows) for i in range(3)) + (fails,),
			"stable": "%.2f" % stable_pct(fails, UNITS_EPS * n, 2), "err": "%.3f" % statistics.mean(r[0] for r in rows),
			"steady": "%.3f" % statistics.mean(r[1] for r in rows), "pos": "%.3f" % statistics.mean(r[2] for r in rows),
			"fails": "%d" % fails, **tb})
	return out, n


def total_values(per_seed):
	"""UNPAIRED totals: each arm over ALL its own finished seeds (Luiz 19/11: the paired mean hid fails on seeds
	another arm has not reached yet). fails = count per arm (denominator = n_arm x 3500, n in the row label); err/steady/pos = that arm's own mean."""
	out = []
	for col in zip(*per_seed.values()):
		done = [c for c in col if "raw" in c]
		rows = [c["raw"] for c in done]
		if not rows:
			out.append({"state": "–"})
			continue
		n, fails = len(rows), sum(r[3] for r in rows)
		out.append({"stable": "%.2f" % stable_pct(fails, UNITS_EPS * n, 2), "err": "%.3f" % statistics.mean(r[0] for r in rows),
			"steady": "%.3f" % statistics.mean(r[1] for r in rows), "pos": "%.3f" % statistics.mean(r[2] for r in rows),
			"fails": "%d" % fails, "n": n, **mean_tb(done)})
	return out


def joined(cells, key):
	return "|".join(c.get(key, c.get("state", "–")) for c in cells)


def deltas(cells):
	"""Δ last − first for err / steady / pos (pair style)."""
	a, b = cells[0], cells[-1]
	if "raw" not in a or "raw" not in b:
		return ["", "", ""]
	return ["%+.3f" % (b["raw"][i] - a["raw"][i]) for i in range(3)]


def pair_deltas(cells, pairs):
	"""One "err/steady/pos" Δ cell per (x, y) arm-index pair; blank until both arms finished."""
	out = []
	for x, y in pairs:
		a, b = cells[y], cells[x]
		out.append("/".join("%+.3f" % (b["raw"][i] - a["raw"][i]) for i in range(3)) if "raw" in a and "raw" in b else "")
	return out


def extra(cells, style, pairs):
	if pairs:
		return pair_deltas(cells, pairs)
	return deltas(cells) if style == "pair" else []


def build_rows(arms, seeds, log, style, pairs=()):
	per_seed = {s: seed_values(arms, s, log) for s in seeds}
	rows = []
	for s, cells in per_seed.items():
		rows.append(["s%d" % s] + [joined(cells, k) for k in COLUMNS] + extra(cells, style, pairs))
	mean, n = mean_values(per_seed)
	if mean:
		row = ["mean (n=%d)" % n] + [joined(mean, k) for k in COLUMNS]
		rows.append(row + extra(mean, style, pairs))
	total = total_values(per_seed)
	if any("n" in t for t in total) and any("n" in t and t["n"] != n for t in total):
		nn = "/".join(str(t.get("n", 0)) for t in total)
		rows.append(["all (n=%s)" % nn] + [joined(total, k) for k in COLUMNS] + [""] * len(extra(total, style, pairs)))
	return rows


def arm_summary(cells, key):
	"""One arm's per-seed values for `key`, then its own mean (fails: total) over its finished seeds."""
	vals = "|".join(c.get(key, c.get("state", "–")) for c in cells)
	done = [c for c in cells if "raw" in c]
	if len(done) < 2 or key in TIEBREAK:
		return vals
	if key == "fails":
		return "%s  Σ%d/%d" % (vals, sum(c["raw"][3] for c in done), UNITS_EPS * len(done))
	if key == "stable":
		return "%s  μ%.2f" % (vals, stable_pct(sum(c["raw"][3] for c in done), UNITS_EPS * len(done), 2))
	if key == "track_fail":
		tf = [c["raw"][5] if len(c["raw"]) > 5 else None for c in done]
		return vals if None in tf else "%s  μ%s" % (vals, track_fail_pct(sum(tf), UNITS_EPS * len(done)))
	if key == "att_fail":
		return "%s  μ%.2f" % (vals, att_fail_pct(sum(c["raw"][3] for c in done), UNITS_EPS * len(done)))
	if key in ("pos_succ", "tilt"):
		v = pooled_succ([c["raw"] for c in done], 8 if key == "pos_succ" else 7)
		return vals if v is None else "%s  μ%.3f" % (vals, v)
	i = {"err": 0, "steady": 1, "pos": 2, "pos_ok": 4}[key]
	if any(len(c["raw"]) <= i or c["raw"][i] is None for c in done):
		return vals
	return "%s  μ%.3f" % (vals, statistics.mean(c["raw"][i] for c in done))


def mlp_cell(d):
	"""One MLP seed's all-in summary as a seed_values cell (tie-breakers n/a: no TRUE keys, no runs.log wall time)."""
	if d is None:
		return {"state": "–", "tb": (None, None), "cells": "–", "min": "–"}
	return {**fmt_cell(raw_of(d)), "tb": (None, None), "cells": "–", "min": "–"}


def mlp_rows(seeds, by_k, columns=EXP_COLUMNS):
	"""CTRL-84: one row per MLP arm in the arms layout (seeds in order, then the arm's own μ / Σ)."""
	return [[lab] + [arm_summary([mlp_cell(by_k.get("mlp%s_s%d" % (arm, s))) for s in seeds], k) for k in columns]
		for arm, lab in MLP_ARMS]


def build_rows_arms(arms, seeds, log, columns=COLUMNS):
	"""TRANSPOSED (style 'arms', Luiz 25/11: 12-arm factorial): one ROW per arm, each cell = the seeds in order
	(s1|s2|...) then that arm's own mean over its finished seeds (μ; fails = Σ)."""
	per_seed = [seed_values(arms, s, log) for s in seeds]
	return [[lab] + [arm_summary([ps[a] for ps in per_seed], k) for k in columns] for a, (lab, _) in enumerate(arms)]


def header(labels, style, pairs=()):
	h = ["arm" if style == "arms" else "seed"] + [f"{k} {UNIT[k]}" for k in COLUMNS]  # arm order printed ONCE in the legend line (Luiz 20/11: width)
	if pairs:
		h += [f"Δ{labels[x]}−{labels[y]} err/steady/pos" for x, y in pairs]
	elif style == "pair":
		h += [f"Δ{labels[-1]}−{labels[0]} err", "steady", "pos"]
	return h


def level_vals(raws: list, eps: int) -> list:
	"""stable % .. fails of the compact tables: the seeds' level attitude; '?' when a seed's was not flown (never a partial mean)."""
	at = lambda k: [r[RAW_I[k]] if len(r) > RAW_I[k] else None for r in raws]  # noqa: E731
	mean = lambda k: "?" if None in at(k) else "%.3f" % statistics.mean(at(k))  # noqa: E731
	pos, fails = "%.3f" % statistics.mean(r[RAW_I["pos"]] for r in raws), None if None in at("fails") else sum(at("fails"))
	share = ["?", "?"] if fails is None else ["%.2f" % stable_pct(fails, eps, 2), "%.2f" % att_fail_pct(fails, eps)]
	return share + [mean("err"), mean("tilt"), mean("heading"), pos, "?" if fails is None else "%d/%d" % (fails, eps)]


def single_vals(d) -> list:
	"""One single-score row (reference / rival) in SUMMARY_KEYS order: the attitude block, the LITERATURE block, then the blank size /
	cost block (cells, KB, params, min)."""
	return level_vals([raw_of(d)], d["episodes"]) + [succ_pct(d.get("track_fail"), d["episodes"]), track_fail_pct(d.get("track_fail"), d["episodes"]),
		opt(d.get("pos_succ"), "%.3f")] + [""] * SIZE_COLS


def single_row(label, d, ncols):
	"""One controller scored once on the experiment (reference / rival) in the --wide EXP_COLUMNS layout: plain values
	(att-fail .. tilt; the summary's stable % and succ % are not wide columns), fails with its denominator."""
	if d is None:
		return [label, "pending"] + ["–"] * (ncols - 2)
	vals = ["%.2f" % att_fail_pct(d["fails"], d["episodes"]), "%.3f" % d["err"], "%.3f" % d["steady"], "%.3f" % d["pos"],
		"%d/%d" % (d["fails"], d["episodes"]), track_fail_pct(d.get("track_fail"), d["episodes"]), opt(d.get("pos_succ"), "%.3f"),
		opt(d.get("tilt_succ"), "%.3f")]
	return [label] + vals + [""] * (ncols - 1 - len(vals))


def single_summary(label, d):
	if d is None:
		return [label, "–", "pending"] + ["–"] * (len(SUMMARY_KEYS) - 1)
	return [label, "1"] + single_vals(d)


def ref_summaries(by_k):
	"""The ONE MPCOF reference row on top (CTRL-148): the tuned row B88 (pi when scored), else the untuned row (perfect
	sensing)."""
	if by_k.get(TUNED_REF_ROW[0]) is not None or by_k.get(TUNED_REF_ROW[0] + ALTI) is not None:
		d, sfx = classical(by_k, TUNED_REF_ROW[0])
		return [single_summary(TUNED_LABEL + sfx, d)]
	d, sfx = classical(by_k, REF_ROW[0])
	return [single_summary(REF_ROW[1].replace(" (ref)", "") + sfx, d)]


def rival_summaries(by_k):
	"""est-fed / PID / LQI, one row each (pi when scored, see classical)."""
	out = []
	for k, lab in RIVAL_ROWS:
		d, sfx = classical(by_k, k)
		out.append(single_summary(lab + sfx, d))
	return out


def summary_cells(cells, seed_eps: int = UNITS_EPS, full_kb: bool = False):
	"""One arm's compact summary: n, then the mean of each metric over its finished seeds (seed_eps episodes each).
	full_kb: KB = the memory with addresses and wiring (full_memory.py) instead of the cells alone."""
	done = [c for c in cells if "raw" in c]
	fly = sum(1 for c in cells if c.get("state") == "f")
	n = "%d%s" % (len(done), "+f" if fly else "")
	if not done:
		return [n] + ["–"] * len(SUMMARY_KEYS)
	raw = lambda i: [c["raw"][i] if len(c["raw"]) > i else None for c in done]  # noqa: E731
	tb = lambda j: [c["tb"][j] for c in done if c.get("tb") and c["tb"][j] is not None]  # noqa: E731
	tf = raw(5)
	eps = seed_eps * len(done)
	lost = None if None in tf else sum(tf)
	return [n] + level_vals([c["raw"] for c in done], eps) + [
		succ_pct(lost, eps), track_fail_pct(lost, eps), opt(pooled_succ([c["raw"] for c in done], 8), "%.3f"),
		mean_or_dash([x / 1e6 for x in tb(0)], "%.3f"), mean_full_kb(done) if full_kb else mean_or_dash([kb_of_cells(x) for x in tb(0)], "%.0f"), "–",
		mean_min([c["tb"][1] if c.get("tb") else None for c in done])]


def focus_arms(arms, per_arm, focus):
	"""Arms in the current read: --focus labels, else the base + every arm flying or with the most finished seeds."""
	if focus:
		return [i for i, (lab, _) in enumerate(arms) if lab in focus or lab.split(" (")[0] in focus]   # full or short label
	done = [sum(1 for c in cells if "raw" in c) for cells in per_arm]
	top = max(done) if done else 0
	pick = {i for i, cells in enumerate(per_arm) if done[i] == top or any(c.get("state") == "f" for c in cells)}
	return sorted(pick | {0})


def per_seed_rows(arms, per_arm, idx, seeds):
	rows = []
	for i in idx:
		cells = per_arm[i]
		for key, lab, fmt in SEED_KEYS:
			at = lambda c: c["raw"][RAW_I[key]] if len(c["raw"]) > RAW_I[key] else None  # noqa: E731
			vals = [("?" if at(c) is None else fmt % at(c)) if "raw" in c else c.get("state", "–") for c in cells]
			done = [at(c) for c in cells if "raw" in c and at(c) is not None]
			if key in ("fails", "track_fail"):
				tot = "Σ%d" % sum(done)
			elif key == "pos_succ":
				tot = opt(pooled_succ([c["raw"] for c in cells if "raw" in c], RAW_I[key]), "μ" + fmt)
			else:
				tot = mean_or_dash(done, "μ" + fmt)
			rows.append([arms[i][0] if key == SEED_KEYS[0][0] else "", lab] + vals + [tot if done else "–"])
	return rows
