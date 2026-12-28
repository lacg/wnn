"""The cached experiment scores the tables read (all-in caches + the CTRL-114 literature overlay) and the experiment
header line (moved verbatim from scripts/ctrl_seed_table.py, CTRL-124)."""
from pathlib import Path

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.tables.constants import CORE_FIELDS, ENDURANCE_H, EXPERIMENTS, LIT_FIELDS, REF_TAG
from wnn.control_bench.tables.formatting import with_level
from wnn.io import research_yaml as ry
from wnn.control_bench.tables.report import Report


def experiment_label(name: str, horizon: float, pos: str = None) -> str:
	e = EXPERIMENTS[name]
	lab = name if horizon == e["horizon"] else "%s + %g s" % (name, horizon)
	return lab + (" + pos sensor %s" % pos if pos else "")


def experiment_header(name, horizon, pos=None, split=""):
	e = EXPERIMENTS[name]
	role = {e["horizon"]: "THE standard", ENDURANCE_H: "ENDURANCE check, final winners only",
		120.0: "history: the 28/11 120 s caches"}.get(horizon, "variant")
	if pos:
		role += "; '<arm> mocap' rows + reference + rivals scored under the %s position sensor, '<arm> perfect' rows = the" \
			" same arm's perfect-sensing run from the standard cache, paired by seed" % pos
	if split == "val":
		return "experiment: %s, %g s, split VAL (R3's 20 VAL units × %d eps per seed, CF2.1; tuning, never reported); %s" % (
			experiment_label(name, horizon, pos), horizon, e["eps"], e["desc"])
	return "experiment: %s, %g s (%s), %d units × %d eps = %d eps per controller (TEST, CF2.1); %s" % (
		experiment_label(name, horizon, pos), horizon, role, e["units"], e["eps"], e["units"] * e["eps"], e["desc"])


def load_experiment(name: str, horizon: float, pos: str, report: Report):
	"""({run tag: summary}, {controller id: summary}) of the cached experiment scores at this horizon. pos (CTRL-100) =
	the 'all-in + pos sensor <pos>' caches (<k>__<cell>+pos-<pos>-<hash>__<H>s.yaml, stress_cells.pos_sensor_tag)."""
	cell = EXPERIMENTS[name]["cell"]
	paths = BenchPaths.from_env()
	by_tag, by_k = {}, {}
	glob = "*__%s+pos-%s-*__%gs.yaml" % (cell, pos, horizon) if pos else "*__%s__%gs.yaml" % (cell, horizon)
	# CTRL-152 F-check (13/12): a '+ref-<mode>' cache is another experiment, never mixed in (constants.REF_TAG).
	files = [p for p in ry.glob(paths.allin_data, glob) if REF_TAG not in p.name.split("__")[1]]
	hashes = {p.name.split("__")[1] for p in files}
	if len(hashes) > 1:
		raise SystemExit("ctrl_seed_table: %d different '%s' sensor caches %s (an edited preset?) — keep one" % (len(hashes), pos, sorted(hashes)))
	for p in files:
		d = with_level(lit_overlay(ry.load(p), paths.lit_data / p.name, report), p)
		by_k[d["controller"]] = d
		if d.get("tag"):
			by_tag[d["tag"]] = d
	return by_tag, by_k


def lit_overlay(d: dict, p: Path, report: Report) -> dict:
	"""CTRL-114: merge the literature columns of the re-scored cache p into d — only when every existing column of d is
	reproduced exactly (the re-score's own identity gate, re-checked here); a mismatch is printed and ignored."""
	if not ry.exists(p) or all(d.get(k) is not None for k in ("n_succ", "tilt_succ", "pos_succ")):
		return d
	r = ry.load(p)
	bad = [k for k in CORE_FIELDS if k in d and r.get(k) != d[k]]
	if bad:
		report.text("!! ctrl_seed_table: %s does not reproduce %s (%s) — literature columns NOT merged" % (p, d["controller"], bad))
		return d
	return {**d, **{k: r[k] for k in LIT_FIELDS if r.get(k) is not None}}
