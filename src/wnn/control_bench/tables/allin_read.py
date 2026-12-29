"""The all-in experiment read (THE standard controller table): compact SUMMARY + PER SEED, or the wide arms x seeds
box (moved from scripts/ctrl_seed_table.py main_experiment, CTRL-124)."""
from pathlib import Path

from wnn.control_bench.tables.constants import (ALTI_LEGEND, DEFAULT_ARMS, EXP_COLUMNS, EXP_HEAD, EXPERIMENTS, LEGACY_ARM, LEVEL_NOTE, LIT_COMPACT_NOTE, LIT_NOTE,
	MLP_ARMS, OURS_NOTE, POS_ARMS, POS_MLP_ARMS, REF_ROW, RIVAL_ROWS, SEED_KEYS, SIZE_COLS, SUMMARY_BLOCKS, SUMMARY_HEAD, SUMMARY_KEYS, UNIT)
from wnn.control_bench.tables.experiment_cache import experiment_header, experiment_label, load_experiment
from wnn.control_bench.tables.formatting import parse_seeds
from wnn.control_bench.tables.full_memory import winner_bytes
from wnn.control_bench.tables.mlp_size import mlp_size_cells, mlp_train_minutes
from wnn.control_bench.tables import fair_rows
from wnn.control_bench.tables.report import Report
from wnn.control_bench.tables.run_index import finished_minutes, load_cells, lookup, parse_log
from wnn.control_bench.tables.seed_rows import (build_rows_arms, focus_arms, mlp_cell, mlp_rows, per_seed_rows,
	ref_summaries, rival_summaries, seed_values, single_row, summary_cells)
from wnn.control_bench.tables.table_block import TableBlock
from wnn.control_bench.tables.table_options import TableOptions
from wnn.control_bench.tables.teacher_free_rows import teacher_free_summaries
from wnn.control_bench.tables.teacher_free_source import R3_TEST, TeacherFreeSource

SUMMARY_TITLE = ("SUMMARY — mean over each arm's finished seeds (n; +f = one flying); fails = total / episodes; LITERATURE succ "
	"means pooled over the seeds' successful episodes; cells, min = tie-breakers; cells = stored cells (BINARY: TRUE; QUAD: all but WEAK_TRUE, "
	"the unwritten value); KB = WNN cells x 2 bits, addresses not included, "
	"MLP params x 4 B (fp32), DWC its whole circuit (truth tables, wiring, thresholds, action table); params = MLP parameter count; min = wall training minutes")
FULL_KB_TITLE = SUMMARY_TITLE.replace("KB = WNN cells x 2 bits, addresses not included, ", "KB = WNN full memory with addresses and wiring, plain layout, ")
PER_SEED_TITLE = "PER SEED — arms in the current read (--focus to change); f = flying, p = score pending, – = not flown"


def mlp_summaries(mlp_arms, seeds, by_k, minutes: dict) -> list:
	"""One summary row per MLP arm with a scored seed (CTRL-141, Luiz 08/12: an unscored rival MLP row is hidden until it
	is scored); its size / cost block is the MLP's own (params, KB, training minutes; CTRL-145 ruling 12/12)."""
	rows = []
	for arm, lab in mlp_arms:
		ids = ["mlp%s_s%d" % (arm, s) for s in seeds]
		scored = [k for k in ids if by_k.get(k) is not None]
		if scored:
			r = [lab] + summary_cells([mlp_cell(by_k.get(k)) for k in ids])
			rows.append(r[:-SIZE_COLS] + mlp_size_cells(scored, minutes))
	return rows


def summary_table(o: TableOptions, arms, seeds, per_arm, by_k, horizon) -> TableBlock:
	h = ["arm", "n"] + [SUMMARY_HEAD[k] for k in SUMMARY_KEYS]
	rows = ref_summaries(by_k)
	nref = len(rows)
	if o.full_kb:
		per_arm = [[{**c, "full_bytes": winner_bytes(c["tag"])} if "tag" in c else c for c in cells] for cells in per_arm]
	rows += [[lab] + summary_cells(per_arm[i], full_kb=o.full_kb) for i, (lab, _) in enumerate(arms)]
	source = TeacherFreeSource(o.split)
	free = teacher_free_summaries(seeds, o.pos_sensor, horizon, source, o.full_kb, finished_minutes(Path(o.log).read_text(errors="replace").splitlines()))
	rows += free + (fair_rows.hold_rows(by_k, horizon) if o.split == R3_TEST else rival_summaries(by_k))
	# the CTRL-84/97 MLPs were trained and scored on the truth; under a position sensor the rows are the CTRL-108 MLPs
	# trained under that sensor (paired with a sensor-trained base)
	mlp_arms = POS_MLP_ARMS if o.pos_sensor else MLP_ARMS
	rows += mlp_summaries(mlp_arms, seeds, by_k, mlp_train_minutes(o.log))
	groups = tuple((b[0], SUMMARY_KEYS.index(b[1])) for b in SUMMARY_BLOCKS)
	return TableBlock(style="plain", header=tuple(h), rows=tuple(rows), title=FULL_KB_TITLE if o.full_kb else SUMMARY_TITLE, caption=(LEVEL_NOTE, LIT_COMPACT_NOTE, ALTI_LEGEND) + ((source.hold_note,) if free else ()),
		seps=tuple(dict.fromkeys((nref, nref + len(arms), nref + len(arms) + len(free)))), groups=groups, lead=2)


def per_seed_table(o: TableOptions, arms, seeds, per_arm) -> TableBlock:
	idx = focus_arms(arms, per_arm, set(o.focus.split(",")) if o.focus else None)
	shown = [s for s in seeds if any("raw" in per_arm[i][seeds.index(s)] or per_arm[i][seeds.index(s)].get("state") == "f" for i in idx)]
	cols = [seeds.index(s) for s in shown]
	prow = per_seed_rows(arms, [[per_arm[i][c] for c in cols] for i in range(len(arms))], idx, shown)
	h = ["arm", "metric"] + ["s%d" % s for s in shown] + ["μ / Σ"]
	return TableBlock(style="plain", header=tuple(h), rows=tuple(prow), title=PER_SEED_TITLE,
		seps=tuple(range(len(SEED_KEYS), len(prow), len(SEED_KEYS))))


def compact(o: TableOptions, arms, seeds, log, by_k, horizon, report: Report) -> Report:
	per_seed = [seed_values(arms, s, log) for s in seeds]
	per_arm = [[ps[i] for ps in per_seed] for i in range(len(arms))]
	report.text(experiment_header(o.experiment, horizon, o.pos_sensor, o.split))
	report.table(summary_table(o, arms, seeds, per_arm, by_k, horizon))
	if o.split:
		return report   # VAL has no paired WNN arm to list per seed; r3-test feeds the one table, which has no per-seed part
	report.text("")
	report.table(per_seed_table(o, arms, seeds, per_arm))
	return report


def wide(o: TableOptions, arms, seeds, log, by_k, horizon, report: Report) -> Report:
	h = ["arm"] + [EXP_HEAD[k] if k in EXP_HEAD else f"{k} {UNIT[k]}" for k in EXP_COLUMNS]
	rows = build_rows_arms(arms, seeds, log, EXP_COLUMNS)
	refs = [single_row(REF_ROW[1], by_k.get(REF_ROW[0]), len(h))]
	tail = [single_row(lab, by_k.get(k), len(h)) for k, lab in RIVAL_ROWS] + mlp_rows(seeds, by_k)
	report.text(experiment_header(o.experiment, horizon))
	title = ("seeds: " + " | ".join("s%d" % x for x in seeds) + "   (WNN cells list the seeds in this order, then the arm's own"
		" mean μ / total Σ with its denominator; fails /3500 per seed; reference and rival rows = one score each;"
		" (tb) = tie-breakers only, from runs.log: cells = stored cells of the published winner, min = wall minutes)")
	legend = ("f = flying (START logged, no END yet) · v = voided (stopped, .out moved to ctrl48/void) · p = END logged, %s score pending (python -m "
		"wnn.control_bench.scoring.allin after-end <tag>) · – = not flown" % experiment_label(o.experiment, horizon))
	report.table(TableBlock(style="box", header=tuple(h), rows=tuple(rows), title=title, refs=tuple(refs), tail=tuple(tail),
		notes=(OURS_NOTE, LIT_NOTE, legend)))
	return report


def build_allin(o: TableOptions) -> Report:
	report = Report("all-in")
	default = [] if TeacherFreeSource(o.split).is_val else list(POS_ARMS) if o.pos_sensor else list(DEFAULT_ARMS) + ([LEGACY_ARM] if o.legacy_l2b else [])
	arms = [tuple(x.split("=", 1)) for x in o.arm] if o.arm else default
	ends, starts, minutes = parse_log(Path(o.log).read_text(errors="replace").splitlines())
	seeds = parse_seeds(o.seeds or ("1-5" if o.pos_sensor else "1-10"))  # CTRL-99 (was 1-5, CTRL-98: l2bnmi / l2bnmp / l2bnmpi to n=5 (Luiz 29/11)
	horizon = o.horizon if o.horizon is not None else EXPERIMENTS[o.experiment]["horizon"]
	by_tag, by_k = load_experiment(o.experiment, horizon, o.pos_sensor, report)
	if o.pos_sensor:  # the '<arm> perfect' rows: WNN tags of the standard cache (rivals / row B stay the sensor's)
		by_tag = {**load_experiment(o.experiment, horizon, "", report)[0], **by_tag}
	shown = {lookup(p, s, ends, starts)[0] for _, p in arms for s in seeds} - {None}
	log = (ends, starts, minutes, load_cells(shown), by_tag)
	if not o.wide:
		return compact(o, arms, seeds, log, by_k, horizon, report)
	if o.pos_sensor:
		raise SystemExit("--pos-sensor: compact view only (no --wide)")
	return wide(o, arms, seeds, log, by_k, horizon, report)
