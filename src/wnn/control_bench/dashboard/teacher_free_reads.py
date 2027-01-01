"""The TEST numbers of the teacher-free (R3) flows (CTRL-214). Their launchers score each run on TEST after its END, into
<logs>/ctrlNNN/data/test, so runs.log never carries a number: this reads those files.
  flow_report   the flow's own arms, their parent and MPCOF tuned in the one controller table's layout and cells
                (tables/one_table.py, so a page can not disagree with it), then one row per run
  run_metrics   one run's duration, peak memory and hold numbers for the page's Runs table
CTRL-217 (Luiz 29/12/2026): an arm, a parent or a run is shown WITHOUT the random hover thrust error where that read exists, else with it, and then its label says so. A row is one
condition, never a mean over both.
The ordinary day (CTRL-219): an arm of day_constants.DAY_ROWS or DAY_DROPPED has only reads of that day, in files of their own; its page takes the day table's rows, reference and notes, in the page's own columns.
Every number is TEST. The gate numbers an older END line carries are VAL tuning numbers: they never leave this module."""
import re
from functools import cached_property

from wnn.control_bench.dashboard.run_history import RunAttempt, TagHistory
from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.tables import day_table, one_table
from wnn.control_bench.tables.constants import (ONE_NOTES, ONE_REFERENCE, ONE_THRUST_NOTE, R3_TEST_PERIODS, R3_TEST_RUNS, SUMMARY_KEYS, TEACHER_FREE_ARMS)
from wnn.control_bench.tables.day_constants import DAY_DROPPED, DAY_DROPPED_NOTE, DAY_NOTES, DAY_ROWS, DAY_TITLE
from wnn.control_bench.tables.day_row import R3, DayRow
from wnn.control_bench.tables.formatting import floor_to, stable_pct
from wnn.control_bench.tables.report import Report
from wnn.control_bench.tables.run_index import finished_minutes
from wnn.control_bench.tables.seed_rows import summary_cells
from wnn.control_bench.tables.table_block import TableBlock
from wnn.control_bench.tables.teacher_free_rows import seed_cell
from wnn.control_bench.tables.teacher_free_source import R3_NO_ERROR, R3_TEST, TeacherFreeSource
from wnn.control_bench.tables.track_read import teacher_free_seed_cells
from wnn.control_bench.tables.yaml_renderer import report_doc
from wnn.io import research_yaml as ry

FIRST_STORY = "ctrl170"      # its reads carry the bare run tag; a later story's name the memory read ('_15k')
# What each arm changed one thing against (docs/ctrl170_prereg.md); "" = its parent has no TEST read. An arm that is not here was
# started from the base (section 41.1); a spec's own [parent] arm wins over both.
R3_BASE = "ctrl196r3bn"
R3_PARENTS = {"ctrl187r3bp": "", "ctrl187r3qp": "", "ctrl190r3bt": "ctrl187r3bp", "ctrl190r3qt": "ctrl187r3qp", "ctrl191r3ba": "ctrl187r3bp",
	"ctrl191r3qa": "ctrl187r3qp", "ctrl194r3bh": "ctrl187r3bp", "ctrl194r3qh": "ctrl187r3qp", R3_BASE: "ctrl187r3bp",
	"ctrl196r3bnh": R3_BASE, "ctrl198r3bf": "ctrl190r3bt", "ctrl200r3bfn": "ctrl198r3bf"}
DAY = "day"                  # the split of the ordinary day's reads
DAY_ARMS = {r.run.removesuffix("_s{s}_15k"): r for r in (*DAY_ROWS, *DAY_DROPPED) if r.kind == R3}
DAY_BASE = "ctrl219r3bd"
DAY_PARENTS = {DAY_BASE: "", "ctrl223r3bfqd": "ctrl216r3bfd", "ctrl224r3bfqgd": "ctrl223r3bfqd", "ctrl225r3bfqcd": "ctrl223r3bfqd", "ctrl226r3bfqwd": "ctrl223r3bfqd", "ctrl227r3bfqld": "ctrl223r3bfqd", "ctrl231r3bfqmd": "ctrl227r3bfqld", "ctrl232r3bfqlhd": "ctrl227r3bfqld", "ctrl233r3bfqltd": "ctrl227r3bfqld"}     # an arm that is not here was started from DAY_BASE
DAY_REFERENCE = DAY_ROWS[0].label
DAY_PAGE_NOTES = tuple(n.replace(" tilt stable % is the same rule on the tilt alone, without the heading.", "") for n in (*DAY_NOTES, DAY_DROPPED_NOTE))   # the page has no such column
LABELS = {**dict(TEACHER_FREE_ARMS), **{run: f"{name} {story}" for run, name, story in R3_TEST_RUNS}, **{arm: r.label for arm, r in DAY_ARMS.items()}}
END_NOTE = ("TEST read after training: 35 drones x 100 flights of 10 s; stable %, err and fails against level flight at the end of the hold, "
	"pos over every flight; maxrss = the run's peak memory")
FIRST = ""                   # CTRL-170's own reads: with the error
WITH_ERROR = ", with thrust error"
NO_ERROR_NOTE = "No row carries a random hover thrust error."
ERROR_NOTE = ("A row marked 'with thrust error' flew the TEST with a random hover thrust error of up to 10 %, which the classical rows do not carry: "
	"it, or the arm it is compared with, has no read without the error yet. The other rows flew without the error.")
NOT_YET = "Not scored on TEST yet: each run is read on TEST after its END."
NO_ROW = "This arm has no row in the controller table; each run's own TEST read is below."
NEVER = "These runs were not scored on TEST, so they have no row in the controller table."
RUN_HOLD = ("succ", "stable", "err", "tilt", "heading", "pos")                       # keys of the hold read's summary
RUN_HOLD_HEAD = ("succ %", "stable %", "err °", "tilt °", "heading °", "pos m")
RUN_FIG8 = ("succ %", "RMSE3 m", "MEDxyz m", "RMSExy m", "tilt vs path °", "heading °")          # columns of the figure-8 read
RUN_FIG8_HEAD = ("succ %", "RMSExyz m", "MEDxyz m", "RMSExy m", "tilt vs path °", "heading °")
RUN_LEAD = ("run", "TEST read", "thrust error", "training", "peak GB")
RUNS_TITLE = "PER RUN: each seed's own TEST read (35 drones x 100 flights); training = START to END; peak GB = most memory it held"
PEAK = re.compile(r"(\d+)\s+peak memory footprint")
VAL_GATE = re.compile(r"^(END \S+ rc=0 \[.*?\]) .*\(a\) sf_return .*$")
OUT_TAIL_BYTES = 8192


def without_val(text: str) -> str:
	"""A runs.log line as the page shows it: an END's gate numbers were read on VAL, so they are cut."""
	m = VAL_GATE.match(text)
	return re.sub(r"\[VAL only(?:, )?", "[", m.group(1)) if m else text


def peak_gb(run: RunAttempt, out) -> "float | None":
	"""The run's peak memory: its END line's, else (older drivers) the time report at the end of its .out."""
	m = PEAK.search(run.end_line)
	if m is None and out.exists():
		with out.open("rb") as f:
			f.seek(max(0, out.stat().st_size - OUT_TAIL_BYTES))
			m = PEAK.search(f.read().decode(errors="replace"))
	return int(m.group(1)) / 1e9 if m else None


def newest_read(h: TagHistory, paths: BenchPaths) -> float:
	"""When a TEST read of one of the flow's arms was last written (epoch s, 0 = none): any seed, for the arm's row pools them all."""
	folders = lambda a: (paths.logs / a[:7] / "data" / "test", paths.r3_no_thrust_error)  # noqa: E731
	files = [p for a in {r.arm for r in h.runs} for d in folders(a) for p in d.glob(f"**/{a}_s*.yaml*")]
	return max((p.stat().st_mtime for p in files), default=0.0)


class TeacherFreeReads:
	"""One importer pass over the teacher-free TEST reads; the one table is built at most once."""

	def __init__(self, paths: BenchPaths):
		self.paths = paths

	@cached_property
	def minutes(self) -> dict:
		return finished_minutes(self.paths.runs_log.read_text(errors="replace").splitlines()) if self.paths.runs_log.exists() else {}

	@cached_property
	def rows(self) -> dict:
		"""split -> {label -> the one table's row, the R3 arms it hides included}, filled as the splits are asked for."""
		return {}

	def rows_of(self, split: str) -> dict:
		if split not in self.rows:
			self.rows[split] = {r[0]: r for r in one_table.join(*(day_table.read_both((*DAY_ROWS, *DAY_DROPPED)) if split == DAY else one_table.read_both(split)))}
		return self.rows[split]

	def split_of(self, arm: str, first: str = R3_NO_ERROR) -> "str | None":
		"""Which read the arm's row comes from, `first` where it exists; None while no seed of it is read in full."""
		splits = () if arm not in LABELS else (DAY,) if arm in DAY_ARMS else (FIRST,) if arm.startswith(FIRST_STORY) else (first, R3_NO_ERROR, R3_TEST)
		return next((s for s in splits if self.rows_of(s).get(LABELS[arm], ("", "0"))[1] != "0"), None)

	def row(self, arm: str, first: str = R3_NO_ERROR) -> "tuple | None":
		"""The arm's row of the one table, its label with the condition when that is not the one table's."""
		split = self.split_of(arm, first)
		if split is None:
			return None
		label, *cells = self.rows_of(split)[LABELS[arm]]
		return (label if split in (R3_NO_ERROR, DAY) else label + WITH_ERROR, *cells)

	def hold(self, tag: str) -> "dict | None":
		"""One run's hold read as a seed cell; None = not scored."""
		source, name = self.file_of(tag)
		return seed_cell(source, name, False, self.minutes)

	def file_of(self, tag: str) -> tuple:
		"""(source, file stem) of the TEST read a run's row shows: the one without the thrust error once all its four tasks are read."""
		if tag.startswith(FIRST_STORY):
			return TeacherFreeSource(FIRST), tag
		if day_row(tag):
			return day_row(tag), f"{tag}_15k"
		name, source = f"{tag}_15k", TeacherFreeSource(R3_NO_ERROR)
		return (source if source.is_read(name) else TeacherFreeSource(R3_TEST)), name

	def fig8(self, tag: str) -> list:
		"""Per period, one run's figure-8 read as {column: cell}; None where it was not flown."""
		source, name = self.file_of(tag)
		files = [source.track_file(name, t) if day_row(tag) else source.track_file(name, "all", t) for t in R3_TEST_PERIODS]
		return [teacher_free_seed_cells(p) if ry.exists(p) else None for p in files]

	def run_metrics(self, run: RunAttempt, out) -> dict:
		"""The END numbers of a run row, by the names the page's Runs table reads."""
		cost = {"wall_min": self.minutes.get(run.tag), "maxrss_gb": peak_gb(run, out)}
		return {k: v for k, v in {**cost, **self._hold_metrics(run)}.items() if v is not None}

	def _hold_metrics(self, run: RunAttempt) -> dict:
		"""Percentages floored to the page's one decimal: one failed flight never prints 100."""
		cell = self.hold(run.tag) if run.rc == 0 and not run.void else None
		if cell is None:
			return {}
		_, _, pos, _, _, lost, _, _, _, fails, err, tilt, heading = cell["raw"]
		eps = TeacherFreeSource(R3_TEST).seed_episodes
		return {"end_note": self.end_note([run]), "pos": pos, "err": err, "tilt": tilt, "heading": heading, "stable_fail": fails, "n_eps": None if fails is None else eps,
			"stable": None if fails is None else stable_pct(fails, eps, 1), "succ": None if lost is None else floor_to(100.0 * (1 - lost / eps), 1)}

	def thrust_error(self, tag: str) -> str:
		"""The run's cell in the thrust error column; the ordinary day has its own thrust ranges."""
		return DAY if day_row(tag) else "no" if self.file_of(tag)[0].split == R3_NO_ERROR else "yes"

	def end_note(self, runs: list) -> str:
		"""What the END numbers of these runs are, with the condition they were read in."""
		found = {self.thrust_error(r.tag) for r in runs if r.rc == 0 and not r.void and self.hold(r.tag)}
		said = {("no",): "without the random hover thrust error", ("yes",): "WITH the random hover thrust error of up to 10 %", (DAY,): "flown on the ordinary day (CTRL-219)"}
		return f"{END_NOTE}; " + said.get(tuple(found), "some runs with the random hover thrust error, some without: the table of the runs says which")

	def headline(self, arms: list, label_of) -> list:
		"""[{arm, n, stable, err, pos, succ}] of the flow's arms, the table's own cells (progress.headline's shape)."""
		at = {f: 1 + one_table.ONE_HOLD_COLS.index(c) for f, c in (("n", "n"), ("stable", "stable %"), ("err", "err °"), ("pos", "pos m"), ("succ", "succ %"))}
		rows = [(a["registry_arm"], self.row(a["registry_arm"])) for a in arms]
		return [{"arm": label_of(a) + (WITH_ERROR if r[0].endswith(WITH_ERROR) else ""), **{f: r[i] for f, i in at.items()}} for a, r in rows if r]

	def missing(self, h: TagHistory, arms: list, live: bool) -> str:
		"""Why the flow has no TEST numbers, in one sentence; '' when a run of it is scored."""
		if any(r.rc == 0 and not r.void and self.hold(r.tag) for r in h.runs):
			return ""
		return NOT_YET if live or any(a["registry_arm"] in LABELS for a in arms) else NEVER

	def run_report(self, run: RunAttempt) -> "dict | None":
		"""One scored run's own row, for the page of that run."""
		if run.rc != 0 or run.void or self.hold(run.tag) is None:
			return None
		report = Report("scoring")
		report.table(self._runs_table([run]))
		return report_doc(report)

	def flow_report(self, h: TagHistory, arms: list, spec_parent: str, live: bool) -> dict:
		"""The page's table document: the arms' table, then the runs; a plain sentence instead while nothing is scored."""
		report = Report("all-in")
		runs = [r for r in h.runs if not r.void]
		missing = self.missing(h, arms, live)
		rows = self._arm_rows([a["registry_arm"] for a in arms], spec_parent)
		if missing or not rows:
			report.text(missing or NO_ROW)
		if rows:   # also from the arm's seeds another lane flew
			title, notes = (DAY_TITLE, DAY_PAGE_NOTES) if rows[0][0] == DAY_REFERENCE else (ONE_NOTES[0], page_notes(rows))
			report.table(one_table.table_of(rows, title, notes, (1,)))
		if runs:
			report.table(self._runs_table(runs))
		return report_doc(report)

	def _arm_rows(self, arms: list, spec_parent: str) -> list:
		"""MPCOF tuned, each arm's parent in the arm's own condition where it was read so, the arms; [] when none of the arms has a row."""
		own = [r for r in map(self.row, arms) if r]
		if not own:
			return []
		parents = dict.fromkeys(self.row(p, self.split_of(a)) for a in arms if self.split_of(a) is not None for p in [parent_of(a, spec_parent)] if p and p not in arms)
		reference = self.rows_of(DAY)[DAY_REFERENCE] if any(a in DAY_ARMS for a in arms) else self.rows_of(R3_NO_ERROR)[ONE_REFERENCE]
		return [reference, *((f"{r[0]}, parent", *r[1:]) for r in parents if r), *own]

	def _runs_table(self, runs: list) -> TableBlock:
		return TableBlock(style="plain", header=RUN_LEAD + RUN_HOLD_HEAD + RUN_FIG8_HEAD, rows=tuple(self._run_line(r) for r in runs), title=RUNS_TITLE,
			lead=len(RUN_LEAD), groups=(("HOLD 10 s", 0), ("FIGURE-8, T = 15 s | 5.5 s | 3.5 s", len(RUN_HOLD))))

	def _run_line(self, run: RunAttempt) -> tuple:
		m = self.run_metrics(run, self.paths.logs / run.tag[:7] / f"{run.tag}.out")
		hold = self.hold(run.tag) if run.rc == 0 else None
		cost = ("%.1f h" % (m["wall_min"] / 60) if "wall_min" in m else "–", "%.1f" % m["maxrss_gb"] if "maxrss_gb" in m else "–")
		error = "–" if hold is None else self.thrust_error(run.tag)
		return (f"{run.arm} s{run.seed}", _read_state(run, hold, self.fig8(run.tag) if hold else []), error, *cost, *self._run_values(run, hold))

	def _run_values(self, run: RunAttempt, hold: "dict | None") -> tuple:
		if hold is None:
			return ("–",) * (len(RUN_HOLD) + len(RUN_FIG8))
		cells = dict(zip(SUMMARY_KEYS, summary_cells([hold])[1:]))
		fig8 = self.fig8(run.tag)
		return (*(cells[k] for k in RUN_HOLD), *(" | ".join("?" if t is None else t[c] for t in fig8) for c in RUN_FIG8))


def page_notes(rows: list) -> tuple:
	"""The one table's notes, its sentence on the thrust error replaced by what holds for these rows."""
	mixed = any(WITH_ERROR in r[0] for r in rows)
	return tuple((ERROR_NOTE if mixed else NO_ERROR_NOTE) if n == ONE_THRUST_NOTE else n for n in ONE_NOTES[1:])


def day_row(tag: str) -> "DayRow | None":
	"""The ordinary day's row of this run's arm; None = an arm of the old conditions."""
	return DAY_ARMS.get(tag.rsplit("_s", 1)[0])


def parent_of(arm: str, spec_parent: str) -> str:
	if arm in DAY_ARMS:   # only an arm of the same day
		return spec_parent if spec_parent in DAY_ARMS else DAY_PARENTS.get(arm, DAY_BASE)
	return spec_parent or ("" if arm.startswith(FIRST_STORY) or arm not in LABELS else R3_PARENTS.get(arm, R3_BASE))


def _read_state(run: RunAttempt, hold: "dict | None", fig8: list) -> str:
	if hold is not None:
		return "done" if None not in fig8 else "hold only"
	return "not scored" if run.rc == 0 else "no: run failed" if run.rc is not None else "no END yet"
