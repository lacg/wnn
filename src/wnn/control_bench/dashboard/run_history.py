"""What runs.log says about each controller experiment (one log tag = one flow, CTRL-124 P1 / D6): its lines, its run
attempts (START [TAG what] ... END rc=.. metrics) and its story. RunAttempt and TagHistory are the tightly-coupled
records of ONE parse (CLAUDE.md one-class-per-file exception).

A run tag's END belongs to its latest START; a run tag started twice (voided, then re-flown) is two attempts. A line
belongs to a log tag when its first word is the tag ('C116Q armed', 'C116Q TRACK ...') or when it names one of the
tag's run tags (START / END / VOID / RECALC lines).
"""
import re
from dataclasses import dataclass, field

LINE = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ) (.*)$")
START = re.compile(r"^START (\S+) \[(\S+) (.*)\] \((?:[^)]*?, )?ABI (\d+), seed (\d+)")
END = re.compile(r"^END (\S+) rc=(-?\d+)")
STORY = re.compile(r"\b(CTRL-\d+[a-z]?)\b")
ARMED_DIR = re.compile(r"\(pid \d+, ctrl(\d+)[/.]")
END_FIELDS = {   # name -> (regex, value groups): the END line fields, each optional (older lines lack some)
	"maxrss_gb": r"maxrss=([\d.]+)GB", "wall_min": r"wall=([\d.]+) min", "end_note": r"\[([^\]]*)\]",
	"genome": r"genome=(\S+)", "stable": r" stable=([\d.]+)±([\d.]+)%", "err": r" err=([\d.]+)±([\d.]+)°",
	"steady": r" steady=([\d.]+)±([\d.]+)°", "alt": r" alt=([\d.]+)±([\d.]+)m", "pos": r" pos=([\d.]+)±([\d.]+)m",
	"pos_hold": r" pos_hold=([\d.]+)±([\d.]+)m", "dz_hold": r" dz_hold=([\d.]+)±([\d.]+)m",
	"stable_fail": r"stable_fail=(\d+)/(\d+)",
}


@dataclass
class RunAttempt:
	tag: str                      # the run tag (C-S2-..._full_s3)
	log_tag: str
	what: str                     # the hypothesis printed on START
	abi: int
	base_seed: int
	started: str                  # UTC timestamp
	attempt: int = 1
	ended: str = ""
	rc: int = None
	metrics: dict = field(default_factory=dict)
	end_line: str = ""

	@property
	def seed(self) -> int:
		m = re.search(r"_s(\d+)$", self.tag)
		return int(m.group(1)) if m else 0

	@property
	def arm(self) -> str:
		"""The registry arm: the tag segment after '_gt_' (else after the ABI token) before '_full_s<N>'."""
		m = re.search(r"_gt_(.+)_full_s\d+$", self.tag) or re.search(r"_a\d+_(.+)_full_s\d+$", self.tag)
		return m.group(1) if m else self.tag


@dataclass
class TagHistory:
	log_tag: str
	lines: list = field(default_factory=list)       # [(ts, text)] in file order
	runs: list = field(default_factory=list)        # [RunAttempt] in START order

	@property
	def story(self) -> str:
		"""The story of the tag's 'armed' line: its driver dir ('ctrl94/queue_v73.sh' -> CTRL-94, the story that owns the
		queue), else the first CTRL-<n> it names, else ''."""
		armed = [t for _, t in self.lines if re.match(rf"^{re.escape(self.log_tag)}:? armed", t)]
		for text in armed:
			m = ARMED_DIR.search(text)
			if m:
				return "CTRL-" + m.group(1)
		m = next((STORY.search(t) for t in armed if STORY.search(t)), None)
		return m.group(1) if m else ""

	def stopped(self) -> bool:
		"""The chain ended stopped / aborted: its LAST lifecycle line (DONE / STOPPED / ABORT) is a STOPPED or ABORT
		(a chain aborted at preflight, then re-armed and DONE, is not stopped)."""
		rx = re.compile(rf"^{re.escape(self.log_tag)}:? (STOPPED|ABORT|DONE)")
		events = [m.group(1) for _, t in self.lines for m in [rx.match(t)] if m]
		return bool(events) and events[-1] != "DONE"


def end_metrics(text: str) -> dict:
	"""The END line's fields as numbers (sd as <name>_sd; stable_fail + n_eps); absent fields are left out."""
	out = {}
	for name, rx in END_FIELDS.items():
		m = re.search(rx, text)
		if not m:
			continue
		if name in ("end_note", "genome"):
			out[name] = m.group(1)
		elif name == "stable_fail":
			out["stable_fail"], out["n_eps"] = int(m.group(1)), int(m.group(2))
		else:
			out[name] = float(m.group(1))
			if m.lastindex > 1:
				out[name + "_sd"] = float(m.group(2))
	return out


def _start(ts: str, text: str, by_tag: dict, runs_of: dict, history: dict, first: str):
	m = START.match(text)
	if not m:
		return None
	if not history and m.group(2) != first:
		return None
	h = history.setdefault(m.group(2), TagHistory(m.group(2)))
	n = sum(1 for r in h.runs if r.tag == m.group(1)) + 1
	run = RunAttempt(tag=m.group(1), log_tag=m.group(2), what=m.group(3), abi=int(m.group(4)), base_seed=int(m.group(5)),
		started=ts, attempt=n)
	h.runs.append(run)
	runs_of[m.group(1)] = run
	by_tag[m.group(1)] = h
	return h


def _end(ts: str, text: str, runs_of: dict):
	m = END.match(text)
	run = runs_of.get(m.group(1)) if m else None
	if run is not None:
		run.ended, run.rc, run.metrics, run.end_line = ts, int(m.group(2)), end_metrics(text), text
	return run


def _owner(text: str, by_tag: dict, history: dict):
	"""The tag history a non-START line belongs to: its first word, else a run tag it names."""
	word = text.split(" ", 1)[0].rstrip(":")
	if word in history:
		return history[word]
	for tok in re.findall(r"C-S2-\S+?_full_s\d+", text):
		if tok in by_tag:
			return by_tag[tok]
	return None


def parse_history(lines, first: str = "Q94") -> dict:
	"""{log tag: TagHistory} for every tag with a bracketed START from `first` on (D6: Q94..), in first-START order.
	A tag's own lines before its first START (the 'armed' line) are kept."""
	history, by_tag, runs_of, pending = {}, {}, {}, []
	for raw in lines:
		m = LINE.match(raw.rstrip("\n"))
		if not m:
			continue
		ts, text = m.groups()
		h = _start(ts, text, by_tag, runs_of, history, first) if text.startswith("START ") else None
		if h is None and text.startswith("END "):
			run = _end(ts, text, runs_of)
			h = by_tag.get(run.tag) if run else None
		h = h or _owner(text, by_tag, history)
		if h is None:
			pending.append((ts, text))
			continue
		first_line = not h.lines
		if pending:
			h.lines.extend(p for p in pending if p[1].split(" ", 1)[0].rstrip(":") == h.log_tag)
			pending = [p for p in pending if p[1].split(" ", 1)[0].rstrip(":") != h.log_tag]
		if first_line and len(history) == 1:
			pending = []   # lines before the first tag's history (older chains reusing a tag, e.g. the 26/11 N5Q) stay out
		h.lines.append((ts, text))
	return history
