"""What runs.log says about each controller experiment (one log tag = one flow, CTRL-124 P1 / D6): its lines, its run
attempts (START [TAG what] ... END rc=.. metrics) and its story. RunAttempt and TagHistory are the tightly-coupled
records of ONE parse (CLAUDE.md one-class-per-file exception).

A run tag's END belongs to its latest START; a run tag started twice (voided, then re-flown) is two attempts. A line
belongs to a log tag when its first word is the tag ('C116Q armed', 'C116Q TRACK ...') or when it names one of the
tag's run tags (START / END / VOID / RECALC lines).

A re-pick ('<log tag> RECALC-START <run tag> [..]' .. '<log tag> RECALC-END <run tag> rc=N: ..', phased_ga
--recalc-headline) is an attempt of its run tag like a START; it ends on the RECALC-END line the tables count as an END
(tables.constants RECALC_END_RE, ee50061a), or on any rc != 0. A '<log tag> VOID <arm> s1-s3 <why>' line voids the
attempts of those seeds started before it. The driver's --score-run lines (TRACK / ALLIN / PROBE / SAT <run tag> ..,
then SCORE-RUN-END <arm>:<seed>) are the scoring of the run tag's latest attempt.
"""
import re
from dataclasses import dataclass, field

from wnn.control_bench.dashboard.teacher_free_end import teacher_free_metrics
from wnn.control_bench.tables.constants import RECALC_END_RE

LINE = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ) (.*)$")
START = re.compile(r"^START (\S+) \[(\S+) (.*)\] \((?:[^)]*?, )?ABI (\d+)(?:, seed (\d+))?")   # teacher-free: no seed
END = re.compile(r"^END (\S+) rc=(-?\d+)")
RECALC = re.compile(r"^(\S+) RECALC-(START|END) (\S+) (?:\[(.*)\]|rc=(-?\d+))")
VOID = re.compile(r"^(\S+) VOID (\S+) s(\d+)(?:-s?(\d+))? (.*)$")
ABI = re.compile(r"\bABI (\d+)")
RECALC_NOTE = re.compile(r"report\((\d+) units\)")
SCORING = ("TRACK", "ALLIN", "PROBE", "SAT")
STORY = re.compile(r"\b(CTRL-\d+[a-z]?)\b")
ARMED_DIR = re.compile(r"\(pid \d+, ctrl(\d+)[/.]")
SD = r"(?:±([\d.]+))?"   # an END line carries mean±sd; a RECALC-END report carries the value alone
END_FIELDS = {   # name -> (regex, value groups): the END / RECALC-END fields, each optional (older lines lack some)
	"maxrss_gb": r"maxrss=([\d.]+)GB", "wall_min": r"wall=([\d.]+) min", "end_note": r"\[([^\]]*)\]",
	"genome": r"(?:genome|headline)=(\S+)", "stable": r" stable=([\d.]+)%s%%" % SD, "err": r" err=([\d.]+)%s°" % SD,
	"steady": r" steady=([\d.]+)%s°" % SD, "alt": r" alt=([\d.]+)%sm" % SD, "pos": r" pos=([\d.]+)%sm" % SD,
	"pos_hold": r" pos_hold=([\d.]+)%sm" % SD, "dz_hold": r" dz_hold=([\d.]+)%sm" % SD,
	"stable_fail": r"(?:stable_fail| fails)=(\d+)/(\d+)",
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
	kind: str = "run"             # 'run' (START) or 'recalc' (RECALC-START re-pick)
	void: str = ""                # the VOID line (after the log tag) that voided this attempt, else ''
	scoring: list = field(default_factory=list)    # [(ts, text)] the --score-run lines of this attempt

	@property
	def seed(self) -> int:
		m = re.search(r"_s(\d+)$", self.tag)
		return int(m.group(1)) if m else 0

	@property
	def arm(self) -> str:
		"""The registry arm: the tag segment after '_gt_' (else after the ABI token) before '_full_s<N>'; a teacher-free
		tag ('<registry arm>_s<N>', experiment.teacher_free_driver) drops its '_s<N>'."""
		m = re.search(r"_gt_(.+)_full_s\d+$", self.tag) or re.search(r"_a\d+_(.+)_full_s\d+$", self.tag)
		m = m or re.search(r"^(?!C-S2-)(.+)_s\d+$", self.tag)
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
		"""The chain ended stopped / aborted: its LAST lifecycle line is a STOPPED or ABORT. A later DONE, re-arm or
		re-pick (RECALC-START / RECALC-END) resumes it: a chain aborted at preflight, then re-armed and DONE, is not
		stopped, nor is one stopped by hand and then re-picked from its checkpoints (C121Q)."""
		rx = re.compile(rf"^{re.escape(self.log_tag)}:? (STOPPED|ABORT|DONE|armed|RECALC-START|RECALC-END)\b")
		events = [m.group(1) for _, t in self.lines for m in [rx.match(t)] if m]
		return bool(events) and events[-1] in ("STOPPED", "ABORT")


def end_metrics(text: str) -> dict:
	"""The END line's fields as numbers (sd as <name>_sd; stable_fail + n_eps), plus a teacher-free END's verdict and
	gated numbers (teacher_free_end); absent fields are left out."""
	out = teacher_free_metrics(text)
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
	run = RunAttempt(tag=m.group(1), log_tag=m.group(2), what=m.group(3), abi=int(m.group(4)), base_seed=int(m.group(5) or 0),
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


def _arm_is(run: RunAttempt, arm: str) -> bool:
	"""A driver line's arm (the spec id 'trpl2h5v' or the registry arm) names this attempt's registry arm."""
	return run.arm == arm or run.arm.endswith("_" + arm)


def _latest(h: TagHistory, tag: str):
	return next((r for r in reversed(h.runs) if r.tag == tag), None)


def _recalc_start(h: TagHistory, ts: str, m, by_tag: dict, runs_of: dict) -> None:
	"""A re-pick is one more attempt of its run tag (ABI from its bracket; base seed from the re-picked run)."""
	tag, what = m.group(3), m.group(4) or ""
	source = re.search(r"re-pick of (\S+)", what)
	src = runs_of.get(source.group(1)) if source else None
	abi = ABI.search(what)
	run = RunAttempt(tag=tag, log_tag=h.log_tag, what=what, abi=int(abi.group(1)) if abi else (src.abi if src else 0),
		base_seed=src.base_seed if src else 0, started=ts, attempt=sum(1 for r in h.runs if r.tag == tag) + 1, kind="recalc")
	h.runs.append(run)
	runs_of[tag], by_tag[tag] = run, h


def _recalc_end(ts: str, text: str, run, rc: int) -> None:
	"""rc=0 ends the re-pick only as the line the tables read as an END (RECALC_END_RE); any rc != 0 ends it failed."""
	if run is None or run.kind != "recalc" or (rc == 0 and not RECALC_END_RE.search(text)):
		return
	run.ended, run.rc, run.metrics, run.end_line = ts, rc, end_metrics(text), text
	units = RECALC_NOTE.search(text)
	run.metrics["end_note"] = "re-pick: the TEST read, report(%s units)" % units.group(1) if units else "re-pick"


def _recalc(h: TagHistory, ts: str, text: str, by_tag: dict, runs_of: dict) -> None:
	m = RECALC.match(text)
	if not m or m.group(1) != h.log_tag:
		return
	if m.group(2) == "START":
		_recalc_start(h, ts, m, by_tag, runs_of)
	elif m.group(5) is not None:
		_recalc_end(ts, text, runs_of.get(m.group(3)), int(m.group(5)))


def _void(h: TagHistory, ts: str, text: str) -> None:
	"""'<log tag> VOID <arm> s1-s3 <why>': every attempt of those seeds started before the line is void."""
	m = VOID.match(text)
	if not m or m.group(1) != h.log_tag:
		return
	lo = int(m.group(3))
	hi = int(m.group(4) or lo)
	for r in h.runs:
		if r.started <= ts and lo <= r.seed <= hi and _arm_is(r, m.group(2)):
			r.void = text.split(" ", 1)[1]


def _score(h: TagHistory, ts: str, text: str, word: str) -> None:
	"""A scoring line names its run tag; SCORE-RUN-END names '<arm>:<seed>'. Both go to the latest attempt."""
	if word == "SCORE-RUN-END":
		m = re.match(r"\S+ SCORE-RUN-END (\S+):(\d+)\b", text)
		run = next((r for r in reversed(h.runs) if m and r.seed == int(m.group(2)) and _arm_is(r, m.group(1))), None)
	else:
		tok = re.search(r"C-S2-\S+?_full_s\d+", text)
		run = _latest(h, tok.group(0)) if tok else None
	if run is not None:
		run.scoring.append((ts, text))


def _tag_event(h: TagHistory, ts: str, text: str, by_tag: dict, runs_of: dict) -> None:
	"""A '<log tag> RECALC-* / VOID / scoring' line acting on the tag's run attempts."""
	words = text.split(" ", 2)
	if len(words) < 2 or words[0].rstrip(":") != h.log_tag:
		return
	if words[1].startswith("RECALC-"):
		_recalc(h, ts, text, by_tag, runs_of)
	elif words[1] == "VOID":
		_void(h, ts, text)
	elif words[1] in SCORING or words[1] == "SCORE-RUN-END":
		_score(h, ts, text, words[1])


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
		_tag_event(h, ts, text, by_tag, runs_of)
	return history
