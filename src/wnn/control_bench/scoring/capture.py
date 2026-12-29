"""The scorer-call capture family (WNN-7: gathered from ctrl83/score_cell.py, ctrl93/long_score.py, ctrl101/track.py).

Every TEST scorer flies the production evaluator unchanged and CAPTURES its one Rust call by replacing the
wnn.control._accel attribute for the duration (always restored in a finally). The variants differ only in which
measurement-only sinks the flown call carries. One file on purpose: the classes are tightly-coupled helpers of one
mechanism (CLAUDE.md's one-class-per-file exception).

  Capture      record the call; on a floored cell, first reduce it to the cell's accepted episodes
  RecordCall   record the call, fly nothing (the caller discards the row)
  LitCapture   + the CTRL-114 literature sinks (fail_out, lit_out) on the flown call
  FailCall     LitCapture under the name the long scorer's rival path used (CTRL-110 track-fail + CTRL-114)
  OneCall      the WNN long-scorer call: + the per-episode sink, the axis split and both literature sinks
  SinkCall     + the per-episode tracking sink (track_out)
  TraceCall    SinkCall + the ABI-79 per-step trace of selected episodes (CTRL-116 #0 gain/phase probe)
"""
import inspect

from wnn.control_bench.scoring import stress_cells as C
from wnn.control_bench.scoring.gates import bound

N_MET = 20          # the scorer row's metric count (the per-episode sink follows it)
RIVAL_ROW = 10      # score_classical_baseline's value count
SENT = 1.0e6        # diverged-episode sentinel (deg) in the WNN episode-tail sink


class Capture:
	"""Wrap one wnn.control._accel scorer; keep every call. On a floored cell (stress_cells.floor_of) the call is first
	reduced to the cell's accepted episodes (stress_cells.floor_args, role 'wnn' | 'rival'): the RECORDED call is the one
	flown, and self.kept holds the accepted-of-the-first-100 count per call."""
	def __init__(self, name, cell=None, role=None):
		import wnn.control._accel as A
		self.A, self.name, self.real, self.calls = A, name, getattr(A, name), []
		self.floor, self.role, self.kept = (C.floor_of(cell) if cell else None), role, []
		self.episodes = C.episodes_of(cell) if cell else C.N_EPISODES
		self.extra = C.scorer_kwargs(cell) if cell else {}
		self.fl, self.lit = [], []
		setattr(A, name, self)

	def __call__(self, *aa, **kk):
		aa, kk = self._prepared(aa, kk)
		self.calls.append((aa, kk))
		return self.real(*aa, **kk)

	def tapped(self, *aa, **kk):
		"""CTRL-114: the same call with the literature sinks armed (fail_out + lit_out, measurement only)."""
		self.fl, self.lit = [], []
		return self.real(*aa, **{**kk, "fail_out": self.fl, "lit_out": self.lit})

	def restore(self):
		setattr(self.A, self.name, self.real)

	def _prepared(self, aa, kk):
		"""The call as the cell flies it: its own kwargs added (CTRL-219; none on every other cell), then the T/W floor's selection."""
		kk = {**kk, **self.extra}
		return (aa, kk) if self.floor is None else self._select(aa, kk)

	def _select(self, aa, kk):
		names = list(inspect.signature(self.real).parameters)
		out, kept = C.floor_args(bound(self.real, aa, kk), self.role, self.floor, self.episodes)
		self.kept.append(kept)
		return tuple(out[names[i]] for i in range(len(aa))), {k: out[k] for k in kk}


class RecordCall(Capture):
	"""Capture that flies NOTHING (CTRL-175): it records the (floored) call and hands the evaluator zero rows of the scorer's
	shape, which the caller must discard. For callers that only want the call to re-issue it (crossflow/stack_call.py):
	flying it there cost one full single-thread scoring per TEST unit."""
	def __call__(self, *aa, **kk):
		aa, kk = self._prepared(aa, kk)
		self.calls.append((aa, kk))
		if self.role == "rival":
			return (0.0,) * RIVAL_ROW
		return [[0.0] * N_MET for _ in bound(self.real, aa, kk)["controllers"]]


class LitCapture(Capture):
	"""Capture whose flown call carries the CTRL-114 literature sinks (the recorded call stays the plain one)."""
	def __call__(self, *aa, **kk):
		aa, kk = self._prepared(aa, kk)
		self.calls.append((aa, kk))
		return self.tapped(*aa, **kk)


class FailCall(LitCapture):
	"""LitCapture for the RIVAL scorer: the CTRL-110 track-fail + CTRL-114 literature sinks on the flown call
	(measurement only: the 10-value row is unchanged, pinned in cargo ctrl110_track_fail_tests / ctrl114_lit_tests)."""


class OneCall(Capture):
	"""The ONE WNN scorer call also carries the per-episode sink + axis split + literature sinks (all measurement-only,
	pinned in Rust: the 20 metrics are unchanged). The evaluator gets the standard 20-metric row; the full row and the
	axis split are kept. Halves the WNN cost vs score + re-issue."""
	def __call__(self, *aa, **kk):
		aa, kk = self._prepared(aa, kk)
		self.calls.append((aa, kk))
		self.ax, self.fl, self.lit = [], [], []
		self.rows = self.real(*aa, **{**kk, "axis_out": self.ax, "episode_errs": True, "tail_diverged_err_deg": SENT,
		                              "fail_out": self.fl, "lit_out": self.lit})
		return [list(r[:N_MET]) for r in self.rows]


# The WNN scorers (CTRL-173: either device; the same sinks, the same bytes since controller ABI 115).
WNN_SCORERS = ("score_controllers_cpu", "score_controllers_metal")


class SinkCall:
	"""Capture plus the per-episode tracking sink of the ONE scorer call (the tracking.SINK-float per-episode track_out). On the WNN
	scorer the flown call also carries the ABI-59 per-episode err export (episode_errs, a diverged episode = SENT;
	measurement only, pinned in Rust — the 20 metrics are unchanged): self.ep_errs = per controller, each episode's
	whole-episode mean attitude err (deg), the quantity the track's OURS trk-stbl % compares with bar(T) (11/12). The
	evaluator gets the standard 20-metric rows."""
	def __init__(self, name, cell, role):
		self.cap = Capture(name, cell, role)
		self.cap.A.__dict__[name] = self
		self.sink, self.ep_errs = [], []

	def __call__(self, *aa, **kk):
		aa, kk = self.cap._prepared(aa, kk)
		self.cap.calls.append((aa, kk))
		if self._wnn() and kk.get("episode_errs"):
			raise RuntimeError("SinkCall: the evaluator armed its own episode-tail export; the track call cannot carry both")
		self.sink = []
		return self._rows(self.cap.real(*aa, **{**kk, **self.sinks()}))

	def _wnn(self) -> bool:
		return self.cap.name in WNN_SCORERS

	def sinks(self) -> dict:
		"""The measurement-only kwargs the flown call carries on top of the recorded one."""
		if not self._wnn():
			return {"track_out": self.sink}
		return {"track_out": self.sink, "episode_errs": True, "tail_diverged_err_deg": SENT}

	def _rows(self, out):
		"""WNN: keep each row's per-episode err tail, hand the evaluator the standard N_MET metrics."""
		if not self._wnn():
			return out
		self.ep_errs = [list(r[N_MET + 1:N_MET + 1 + int(r[N_MET])]) for r in out]
		return [list(r[:N_MET]) for r in out]

	def restore(self):
		self.cap.restore()


class TraceCall(SinkCall):
	"""SinkCall + the ABI-79 per-physical-step trace (track_trace_out / track_trace_eps) of up to 32 listed
	episodes of the ONE WNN scorer call (measurement only: the sink and the score are the untraced call's, pinned in
	cargo ctrl101_track_trace_tests). Row layout = ram_controller.TRACK_TRACE_ROW (controller/track_trace.rs)."""
	def __init__(self, name, cell, role, eps):
		super().__init__(name, cell, role)
		self.eps, self.rows = [int(e) for e in eps], []

	def sinks(self) -> dict:
		self.rows = []
		return {**super().sinks(), "track_trace_out": self.rows, "track_trace_eps": list(self.eps)}
