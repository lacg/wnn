"""CTRL-172: one TEST unit's run record (score.py fly_cell) as per-episode arrays — measurement reads only.

Record fields used (score.py fly_unit; layouts in the Rust sources):
  episode_scores  per episode [episode, mean_err rad, steady rad, pos m, hold_pos m, stable 0/1, diverged 0/1, rows]
                  (trace_score.rs TraceEpisodeScore::flat behind the episode index) -> err °, steady °, pos m (all eps)
  fail_flat       [lost, episodes] of the unit (track_fail.rs: > 1 m from the setpoint / reference at any step, or the
                  sim diverged) -> the hold LIT succ % = 100 · (1 − lost / episodes) (prereg §4)
  lit_flat        [n_succ, Σ tilt all, Σ tilt succ, Σ pos succ] -> pos m (succ) = Σ pos succ / n_succ
  track_sinks     figure-8 only, ref_table TRACK_SINK = 8 floats per episode [Σe3², Σexy², Σexy, max e3, crashed,
                  crash step, n_w, Σe3] -> per-episode success = not crashed AND n_w > 0 (tracking.summarize_sink, the
                  standard success_pct), RMSE xy (summarize_sink)
  fail_episodes   per episode [lost 0/1, 1] (FlightStackBatch.fail_per_world deltas, ABI 110) -> the per-episode
                  hold LIT success (§5.2 subset). A record written before the field existed knows the hold success per
                  UNIT only: a per-episode subset of such a hold read is refused (MissingEpisodeField), never
                  approximated
  foreign_tw      per episode, the T/W on Crazyflow's plant (controller-independent) -> the §5.2 subset mask
  crash           per episode crash class (crash_classes.py) -> P3
  alt_steady      per episode signed tail altitude error (m, NaN = the tail was not reached)
Episodes are in record order (one batch = the worlds in episode order); the episode column is checked consecutive.
"""
import numpy as np

from wnn.control.tracking import SINK
from wnn.control_bench.crossflow.missing_episode_field import MissingEpisodeField

KEPT = ("fail_episodes", "lit_flat")   # the record fields read after __init__


class UnitRead:
	def __init__(self, rec: dict, kind: str):
		self.rec, self.kind = {k: rec[k] for k in KEPT if k in rec}, kind   # the rest is parsed below or never read
		self.unit, self.controller, self.cell = int(rec["unit"]), str(rec["controller"]), str(rec["cell"])
		self.scores = np.asarray(rec["episode_scores"], dtype=np.float64).reshape(-1, 8)
		self.n = self.scores.shape[0]
		self.lost_unit, self.eps_unit = int(rec["fail_flat"][0]), int(rec["fail_flat"][1])
		self.sinks = np.asarray(rec.get("track_sinks") or [], dtype=np.float64).reshape(-1, SINK) if kind == "fig8" else None
		self.tw = np.asarray(rec["foreign_tw"], dtype=np.float64)
		self.crash = list(rec["crash"])
		self.alt = np.asarray(rec["alt_steady"], dtype=np.float64)
		self._check()

	def _check(self):
		ep = self.scores[:, 0].astype(int)
		if not (ep == np.arange(self.n)).all():
			raise ValueError(f"{self.who()}: episode column is not 0..{self.n - 1}")
		if self.eps_unit != self.n or len(self.tw) != self.n or len(self.crash) != self.n:
			raise ValueError(f"{self.who()}: fail_flat / foreign_tw / crash lengths disagree with {self.n} episodes")
		if self.sinks is not None and (self.sinks.shape[0] != self.n or int((self.sinks[:, 4] != 0).sum()) != self.lost_unit):
			raise ValueError(f"{self.who()}: the sinks' crashed flags disagree with fail_flat lost {self.lost_unit}")
		lost = self.ep_lost()
		if lost is not None and (len(lost) != self.n or int(lost.sum()) != self.lost_unit):
			raise ValueError(f"{self.who()}: fail_episodes disagrees with fail_flat")

	def ep_lost(self):
		"""Per-episode lost flags from fail_episodes (None when the record predates the field)."""
		fe = self.rec.get("fail_episodes")
		if fe is None:
			return None
		fe = np.asarray(fe, dtype=np.float64).reshape(-1, 2)
		if not (fe[:, 1] == 1.0).all():
			raise ValueError(f"{self.who()}: fail_episodes rows must each count one episode")
		return fe[:, 0] != 0.0

	def who(self) -> str:
		return f"{self.cell} {self.controller} u{self.unit}"

	def success(self):
		"""Per-episode success (bool array), or None when the record cannot say (a hold record without ep_lost)."""
		if self.kind == "fig8":
			return (self.sinks[:, 4] == 0.0) & (self.sinks[:, 6] > 0)
		lost = self.ep_lost()
		return None if lost is None else ~lost

	def succ_count(self, mask=None) -> tuple:
		"""(successes, episodes) over the unit, or over the episodes where mask is True."""
		s = self.success()
		if mask is None:
			return (int(s.sum()) if s is not None else self.eps_unit - self.lost_unit), self.n
		if s is None:
			raise MissingEpisodeField(f"{self.who()}: per-episode hold success needs the record field fail_episodes")
		return int(s[mask].sum()), int(mask.sum())

	def err_deg(self):
		return np.degrees(self.scores[:, 1])

	def steady_deg(self):
		return np.degrees(self.scores[:, 2])

	def pos(self):
		return self.scores[:, 3]

	def att_fails(self) -> int:
		"""OURS att-fails: not stable (diverged or mean err > the stable bar), the standard 'fails' column."""
		return int((self.scores[:, 5] == 0.0).sum())

	def pos_succ_sums(self) -> tuple:
		"""(Σ pos over the successful episodes, n_succ) from lit_flat."""
		lit = self.rec["lit_flat"]
		return float(lit[3]), int(lit[0])

	def sink_flat(self) -> list:
		return [] if self.sinks is None else self.sinks.ravel().tolist()
