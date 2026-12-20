"""CTRL-162: the batched stage-select reads.

  S1  --select-screen: default off; 'full'; the dropped 'full:M' and any bad value refuse; provenance ',screen=full'
  S2  flag OFF (with and without --select-hold gate): no screen call, the per-genome row export never armed,
      the pick and the reads exactly the pre-flag ones
  S3  --select-screen full: the pool = top-K union + the rest of the last stage; every member rides ONE batched
      VAL tracking read per unit; NO full per-candidate re-read (19/12); headline = argmin R on the screen values
  S4  + --select-hold gate: the gate runs first over the whole pool on the batched hold read; only survivors
      are screened (a vetoed member flies no tracking read); the pick = A2's (--select-hold-pool full) pick and
      its VAL row (scored) is A2's full-read row
  S5  an arch-only pool member flies ONE full read first (its cells, no rivals, shared fit) and is never screened;
      it is the only full read of the run
  S6  evaluator._sink_rows_by_genome splits one Metal call's per-episode rows (column 0 = in-call index) back
      to the score_genomes batch index

Run:  PYTHONPATH=src/wnn:src:tests python -m pytest -q tests/controller_ctrl162_select_screen.py
"""

from __future__ import annotations

from types import SimpleNamespace as ns

import pytest

from controller_ctrl151_hold_select import R, VAL, _Calc, _dc_ec, _metrics  # noqa: F401  (CTRL-151 fixtures)

ERR6 = {f"g{i}": 1.0 + 0.01 * i for i in range(6)}                  # fit: g0 < g1 < ... < g5
WOB6 = {"g0": 2.0, "g1": 1.5, "g2": 0.9, "g3": 0.2, "g4": 0.3, "g5": 1.0}


class _Ev:
	"""ControllerEvaluator stand-in for the batched reads: a hold read (wobble export armed) or a screen read."""
	log: list = []

	def __init__(self, spec, num_eval_episodes, seed, episode_config, thresholds, rg_config, max_train_workers,
	             num_eval_folds):
		self.seed, self.ec = seed, episode_config
		self.tilt_wobble_by_genome = None
		self.episode_rows_by_genome = None
		self.score_mid_window = False

	def score_genomes(self, genomes):
		kind = "hold" if self.tilt_wobble_by_genome is not None else "screen"
		_Ev.log.append((kind, self.seed, [g.name for g in genomes]))
		for i, g in enumerate(genomes):
			if kind == "hold":
				self.tilt_wobble_by_genome[i] = [R(WOB6[g.name])] * 4
		return [_metrics(ERR6[g.name]) for g in genomes]


@pytest.fixture
def pool6(monkeypatch):
	from wnn.control import phased_ga as P
	full = []

	def fake_val(args, ec, spec, genome, final_population, vs, train, stage_label="", episode_sink=None,
	             wobble_sink=None, threshold_ec=None, with_rivals=True, thresholds=None):
		assert vs in VAL and wobble_sink is None
		full.append((genome.name, vs, with_rivals, thresholds))
		if genome.cells is None:
			genome.cells = object()
		return _metrics(ERR6[genome.name])

	monkeypatch.setattr(P, "_holdout_report", fake_val)
	monkeypatch.setattr(P, "checked_val_unit_seeds", lambda args, seeds: list(VAL))
	monkeypatch.setattr(P, "_stage_select_calculator", lambda args: _Calc())
	monkeypatch.setattr(P, "_maybe_holdout", lambda *a, **k: _metrics(9.0))
	monkeypatch.setattr(P, "ControllerEvaluator", _Ev)
	monkeypatch.setattr(P, "_test_thresholds", lambda *a, **k: "THR")
	monkeypatch.setattr(P, "_rg_config", lambda *a, **k: None)
	monkeypatch.setattr(P, "mid_armed_from_args", lambda args: False)
	from wnn.control.track_config import TrackConfig
	ec = _dc_ec(TrackConfig(eval_period_s=5.5))

	def run(hold="off", pool=None, screen="off", arch_only=()):
		full.clear()
		_Ev.log = []
		pop = [ns(name=f"g{i}", cells=None if f"g{i}" in arch_only else object()) for i in range(6)]
		entries = [("NEURONS", ns(tag="N"), ns(final_population=pop, best_genome=pop[0]))]
		args = ns(select_hold=hold, select_tail="off", stage_select_dedupe="off", track_val_T=None, stage_select_top_k=2,
		          test_episodes=4, eval_episodes=4, train_workers=1, num_eval_folds=5, select_screen=screen)
		if pool is not None:
			args.select_hold_pool = pool
		h = P._select_headline_stage(args, ec, ns(val=500, train=7), entries, {"NEURONS": _metrics(1.0)})
		return h, list(full), list(_Ev.log)
	return run


def _names(log, kind):
	return [names for k, _vs, names in log if k == kind]


# ---------------------------------------------------------------- S1
def test_flag_parse_validate_token():
	from wnn.control import phased_ga as P
	from wnn.control.select_screen import screen_token, select_screen_mode, validate_select_screen
	ap = P.build_arg_parser()
	assert ap.parse_args([]).select_screen == "off"
	assert select_screen_mode(ns(select_screen="off")) == "off"
	assert select_screen_mode(ns(select_screen="full")) == "full"
	for bad in ("full:3", "full:1", "full:0", "full:x", "topk", "full:-2"):
		with pytest.raises(SystemExit):
			validate_select_screen(ns(select_screen=bad))
	assert screen_token(ns(select_screen="off")) == "" and screen_token(ns(select_screen="full")) == ",screen=full"


# ---------------------------------------------------------------- S2
def test_flag_off_reads_unchanged(pool6):
	h, full, log = pool6()
	assert h.key == "NEURONS#0" and not log
	assert sorted({f[0] for f in full}) == ["g0", "g1"] and all(f[2] and f[3] is None for f in full)
	h, full, log = pool6("gate", "full")           # A2: no screen read, the per-candidate full reads (rivals on)
	assert h.key == "NEURONS#2" and not _names(log, "screen") and all(f[2] and f[3] is None for f in full)


# ---------------------------------------------------------------- S3
def test_screen_ranks_the_whole_pool_no_full_reread(pool6):
	h, full, log = pool6(screen="full")
	assert _names(log, "screen") == [[f"g{i}" for i in range(6)]] * len(VAL)     # ONE call per unit, all six
	assert not _names(log, "hold") and not full                                  # no per-candidate full read
	assert h.key == "NEURONS#0" and h.population[0] is h.genome


# ---------------------------------------------------------------- S4
def _headline_row(out: str) -> str:
	"""The stage-table HEADLINE row, the screen tag stripped (its VAL values, fit and R)."""
	return next(l for l in out.splitlines() if l.endswith("<- HEADLINE")).replace(" [screen]", "")


def test_screen_with_gate_is_a2s_pick(pool6, capsys):
	h_a2, _f, _l = pool6("gate", "full")
	row_a2 = _headline_row(capsys.readouterr().out)
	h, full, log = pool6("gate", screen="full")
	assert _headline_row(capsys.readouterr().out) == row_a2                     # the same published VAL row
	assert _names(log, "hold") == [[f"g{i}" for i in range(6)]] * len(VAL)      # the gate over the whole pool
	assert _names(log, "screen") == [["g2", "g3", "g4"]] * len(VAL)             # survivors only (median 0.95)
	assert not full                                                             # no full re-read
	assert h.key == h_a2.key == "NEURONS#2"
	assert h.genome.name == h_a2.genome.name


# ---------------------------------------------------------------- S5
def test_arch_only_member_full_read_first_never_screened(pool6):
	h, full, log = pool6(screen="full", arch_only=("g4",))
	assert all("g4" not in names for names in _names(log, "screen"))
	assert [f[0] for f in full] == ["g4"] * len(VAL)                            # the only full read: g4's stamp
	assert all(not f[2] and f[3] == "THR" for f in full)                        # no rivals, the shared fit
	assert h.key == "NEURONS#0"


# ---------------------------------------------------------------- S6
def test_evaluator_splits_rows_by_batch_index():
	from wnn.control.evaluator import ControllerEvaluator
	ev = ControllerEvaluator.__new__(ControllerEvaluator)
	ev.episode_rows_by_genome = {}
	a, b, c = object(), object(), object()
	ev._wob_genome_index = {id(a): 0, id(b): 1, id(c): 2}
	ev._sink_rows_by_genome([c, a], [[0, 0, 9.0], [1, 0, 8.0], [0, 1, 7.0]])    # one shape group: genomes 2, 0
	assert ev.episode_rows_by_genome == {2: [[0, 0, 9.0], [0, 1, 7.0]], 0: [[1, 0, 8.0]]}
