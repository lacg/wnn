"""CTRL-221: the running sum of the measured sideways position error as two more inputs; every other input, cut, wire and draw stays; off is the parent."""
import dataclasses as dc
import sys

import numpy as np
import pytest

from wnn.control import _accel as A
from wnn.control_bench.teacher_free import run_setup as S
from wnn.control_bench.teacher_free import rw_train as R
from wnn.control_bench.teacher_free import sideways_sum as SS
from wnn.control_bench.teacher_free import val_gate as V
from wnn.control_bench.teacher_free.heading_reward_config import HeadingRewardConfig
from wnn.io import research_yaml as ry

HEAD = ["--arm", "r3b", "--seed", "1", "--iterations", "5000", "--heading-weight", "3"]
SUM = ["--sideways-sum", "near"]
LEVELS, WIRES = 64, 24   # neurons per bank, address bits per neuron

pytestmark = pytest.mark.skipif(not getattr(A, "SIDEWAYS_SUM", False), reason="this wheel has no sideways sum")


def setup(sideways_sum, finer_cuts="none"):
	return S.setup("r3b", 1, log=lambda *_: None, hold=False, finer_cuts=finer_cuts, hover_command="nominal", sideways_sum=sideways_sum)


@pytest.fixture(scope="module")
def pair():
	return setup("none"), setup("near")


def rows(run):
	from wnn.control.feature_layout import feature_names
	b = run.spec.bits_per_feature
	return {n: run.thresholds[i * b:(i + 1) * b] for i, n in enumerate(feature_names(run.spec))}


def named_wires(run):
	names, b = list(rows(run)), run.spec.bits_per_feature
	return [[(names[w // b], w % b) for w in wires] for wires in run.genome.output_sampled]


def flown(run):
	"""The run's own untrained controller on two training flights: input -> its value at every step."""
	from wnn.control.evaluator import _feature_controller, reference_packed_config
	return dict(zip(rows(run), A.sample_self_flown_features(_feature_controller(run.spec), reference_packed_config(run.ec0), 2, 7), strict=True))


def test_two_rows_come_and_every_other_cut_stays(pair):
	old, new = map(rows, pair)
	assert set(new) - set(old) == set(SS.ROWS) and [n for n in new if n in old] == list(old) and all(new[n] == old[n] for n in old)
	inner, outer, bound = SS.SCALES["near"]
	for row in SS.ROWS:
		cuts = new[row]
		assert len(cuts) == 10 and cuts == sorted(cuts) and [-c for c in reversed(cuts)] == pytest.approx(cuts)
		assert cuts[5] == pytest.approx(inner) and cuts[-1] == pytest.approx(outer) and outer < bound


def test_a_wire_moves_only_to_a_new_row_and_only_inside_its_own_group(pair):
	"""World x is the pitch axis' and world y the roll axis' (feature_layout.FAMILY)."""
	from wnn.control.feature_layout import BANK_FAMILIES, FAMILY
	old, new = map(named_wires, pair)
	assert (len(new), len(new[0])) == (4 * LEVELS, WIRES) and all(len(set(w)) == WIRES for w in new)
	moved = [(n // LEVELS, a, b) for n, (x, y) in enumerate(zip(old, new, strict=True)) for a, b in zip(x, y, strict=True) if a != b]
	assert moved and all(b[0] in SS.ROWS for _, _, b in moved)
	assert all(bool(FAMILY[a[0]] & BANK_FAMILIES[k]) == bool(FAMILY[b[0]] & BANK_FAMILIES[k]) for k, a, b in moved)
	assert {k for k, _, b in moved if b[0] == "e_x_i"} >= {2} and {k for k, _, b in moved if b[0] == "e_y_i"} >= {1}


def test_nothing_else_of_the_run_moves(pair):
	run, own = pair
	assert {f.name for f in dc.fields(run.spec) if getattr(run.spec, f.name) != getattr(own.spec, f.name)} == {"obs_pos_err_xy_i"}
	assert (own.ec0, own.seeds, own.tag, own.argv) == (run.ec0, run.seeds, run.tag, run.argv)
	assert [list(rows(own))[i] for i in own.constant] == [list(rows(run))[i] for i in run.constant]
	assert setup("none").thresholds == run.thresholds and getattr(run.a, "obs_pos_err_xy_i", None) is None


def test_the_row_is_the_bounded_sum_of_the_measured_error_and_the_other_inputs_read_the_same(pair):
	a, b = map(flown, pair)
	assert all(list(a[n]) == list(b[n]) for n in a)
	bound, dt, steps = SS.SCALES["near"][2], float(pair[1].ec0.dt), len(b["e_x"]) // 2
	for flight in (slice(0, steps), slice(steps, None)):   # the second one starts at zero again
		s, e = (np.array([b[n] for n in names], float)[:, flight] for names in (SS.ROWS, ("e_x", "e_y")))
		added = np.isclose(np.diff(s), e[:, 1:] * dt, atol=1e-6)
		inside, still = (np.abs(s[:, 1:]) < bound), np.diff(s) == 0.0
		assert (added | still | ~inside).all() and np.abs(s).max() <= bound
		both = inside.all(0)
		assert added[:, both].any() and (still[0] == still[1])[both].all()   # the wait is the tilt limit's, so both axes wait together (when: ctrl221_sideways_sum_tests.rs)
		assert s[:, 0] == pytest.approx(e[:, 0] * dt, abs=1e-9)


@pytest.mark.parametrize("cuts", ("position", "tilt_heading"))
def test_finer_cuts_under_it_keep_their_rows(cuts):
	own, fine = setup("none", cuts), setup("near", cuts)
	old, new = rows(own), rows(fine)
	assert set(new) - set(old) == set(SS.ROWS) and all(new[n] == old[n] for n in old)


def test_the_option_reaches_the_config_and_the_artifact(tmp_path):
	with pytest.raises(SystemExit):
		R.config_of(R.parse(HEAD[:6] + SUM))
	own, summed = (R.config_of(R.parse(HEAD + x)) for x in ([], SUM))
	assert dc.replace(summed, sideways_sum="none") == own
	assert "running sum" in R.rule_tag(summed) and "running sum" not in R.rule_tag(own)
	with pytest.raises(ValueError):
		HeadingRewardConfig.for_arm("r3b", heading_weight=3.0, sideways_sum="xy")
	for i, (config, want) in enumerate((({}, "none"), (dc.asdict(summed), "near"))):
		p = tmp_path / f"{i}.npz"
		np.savez(p, meta=ry.dumps(dict(config=config)))
		assert S.inputs_of(str(p))["sideways_sum"] == want


def test_val_gate_hands_it_to_the_trainer(monkeypatch):
	seen = []
	monkeypatch.setattr(R, "train", lambda o, log=None: seen.append(o) or (_ for _ in ()).throw(KeyboardInterrupt))
	monkeypatch.setattr(sys, "argv", ["val_gate", "--arm", "r3b", "--seed", "1", "--out-dir", "/nonexistent"] + HEAD[6:] + SUM)
	with pytest.raises(KeyboardInterrupt):
		V.main()
	assert seen[0].sideways_sum == "near"
