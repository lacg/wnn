"""CTRL-218: the nominal hover command in every flight and no input for it; every other input, cut, wire and draw stays; off is the parent."""
import dataclasses as dc
import math
import sys

import numpy as np
import pytest

from wnn.control_bench.teacher_free import nominal_hover as N
from wnn.control_bench.teacher_free import run_setup as S
from wnn.control_bench.teacher_free import rw_train as R
from wnn.control_bench.teacher_free import val_gate as V
from wnn.control_bench.teacher_free.heading_reward_config import HeadingRewardConfig
from wnn.io import research_yaml as ry

BASE = ["--arm", "r3b", "--seed", "1", "--iterations", "5000"]
HEAD = BASE + ["--heading-weight", "3"]
NOMINAL = ["--hover-command", "nominal"]
LEVELS, WIRES = 64, 24   # neurons per bank, address bits per neuron


def setup(hover_command, finer_cuts="none"):
	return S.setup("r3b", 1, log=lambda *_: None, hold=False, finer_cuts=finer_cuts, hover_command=hover_command)


@pytest.fixture(scope="module")
def pair():
	return setup("varied"), setup("nominal")


def rows(run):
	from wnn.control.feature_layout import feature_names
	b = run.spec.bits_per_feature
	return {n: run.thresholds[i * b:(i + 1) * b] for i, n in enumerate(feature_names(run.spec))}


def named_wires(run):
	names, b = list(rows(run)), run.spec.bits_per_feature
	return [[(names[w // b], w % b) for w in wires] for wires in run.genome.output_sampled]


def flown(run, jitter):
	"""The run's own untrained controller on two training flights whose hover command varies by `jitter`: input -> its value at every step."""
	import ram_controller as rc
	from wnn.control.evaluator import _feature_controller, reference_packed_config
	packed = reference_packed_config(dc.replace(run.ec0, collective_cmd_jitter=jitter))
	return dict(zip(rows(run), rc.sample_self_flown_features(_feature_controller(run.spec), packed, 2, 7), strict=True))


def test_the_input_goes_and_every_other_cut_stays(pair):
	old, new = map(rows, pair)
	assert set(old) - set(new) == {N.ROW} and all(new[n] == old[n] for n in new) and list(new) == [n for n in old if n != N.ROW]


def test_only_the_wires_of_the_input_move_and_each_to_its_own_axis(pair):
	from wnn.control.feature_layout import BANK_FAMILIES, FAMILY
	old, new = map(named_wires, pair)
	assert (len(new), len(new[0])) == (4 * LEVELS, WIRES) and all(len(set(w)) == WIRES for w in new)
	moved = [(n, b) for n, (x, y) in enumerate(zip(old, new, strict=True)) for a, b in zip(x, y, strict=True) if a != b]
	assert len(moved) == sum(a[0] == N.ROW for x in old for a in x) > 0
	assert all(FAMILY[b[0]] & BANK_FAMILIES[n // LEVELS] for n, b in moved)
	assert not any(b[0] in (N.ROW, "tgt_r", "tgt_p", "tgt_y") for w in new for b in w)


def test_nothing_else_of_the_run_moves(pair):
	run, own = pair
	assert {f.name for f in dc.fields(run.spec) if getattr(run.spec, f.name) != getattr(own.spec, f.name)} == {"obs_collective_cmd"}
	assert dc.replace(own.ec0, collective_cmd_jitter=run.ec0.collective_cmd_jitter) == run.ec0
	assert (own.seeds, own.tag, [list(rows(own))[i] for i in own.constant]) == (run.seeds, run.tag, [list(rows(run))[i] for i in run.constant])


def test_every_flight_assumes_the_nominal_hover_command_and_the_flights_stay_the_parents(pair):
	"""The path is drawn after the error: with the error off it must still be the parent's; at exactly 0 it would be another one."""
	run, own = pair
	af = run.ec0.airframe
	varied, steady, zero = (flown(run, j) for j in (run.ec0.collective_cmd_jitter, own.ec0.collective_cmd_jitter, 0.0))
	assert len(set(varied[N.ROW])) == 2 and len(set(steady[N.ROW])) == 1
	assert steady[N.ROW][0] == zero[N.ROW][0] == pytest.approx(math.sqrt(af.mass * af.gravity / (4 * af.k_thrust)), rel=1e-6)
	assert any(varied["ar_x"]) and list(steady["ar_x"]) == list(varied["ar_x"]) and list(zero["ar_x"]) != list(varied["ar_x"])


def test_without_the_input_the_controller_reads_the_same_values_as_with_it(pair):
	run, own = pair
	a, b = flown(run, own.ec0.collective_cmd_jitter), flown(own, own.ec0.collective_cmd_jitter)
	assert all(list(a[n]) == list(b[n]) for n in b)


@pytest.mark.parametrize("cuts", ("position_height", "tilt_heading"))
def test_finer_cuts_on_top_differ_from_the_nominal_run_only_by_their_own_wires(pair, cuts):
	own, fine = pair[1], setup("nominal", cuts)
	old, new, parent = rows(own), rows(fine), rows(pair[0])
	assert N.ROW not in new and set(new) - set(old) == set(rows(setup("varied", cuts))) - set(parent)
	assert all(b[0] not in old for x, y in zip(named_wires(own), named_wires(fine), strict=True) for a, b in zip(x, y, strict=True) if a != b)


def test_the_option_reaches_the_config_and_the_artifact(tmp_path):
	with pytest.raises(SystemExit):
		R.config_of(R.parse(BASE + NOMINAL))
	own, nominal = (R.config_of(R.parse(HEAD + x)) for x in ([], NOMINAL))
	assert dc.replace(nominal, hover_command="varied") == own
	assert "nominal hover command" in R.rule_tag(nominal) and "hover command" not in R.rule_tag(own)
	with pytest.raises(ValueError):
		HeadingRewardConfig.for_arm("r3b", heading_weight=3.0, hover_command="zero")
	for i, (config, want) in enumerate((({}, "varied"), (dc.asdict(nominal), "nominal"))):
		p = tmp_path / f"{i}.npz"
		np.savez(p, meta=ry.dumps(dict(config=config)))
		assert S.inputs_of(str(p))["hover_command"] == want


def test_val_gate_hands_it_to_the_trainer(monkeypatch):
	seen = []
	monkeypatch.setattr(R, "train", lambda o, log=None: seen.append(o) or (_ for _ in ()).throw(KeyboardInterrupt))
	monkeypatch.setattr(sys, "argv", ["val_gate", "--arm", "r3b", "--seed", "1", "--out-dir", "/nonexistent"] + HEAD[6:] + NOMINAL)
	with pytest.raises(KeyboardInterrupt):
		V.main()
	assert seen[0].hover_command == "nominal"
