"""IDS-90 fixed-rule ensemble phase (Python orchestration over the Rust scorer), on fixtures.

- settings: every refusal; the 'ensemble' phase is the flow's only phase; params registered;
- the member list is honoured: exactly the listed flows (ordered by seed), the final best_f1
  of each flow's LAST completed phase, its genome from the checkpoint by hash;
- every member is trained ONCE; all 2^n - 1 subsets are scored (31 for 5 members);
- every 1-member subset reproduces that member's stored TEST row exactly (every decode mode,
  every field) and its VAL partition — the fidelity gate refuses a tampered row;
- threshold calibration uses VAL only: margin_val_cal's tau ignores the TEST labels and scores,
  moves with the VAL scores, and the mode is absent without a VAL partition;
- the phase writes one 'final' row per subset: genome_type 'ens_m<m>_<flows>' (never best_*),
  'ens-' hash, no cache scope, the marker, the subset's summed footprint (its size cost);
  the worker maps phase_type 'ensemble'.

Run: PYTHONPATH=src python -m pytest tests/test_ids_ensemble.py -q
"""

import json

import numpy as np
import pytest
from wnn.io import research_yaml as ry

ram_accelerator = pytest.importorskip("ram_accelerator")
if getattr(ram_accelerator, "ABI_VERSION", 0) < 29:
	pytest.skip("worker wheel predates score_multiclass_sets (ABI < 29)", allow_module_level=True)

from tests import ids_graft_fixtures as F  # noqa: E402
from wnn.ram.experiments.ensemble_member_loader import EnsembleMember, EnsembleMemberLoader  # noqa: E402
from wnn.ram.experiments.ensemble_phase import EnsemblePhase  # noqa: E402
from wnn.ram.experiments.ensemble_scorer import EnsembleScorer  # noqa: E402
from wnn.ram.experiments.ensemble_settings import EnsembleSettings  # noqa: E402

BASE = {"architecture_type": "ids", "ids_dataset": "unsw-nb15", "ids_split": "random_3way", "max_bits": 8}


@pytest.fixture(autouse=True)
def _oi(monkeypatch):
	monkeypatch.setenv("WNN_ORDER_INDEPENDENT_TRAIN", "1")


@pytest.fixture(scope="module")
def ds():
	return F.dataset()


@pytest.fixture(scope="module")
def evs(ds):
	return F.evaluators(ds)


# ------------------------------------------------------------------ settings + registry

def test_settings_resolve_and_refuse():
	assert EnsembleSettings.from_params(dict(BASE)) is None
	s = EnsembleSettings.from_params({**BASE, "ensemble_member_flows": [7675, 7677, 7679]})
	assert (s.member_flows, s.combine) == ((7675, 7677, 7679), "mean_score")
	for bad, match in (({"ensemble_combine": "mean_score"}, "need ensemble_member_flows"),
			({"ensemble_member_flows": []}, "non-empty list"),
			({"ensemble_member_flows": [1, 1]}, "duplicate"),
			({"ensemble_member_flows": ["7675"]}, "non-empty list"),
			({"ensemble_member_flows": [1, 2], "ensemble_combine": "vote"}, "ensemble_combine"),
			({"ensemble_member_flows": list(range(1, 10))}, "9 members > 8")):
		with pytest.raises(ValueError, match=match):
			EnsembleSettings.from_params({**BASE, **bad})


def test_check_phase_refusals():
	members = {**BASE, "ensemble_member_flows": [1, 2]}
	assert EnsembleSettings.check_phase(dict(BASE), ["grid_search", "ga_neurons"]) is None
	assert EnsembleSettings.check_phase(members, ["ensemble"]).member_flows == (1, 2)
	for params, phases, match in ((dict(BASE), ["ensemble"], "needs ensemble_member_flows"),
			(members, ["grid_search", "ensemble"], "ONLY the 'ensemble' phase"),
			({**members, "ids_graft_strata_map": "strata_v2wide"}, ["ensemble"], "carries no"),
			({**members, "ids_classification": "hierarchical"}, ["ensemble"], "flat classification"),
			({**members, "ids_streaming": True}, ["ensemble"], "in-memory")):
		with pytest.raises(ValueError, match=match):
			EnsembleSettings.check_phase(params, phases)


def test_params_are_registered():
	from wnn.ram.experiments.params import validate_flow_params
	params = {**BASE, "seed": 1, "ensemble_member_flows": [1, 2], "ensemble_combine": "mean_score"}
	assert validate_flow_params(params, log=lambda m: None) == []
	assert validate_flow_params({**params, "ensemble_size": 2}, log=lambda m: None) == ["ensemble_size"], "dropped"


# ------------------------------------------------------------------ member loading (member list honoured)

class FakeClient:
	"""Per-flow dashboard GETs + write capture (no DB)."""

	def __init__(self, flows):
		self.flows, self.written, self.completed = flows, [], []

	def get_flow(self, flow_id):
		return self.flows[flow_id]["flow"]

	def list_flow_experiments(self, flow_id):
		return self.flows[flow_id]["experiments"]

	def get_flow_test_summaries(self, flow_id):
		return self.flows[flow_id]["summaries"]

	def create_test_summary(self, **kw):
		self.written.append(kw)
		return {}

	def experiment_completed(self, experiment_id, best_ce=None, best_accuracy=None):
		self.completed.append(experiment_id)


def _checkpoint(tmp_path, name, seq, genomes):
	from wnn.ram.experiments.experiment import ExperimentResult
	from wnn.ram.experiments.flow_dir_name import flow_dir_name
	res = ExperimentResult(experiment_name="graft", strategy_type="GRAFT", initial_fitness=None, final_fitness=0.5,
		final_accuracy=0.9, improvement_percent=0.0, iterations_run=1, best_genome=genomes[0],
		final_population=genomes, final_threshold=None, elapsed_seconds=1.0)
	d = tmp_path / flow_dir_name(name) / f"exp_{seq:02d}"
	d.mkdir(parents=True)
	ry.dump({"phase_result": res.to_phase_result().serialize(), "_metadata": {}}, d / "focused_graft.yaml.gz")


def _member_flow(tmp_path, flow_id, seed, genome, total_bits, modes, cells=1000):
	"""A completed graft-only flow: grid (seq 0, completed) then graft (seq 1, the LAST phase)."""
	from wnn.ram.genome_hash import genome_hash
	name = f"GW-{flow_id}-r{seed}"
	decoy = F.genome(total_bits, seed=seed + 1000)
	_checkpoint(tmp_path, name, 1, [decoy, genome])
	fp = {"logical_neurons": 24, "physical_neurons": 24, "logical_cells": cells, "physical_cells": cells}
	params = {**BASE, "seed": seed, "ids_graft_strata_map": "strata_v2wide", "ids_graft_source_flow": flow_id - 50}
	return {"flow": {"id": flow_id, "name": name, "status": "completed", "config": {"params": params}},
		"experiments": [{"id": flow_id * 10, "phase_type": "grid_search", "status": "completed", "sequence_order": 0},
			{"id": flow_id * 10 + 1, "phase_type": "graft", "status": "completed", "sequence_order": 1}],
		"summaries": [{"experiment_id": flow_id * 10 + 1, "test_point": "final", "genome_type": "best_f1",
			"genome_hash": genome_hash(genome), "threshold_metadata": modes, "footprint": fp},
			{"experiment_id": flow_id * 10, "test_point": "final", "genome_type": "best_f1",
			"genome_hash": "grid-row-not-a-member", "threshold_metadata": modes, "footprint": fp}]}


def _stored(test_eval, genome) -> dict:
	"""Exactly what Experiment stores as threshold_metadata for a multiclass test row."""
	mc = test_eval.evaluate_multiclass_at_thresholds(genome)
	return json.loads(json.dumps(dict(mc["modes"], val_partition=mc["val_partition"])))  # WNN-12 phase 2: the threshold_metadata DB column


def _cohort(ds, evs, tmp_path, seeds=(3, 1, 2)):
	"""Member flows 101.. (listed seed order 3, 1, 2 by default) over different genomes."""
	_, test = evs
	flows, genomes = {}, {}
	for i, seed in enumerate(seeds):
		g = F.genome(ds.X_train.total_bits, seed=10 + seed)
		genomes[101 + i] = g
		flows[101 + i] = _member_flow(tmp_path, 101 + i, seed, g, ds.X_train.total_bits, _stored(test, g), cells=1000 * (i + 1))
	return FakeClient(flows), genomes


def test_member_list_is_honoured(ds, evs, tmp_path):
	from wnn.ram.genome_hash import genome_hash
	client, genomes = _cohort(ds, evs, tmp_path)
	params = {**BASE, "seed": 1, "ensemble_member_flows": [101, 102, 103]}
	loader = EnsembleMemberLoader(client, tmp_path, print)
	every = loader.select(EnsembleSettings.from_params(params), params)
	assert [m.flow_id for m in every] == [102, 103, 101], "all listed flows, ordered by seed"
	assert all(m.phase_type == "graft" and m.genome_hash == genome_hash(genomes[m.flow_id]) for m in every)
	assert all(not any(k.startswith("ids_graft_") for k in m.params) for m in every), "search-only keys dropped"
	one = loader.select(EnsembleSettings.from_params({**params, "ensemble_member_flows": [101]}), params)
	assert [m.flow_id for m in one] == [101]


def test_member_refusals(ds, evs, tmp_path):
	params = {**BASE, "seed": 1, "ensemble_member_flows": [101]}
	for mutate, match in ((lambda c: c.flows[101]["flow"].update(status="running"), "not completed"),
			(lambda c: c.flows[101]["flow"]["config"]["params"].update(max_bits=16), "params differ"),
			(lambda c: c.flows[101]["summaries"].pop(0), "0 final best_f1 rows"),
			(lambda c: c.flows[101]["summaries"][0].update(genome_hash="ffffffffffffffff"), "not in checkpoint")):
		d = tmp_path / match.replace(" ", "_")
		client, _ = _cohort(ds, evs, d, seeds=(1,))
		mutate(client)
		with pytest.raises(ValueError, match=match):
			EnsembleMemberLoader(client, d, print).load(101, params)
	client, _ = _cohort(ds, evs, tmp_path / "dup", seeds=(1, 1))
	with pytest.raises(ValueError, match="share a seed"):
		EnsembleMemberLoader(client, tmp_path / "dup", print).select(
			EnsembleSettings.from_params({**params, "ensemble_member_flows": [101, 102]}), params)


# ------------------------------------------------------------------ scoring: k = 1 identity, VAL-only calibration

def _members(ds, evs, tmp_path, flows, seeds=(3, 1, 2)):
	client, _ = _cohort(ds, evs, tmp_path, seeds)
	params = {**BASE, "seed": 1, "ensemble_member_flows": flows}
	s = EnsembleSettings.from_params(params)
	return client, s, EnsembleMemberLoader(client, tmp_path, print).select(s, params)


def test_subset_enumeration_is_every_non_empty_subset():
	subs = EnsembleScorer.subsets(5)
	assert len(subs) == 31 == len(set(subs))
	assert [sum(len(c) == m for c in subs) for m in range(1, 6)] == [5, 10, 10, 5, 1]
	assert subs[:5] == [(0,), (1,), (2,), (3,), (4,)] and subs[-1] == (0, 1, 2, 3, 4)


def test_each_member_is_trained_once_and_every_singleton_reproduces_it_exactly(ds, evs, tmp_path):
	_, test = evs
	_, s, members = _members(ds, evs, tmp_path, [101, 102, 103])
	built = []
	out = dict(EnsembleScorer(print, lambda m: built.append(m.flow_id) or test).run(members, s.combine))
	assert built == [102, 103, 101], "one training pass per member, nothing per subset"
	assert len(out) == 7
	for i, member in enumerate(members):
		single = out[(i,)]
		stored = member.stored_modes
		assert set(single["modes"]) == set(stored) - {"val_partition"}
		for mode, entry in single["modes"].items():
			assert json.loads(json.dumps(entry)) == stored[mode], f"flow {member.flow_id} {mode}: bit for bit"  # WNN-12 phase 2
		assert json.loads(json.dumps(single["val_partition"])) == stored["val_partition"]  # WNN-12 phase 2


def test_the_fidelity_gate_refuses_a_row_it_cannot_reproduce(ds, evs, tmp_path):
	_, test = evs
	_, s, members = _members(ds, evs, tmp_path, [102])
	members[0].stored_modes["margin_val_cal"]["macro_f1"] += 1e-12
	with pytest.raises(ValueError, match="FIDELITY FAIL member flow 102"):
		list(EnsembleScorer(print, lambda m: test).run(members, s.combine))


def test_mean_score_is_the_member_mean(ds, evs, tmp_path):
	_, test = evs
	_, s, members = _members(ds, evs, tmp_path, [101, 102, 103])
	scorer = EnsembleScorer(print, lambda m: test)
	exported = [scorer._score_and_gate(test, m) for m in members]
	mean = EnsembleScorer.combine(exported, "mean_score")
	for part in ("test", "train", "val"):
		assert np.allclose(mean[part], sum(e.scores[part] for e in exported) / 3, rtol=0, atol=1e-15)
	out = dict(scorer.run(members, s.combine))
	assert out[(0, 1, 2)]["modes"] == EnsembleScorer._decode(test, mean, exported[0].labels)["modes"]


def test_threshold_calibration_uses_val_only(ds, evs, tmp_path):
	_, test = evs
	_, _, members = _members(ds, evs, tmp_path, [101, 102, 103])
	scorer = EnsembleScorer(print, lambda m: test)
	exported = [scorer._score_and_gate(test, m) for m in members]
	mean, labels = EnsembleScorer.combine(exported, "mean_score"), exported[0].labels
	tau = EnsembleScorer._decode(test, mean, labels)["modes"]["margin_val_cal"]["tau"]
	rng = np.random.default_rng(0)
	blind = dict(labels, test=rng.permutation(labels["test"]))
	noisy = dict(mean, test=mean["test"] + rng.normal(0, 0.05, mean["test"].shape))
	assert EnsembleScorer._decode(test, noisy, blind)["modes"]["margin_val_cal"]["tau"] == tau, "TEST never sets tau"
	moved = dict(mean, val=mean["val"][:, ::-1].copy())
	assert EnsembleScorer._decode(test, moved, labels)["modes"]["margin_val_cal"]["tau"] != tau, "VAL sets tau"
	no_val = test.decode_multiclass_scores(mean["test"], mean["train"], None, labels["test"], labels["train"], None)
	assert "margin_val_cal" not in no_val["modes"] and not no_val["val_partition"]


def test_members_on_different_partitions_are_refused(ds, evs, tmp_path):
	_, test = evs
	_, s, members = _members(ds, evs, tmp_path, [101, 102])
	scorer = EnsembleScorer(print, lambda m: test)
	exported = [scorer._score_and_gate(test, m) for m in members]
	exported[1].labels["val"] = exported[1].labels["val"][::-1].copy()
	with pytest.raises(ValueError, match="val labels differ"):
		EnsembleScorer._check_labels(members, exported)


# ------------------------------------------------------------------ the phase + worker / flow wiring

def test_phase_writes_one_marked_row_per_subset(ds, evs, tmp_path):
	_, test = evs
	flows = [101, 102, 103, 104, 105]
	client, s, members = _members(ds, evs, tmp_path, flows, seeds=(5, 4, 3, 2, 1))
	res = EnsemblePhase(s, members, client, None, print, EnsembleScorer(print, lambda m: test)).run("Ensemble", 555, 9000)
	rows = client.written
	assert len(rows) == 31 and len({r["genome_type"] for r in rows}) == 31
	cells = {m.flow_id: m.footprint["logical_cells"] for m in members}
	for row in rows:
		assert row["genome_type"].startswith("ens_m") and not row["genome_type"].startswith("best")
		assert (row["experiment_id"], row["test_point"], row["flow_id"], row["scope"]) == (555, "final", 9000, None)
		assert row["genome_hash"].startswith("ens-")
		meta = json.loads(row["threshold_metadata"])  # WNN-12 phase 2
		marker = meta["ensemble"]
		assert row["genome_type"] == f"ens_m{marker['size_m']}_" + "-".join(map(str, marker["subset_flows"]))
		assert marker["member_flows"] == flows and len(marker["subset_flows"]) == marker["size_m"]
		assert row["footprint"].logical_cells == sum(cells[f] for f in marker["subset_flows"])
		assert "margin_val_cal" in meta and "margin_val_cal" in meta["val_partition"]
	by_m = [sum(json.loads(r["threshold_metadata"])["ensemble"]["size_m"] == m for r in rows) for m in range(1, 6)]  # WNN-12 phase 2
	assert by_m == [5, 10, 10, 5, 1]
	singles = {json.loads(r["threshold_metadata"])["ensemble"]["subset_flows"][0]: r for r in rows if r["genome_type"].startswith("ens_m1_")}  # WNN-12 phase 2
	for m in members:
		meta = json.loads(singles[m.flow_id]["threshold_metadata"])  # WNN-12 phase 2
		assert meta["margin_val_cal"] == m.stored_modes["margin_val_cal"], "the 1-member row = the member's row"
	assert client.completed == [555]
	assert res.strategy_type == "ensemble" and res.test_f1 == json.loads(rows[-1]["threshold_metadata"])["argmax"]["f1"]  # WNN-12 phase 2


def test_size_report_lines():
	import importlib.util
	from pathlib import Path
	path = Path(__file__).resolve().parents[1] / "scripts" / "ids90_ensemble_sizes_report.py"
	spec = importlib.util.spec_from_file_location("sizes_report", path)
	rep = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(rep)
	cell = lambda f: {"macro_f1": f, "benign_fpr": 0.003, "acc": 0.99}
	rows = [{"m": 2, "cells": 2_000_000, "test": cell(0.95), "val": cell(0.96)},
		{"m": 2, "cells": 3_000_000, "test": cell(0.96), "val": cell(0.97)}]
	line = rep.size_line(2, rows)
	assert line.startswith(" 2 |       2 | 95.500±0.707") and "|| 96.500±0.707" in line and line.endswith("2.50±0.71")
	assert rep.size_line(5, rows[:1]).endswith("2.00±—")


def test_worker_and_flow_map_the_ensemble_phase():
	from wnn.ram.experiments.experiment import ExperimentType
	from wnn.ram.experiments.flow import Flow
	from wnn.ram.experiments.worker import FlowWorker
	w = FlowWorker.__new__(FlowWorker)
	w._log = lambda m: None
	params = {**BASE, "seed": 1, "ensemble_member_flows": [1]}
	(cfg,) = w._build_experiment_configs([{"name": "Ensemble", "phase_type": "ensemble"}], params, 2)
	assert cfg.experiment_type == ExperimentType.ENSEMBLE
	assert Flow._running_phase_type(cfg) == "ensemble"
	assert Flow._pending_phase_type_and_iters(cfg) == ("ensemble", 1)
