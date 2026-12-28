"""IDS-86 flag-off bit-identity: a tiny grid + GA flow on fixtures (graft OFF) must digest exactly
as the pre-graft tree did (tests/ids86_flag_off_golden.yaml, captured from origin/ids-mixed-width-fix
+ its ABI-32 wheel). Hashes, iterations, genome evaluations and test_summaries are all in the digest.

Run: PYTHONPATH=src:. python -m pytest tests/test_ids_graft_flag_off.py -q
"""

import os
from pathlib import Path

from wnn.io import research_yaml as ry

import pytest

ram_accelerator = pytest.importorskip("ram_accelerator")


# The digest was captured with Metal on. CPU only, CE differs by about 2e-8: the CPU/Metal rounding accepted in IDS-93.
@pytest.mark.skipif("WNN_NO_METAL" in os.environ, reason="the pinned digest was captured with Metal on (IDS-93 rounding)")
def test_flag_off_flow_matches_the_pre_graft_tree(monkeypatch):
	monkeypatch.setenv("WNN_ORDER_INDEPENDENT_TRAIN", "1")
	monkeypatch.setenv("WNN_GRID_SEARCH_PARALLEL", "1")
	from tests import ids86_flag_off_digest as H
	golden = ry.load(Path(__file__).parent / "ids86_flag_off_golden.yaml")
	payload = H.run()
	assert (len(payload["client"]), len(payload["tracker"])) == (golden["client_calls"], golden["tracker_calls"])
	assert payload["settings_graft"] and payload["retain"] == [], "graft off: no settings, no retained column"
	assert H.digest(payload) == golden["digest"]


def test_flag_off_draws_no_graft_rng(monkeypatch):
	"""With the map off nothing graft-related is built: settings None, factory attaches nothing."""
	from tests import ids_graft_fixtures as F
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	from tests.ids86_flag_off_digest import PARAMS
	s = IdsEvaluatorSettings.from_params(PARAMS)
	assert s.graft is None and s.retain_train_columns == ()
	assert IdsEvaluatorFactory._retain_kwargs(s) == {}
	f = IdsEvaluatorFactory(log=print)
	assert f.focused_graft(F.dataset(with_columns=False), s) == (None, None)
