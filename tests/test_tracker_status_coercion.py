"""SqliteTracker status updates accept the TrackerStatus member OR its string value.

IDS-92 (04/12/2026): flows 7691/7692 wrote all 31 ensemble TEST rows, then failed on
`update_experiment_status(eid, "completed")` -> `'str' object has no attribute 'value'`.
flow.py / flow_runner.py pass strings too, inside try/except: pass, so those status writes
were failing silently. The ensemble tests used a fake tracker and never hit the real one.
"""

import pytest

from wnn.ram.experiments.tracker import SqliteTracker, TrackerStatus


@pytest.fixture
def tracker(tmp_path):
	return SqliteTracker(str(tmp_path / "t.db"))


@pytest.fixture
def ids(tracker):
	flow_id = tracker.create_flow("coercion", {"params": {}})
	exp_id = tracker.create_pending_experiment("exp", flow_id, 0, phase_type="ensemble")
	return flow_id, exp_id


@pytest.mark.parametrize("status", [TrackerStatus.COMPLETED, "completed"])
def test_experiment_status_accepts_member_or_value(tracker, ids, status):
	_, exp_id = ids
	tracker.update_experiment_status(exp_id, status)
	assert tracker._db.get_experiment(exp_id)["status"] == "completed"


@pytest.mark.parametrize("status", [TrackerStatus.RUNNING, "running"])
def test_flow_status_accepts_member_or_value(tracker, ids, status):
	flow_id, _ = ids
	tracker.update_flow_status(flow_id, status)
	assert tracker._db.get_flow(flow_id)["status"] == "running"


def test_unknown_status_still_raises(tracker, ids):
	_, exp_id = ids
	with pytest.raises(ValueError):
		tracker.update_experiment_status(exp_id, "finished")
