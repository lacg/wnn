"""A ControllerSpec saved in a controller checkpoint reloads EQUAL to the one saved.

YAML has no tuple, so the tuple-typed fields (drop_features, obs_tilt_ref_err) came back
as lists and the reloaded spec != the saved one (found by mcu/parity/make_winner_fixture.py,
WNN-8). Pure Python: no wheel, no sim.
"""
from wnn.control.checkpoint_io import load_controller_checkpoint, save_controller_checkpoint
from wnn.control.evaluator import ControllerSpec


def test_tuple_fields_survive_the_yaml_round_trip(tmp_path):
	spec = ControllerSpec(drop_features=("obs_vz", "obs_alt_err"),
	                      obs_tilt_ref_err=(9.81, 6.0, 0.7, 0.35))
	path = save_controller_checkpoint(tmp_path / "w.yaml.gz",
	                                  {"best_genome": None, "spec": spec, "meta": {"argv": []}})
	got = load_controller_checkpoint(str(path), skip_population=True)["spec"]
	assert isinstance(got.drop_features, tuple) and isinstance(got.obs_tilt_ref_err, tuple)
	assert got == spec


def test_default_tuple_fields_round_trip(tmp_path):
	spec = ControllerSpec()
	path = save_controller_checkpoint(tmp_path / "d.yaml.gz",
	                                  {"best_genome": None, "spec": spec, "meta": {}})
	assert load_controller_checkpoint(str(path), skip_population=True)["spec"] == spec
