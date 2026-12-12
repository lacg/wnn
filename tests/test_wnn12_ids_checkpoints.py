"""WNN-12: IDS checkpoint files are .yaml.gz now; the legacy .json.gz still on disk keeps loading."""
import gzip
import json

from wnn.ram.genome import ClusterGenome, compressed_yaml_name
from wnn.ram.strategies.phased.worker_abi_guard import completed_phase_refusal


def _genome() -> ClusterGenome:
	return ClusterGenome(bits_per_neuron=[3, 4], neurons_per_cluster=[1, 1], connections=[0, 1, 2, 3, 4, 5, 6])


def test_compressed_yaml_name():
	assert compressed_yaml_name("a/b").as_posix() == "a/b.yaml.gz"
	assert compressed_yaml_name("a/b.json").as_posix() == "a/b.yaml.gz"
	assert compressed_yaml_name("a/b.json.gz").as_posix() == "a/b.yaml.gz"


def test_genome_save_load_yaml_and_legacy(tmp_path):
	g = _genome()
	g.save(str(tmp_path / "best.json"), fitness=1e-07)
	assert (tmp_path / "best.yaml.gz").exists() and not (tmp_path / "best.json.gz").exists()
	back, data = ClusterGenome.load(str(tmp_path / "best.json"))
	assert back.connections == g.connections and data["fitness"] == 1e-07
	with gzip.open(tmp_path / "old.json.gz", "wt") as f:
		json.dump({"genome": g.serialize(), "fitness": 1e-07}, f)
	back, data = ClusterGenome.load(str(tmp_path / "old.json.gz"))
	assert back.bits_per_neuron == [3, 4] and data["fitness"] == 1e-07


def test_completed_phase_guard_reads_yaml_and_legacy(tmp_path):
	from wnn.io import research_yaml as ry
	ry.dump({"phase_result": {}, "_metadata": {"worker_abi": 7}}, tmp_path / "ga.yaml.gz")
	assert completed_phase_refusal(tmp_path, 7) is None
	with gzip.open(tmp_path / "old.json.gz", "wt") as f:
		json.dump({"phase_result": {}, "_metadata": {"worker_abi": 6}}, f)
	assert "worker ABI 6" in completed_phase_refusal(tmp_path, 7)
