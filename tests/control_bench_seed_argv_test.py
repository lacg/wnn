"""run_log.seed_argv: a seed its arm never flew gets s1's argv with only the seed and the paths moved."""
import pytest

from wnn.control_bench.registry import run_log


class Paths:
	def __init__(self, root):
		self.root = root

	def run_out(self, tag):
		return self.root / f"{tag}.out"


def write(root, tag, argv):
	(root / f"{tag}.out").write_text(f"[x] head\n[argv] {argv}\n[x] tail\n")


def test_flown_seed_reads_its_own_log(tmp_path):
	write(tmp_path, "arm_s1", "--pop 5 --base-seed 31337001")
	write(tmp_path, "arm_s2", "--pop 7 --base-seed 31337002")
	assert run_log.seed_argv("arm_s2", Paths(tmp_path)) == ["--pop", "7", "--base-seed", "31337002"]


def test_unflown_seed_moves_only_seed_and_paths(tmp_path):
	write(tmp_path, "arm_s1", "--pop 5 --base-seed 31337001 --save-winner d/arm_s1_w.gz")
	assert run_log.seed_argv("arm_s4", Paths(tmp_path)) == ["--pop", "5", "--base-seed", "31337004", "--save-winner", "d/arm_s4_w.gz"]


@pytest.mark.parametrize("argv", ["--base-seed 7", "--base-seed 31337001 --train-seed 3"])
def test_other_seed_rule_is_refused(tmp_path, argv):
	write(tmp_path, "arm_s1", argv)
	with pytest.raises(SystemExit):
		run_log.seed_argv("arm_s4", Paths(tmp_path))


def test_unknown_arm_names_the_missing_file(tmp_path):
	with pytest.raises(FileNotFoundError):
		run_log.seed_argv("arm_s4", Paths(tmp_path))
