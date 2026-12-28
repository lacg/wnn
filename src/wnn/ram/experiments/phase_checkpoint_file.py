"""The finished-phase checkpoint file of one experiment folder (`exp_NN/`)."""

from __future__ import annotations

from pathlib import Path

from wnn.io import research_yaml as ry

IN_PHASE_PREFIX = "ga_checkpoint"   # the GA's own mid-run state, kept in the same folder; it has no phase result


def phase_checkpoint_file(exp_dir: Path) -> Path:
	files = [f for f in ry.glob(exp_dir, "*.yaml.gz") if not f.name.startswith(IN_PHASE_PREFIX)]
	if not files:
		raise ValueError(f"no finished-phase checkpoint in {exp_dir}")
	return files[0]
