"""CTRL-170: the scoring context of a reference row on the HOLD VAL cell — what val_gate.score_units reads.

A TeacherFreeRun (run_setup.py) already carries these fields; ScoringCell is the same context for a controller that is
NOT a teacher-free run: the DAgger base winner, flown on the HOLD cell with its OWN spec, genome and published ladder
(scoring/published.py: the train-seed fit on its nominal flown config, as every TEST scorer reads it). Only the
episodes move to the HOLD regime (run_setup.hold_argv); the paired base run's VAL units are the same.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ScoringCell:
	tag: str            # the run whose VAL units are read
	a: object           # parsed phased_ga args of the HOLD argv
	ec0: object         # its EpisodeConfig
	seeds: object       # SeedSet (replicate_units keeps the EMPTY replicates disjoint from these)
	spec: object        # the controller's spec
	genome: object      # the controller genome (cells = the trained memory)
	thresholds: list    # the controller's ladder (never re-fitted on the HOLD cell)


def base_hold_cell(seed: int) -> ScoringCell:
	"""The DAgger base sN (run_setup.BASE_ARM, the CTRL-147/170 pairing) on the HOLD cell."""
	from wnn.control_bench.scoring.published import load_published
	from wnn.control_bench.teacher_free import run_setup as S
	pc = load_published(f"{S.BASE_ARM}_s{seed}")
	a, ec0, seeds = S.parse_argv(S.hold_argv(S.base_argv(pc.tag)))
	return ScoringCell(pc.tag, a, ec0, seeds, pc.spec, pc.genome, list(pc.thr))


__all__ = ["ScoringCell", "base_hold_cell"]
