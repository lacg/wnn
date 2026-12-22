"""CTRL-175: one load_published per WNN run id, handed to stack_call.unit_call(published=): every unit of a run reads the same
checkpoint and the same fitted thresholds. The scorer call built from it is unit for unit the fresh load's
(tests/test_ctrl175_crossflow_gpu.py)."""
from wnn.control_bench.scoring.published import load_published


class PublishedShelf:
	def __init__(self):
		self.runs = {}

	def __call__(self, controller: str):
		if controller not in self.runs:
			self.runs[controller] = load_published(controller)
		return self.runs[controller]
