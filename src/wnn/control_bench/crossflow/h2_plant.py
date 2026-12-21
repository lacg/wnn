"""CTRL-172 H2's stepping plant: OUR HomePlantBatch on the stack's episodes, rescaled to Crazyflow's identified parameters
before its first step (h2.py)."""
from wnn.control_bench.crossflow.h2 import h2_factors
from wnn.control_bench.crossflow.home_loop import HomePlant


class H2Plant(HomePlant):
	"""Plant protocol (home_loop.py); the call's nominal motor lag and rotor drag (smoke.plant_constants, rotor_drag)."""
	def __init__(self, stack, our_lag_s: float, our_rotor_drag: float):
		super().__init__(stack)
		self.p.rescale(*h2_factors(our_lag_s, our_rotor_drag).args())
