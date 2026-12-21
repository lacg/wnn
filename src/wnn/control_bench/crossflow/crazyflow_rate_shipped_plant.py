"""CTRL-172 report-only sensitivity row XB1s (prereg v3 amendment A1, Luiz 21/12/2026): arm B over Crazyflow's
body-rate loop AS SHIPPED — the firmware Mellinger's attitude terms (kR, ki_m) stay on and level the vehicle at its
current yaw. XB1s − XB1 is reported as the leveller's effect; everything else is CrazyflowRatePlant's.
"""
from wnn.control_bench.crossflow.crazyflow_rate_plant import CrazyflowRatePlant


class CrazyflowRateShippedPlant(CrazyflowRatePlant):
	"""Arm B over their body-rate loop with the attitude (levelling) terms ON, as shipped."""
	PURE_RATE = False
