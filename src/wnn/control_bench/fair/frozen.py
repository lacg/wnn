"""CTRL-204: the gains each fair rival flies on TEST. Set once from the tuning drones (docs/ctrl204_fair_pid_prereg.md section 6) before any TEST read."""
from dataclasses import replace

from wnn.control_bench.fair.recipe import FairRecipe

PID = FairRecipe(kind="pid", z_omega=5.01167, gains=(("xy_omega", 3.65943), ("xy_zeta", 1.53637), ("xy_ki", 0.28448), ("lead_s", 0.11484), ("rate_ff", 0.46306),
	("att_kp", 0.91791), ("att_ki", 0.13266), ("yaw_kp", 0.66087), ("rate_gain", 0.62724)))
GEOMETRIC = FairRecipe(kind="geometric", z_omega=5.73185, gains=(("xy_omega", 3.0948), ("xy_zeta", 1.20223), ("xy_ki", 0.0), ("lead_s", 0.09788), ("rate_ff", 0.27947),
	("att_omega", 6.11892), ("att_zeta", 1.0), ("att_ki", 0.09432), ("yaw_omega", 2.19113), ("rate_gain", 0.97469)))
FROZEN = {
	"fpid": PID,
	"fgeo": GEOMETRIC,
	"fwpid": FairRecipe(kind="firmware", gains=(), tilt_correction=False, drag=False),   # as shipped: nothing tuned, nothing added
	# side reads (section 5), never table rows
	"pidabp": FairRecipe(kind="pid", z_omega=2.0, gains=(("xy_omega", 1.0), ("xy_zeta", 1.0), ("xy_ki", 0.0), ("lead_s", 0.15), ("rate_ff", 0.0),
		("att_kp", 1.0), ("att_ki", 1.0), ("yaw_kp", 1.0), ("rate_gain", 1.0))),
	"fpid_nodrag": replace(PID, drag=False),
	"fgeo_nodrag": replace(GEOMETRIC, drag=False),
}
