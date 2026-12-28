"""CTRL-204: the gains each fair rival flies on TEST. Set once from the tuning drones (docs/ctrl204_fair_pid_prereg.md) before any TEST read."""
from wnn.control_bench.fair.recipe import FairRecipe

FROZEN = {
	"fwpid": FairRecipe(kind="firmware", gains=(), tilt_correction=False, drag=False),   # as shipped: nothing tuned, nothing added
}
