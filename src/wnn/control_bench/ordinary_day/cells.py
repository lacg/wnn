"""CTRL-219: the names of the ordinary day in the scorers (stress_cells) and on the trainers' command line. `day` = the ruled condition, THE one that is reported;
the others change one ruled point and are only for our own look at it on private seeds."""
import dataclasses as dc

from wnn.control_bench.ordinary_day.condition import OrdinaryDay

DAY = OrdinaryDay()
CONDITIONS = {
	"day": DAY,
	"day_thrust20": dc.replace(DAY, thrust_shared=0.20),                                  # (a) Graefe's thrust error
	"day_cog10mm": dc.replace(DAY, centre_of_gravity_m=(0.01, 0.01)),                    # Graefe's training range
	"day_wear10": dc.replace(DAY, wear=0.10),                                             # (b) Luiz's lower bound
	"day_att15": dc.replace(DAY, attitude_mean_deg=(0.0, 0.0, 0.0), attitude_std_deg=(0.0, 0.0, 0.0), attitude_half_deg=(15.0, 15.0, 15.0)),   # (c) Graefe's
	"day_noatt": dc.replace(DAY, attitude_mean_deg=(0.0, 0.0, 0.0), attitude_std_deg=(0.0, 0.0, 0.0)),                                       # (c) none
	"day_v370": dc.replace(DAY, reset_voltage=(3.70, 4.20)),                              # KTH's voltage on its reads
}


def condition(cell_id):
	"""The OrdinaryDay a cell id names, None for every other cell."""
	return CONDITIONS.get(cell_id)


def scorer_kwargs(cell_id) -> dict:
	"""What the cell adds to a scorer call beyond its config ({} for every other cell)."""
	day = condition(cell_id)
	return {} if day is None else {"ordinary_day": day.fields(wear_per_flight=False)}


__all__ = ["DAY", "CONDITIONS", "condition", "scorer_kwargs"]
