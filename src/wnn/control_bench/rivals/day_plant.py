"""CTRL-219: the ordinary day under the learned rivals' trainers (mlp_ids.PAIRS[..]["ordinary_day"]). Their training flights and the VAL flights that pick among their
settings fly the conditions R3-B trains on and every row is read on (ordinary_day/condition.py). `day` None = everything as it was."""
import dataclasses as dc

from wnn.control_bench.ordinary_day.cells import CONDITIONS
from wnn.control_bench.teacher_free.nominal_hover import STEADY


def training_config(ec, day):
	"""The hover command is the nominal one in every flight, as on the reads; its input stays in the feature vector and is then the same number always."""
	return ec if day is None else dc.replace(CONDITIONS[day].trained(ec), collective_cmd_jitter=STEADY)


def val_config(ec, day):
	return ec if day is None else CONDITIONS[day].scored(ec)


def scorer_kwargs(day) -> dict:
	return {} if day is None else {"ordinary_day": CONDITIONS[day].fields(wear_per_flight=False)}


def armed(evaluator, day):
	"""`evaluator` whose every packed training config flies the day (the DAgger trainers, SF-PPO's and SAC's environments all take theirs from it)."""
	if day is None:
		return evaluator
	pack, fields = evaluator.packed_train_config, CONDITIONS[day].fields(wear_per_flight=True)

	def packed():
		cfg = pack()
		cfg.set_ordinary_day(fields)
		return cfg
	evaluator.packed_train_config = packed
	return evaluator


__all__ = ["training_config", "val_config", "scorer_kwargs", "armed"]
