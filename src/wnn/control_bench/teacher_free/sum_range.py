"""CTRL-221: the range of the sideways position sum on PRIVATE drones, before its cuts are fixed (docs/ctrl221_sideways_sum_prereg.md). Nothing is trained, no VAL or TEST drone flies.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.teacher_free.sum_range --artifact NPZ --seed 1 --task mix|hold|15|5.5|3.5 --seconds 5 [--flights 100] --out FILE.yaml

A trained R3-B memory without the sum flies the ordinary day through the trainer's own student rollout; the two sum rows are in its layout and no
neuron reads them, so the numbers are the Rust feature's own (tail_extra.rs). One flight = one drone = one seed, from FIRST_SEED on.
Written per flight: the sum (m s) and the measured position error (m), world x and y, at every full second.
"""
import argparse
import dataclasses as dc

import numpy as np

from wnn.io import research_yaml as ry

FIRST_SEED = 221_500_001
STEPS_PER_S = 1000


def unread_sum(run, bound: float):
	"""`run` with the two sum rows in the layout, every wire where it was."""
	from wnn.control.evaluator import arch_shape_from_spec
	from wnn.control.feature_layout import feature_names
	from wnn.control_bench.teacher_free import sideways_sum as SS
	from wnn.control_bench.teacher_free.finer_cuts import laid_out, log_cuts
	SS.need_the_wheel()
	spec = dc.replace(run.spec, obs_pos_err_xy_i=-bound)
	old, new, bpf = feature_names(run.spec), feature_names(spec), int(spec.bits_per_feature)
	wires = [[new.index(old[w // bpf]) * bpf + w % bpf for w in neuron] for neuron in run.genome.output_sampled]
	return dc.replace(run, spec=spec, genome=dc.replace(run.genome, shape=arch_shape_from_spec(spec), output_sampled=wires),
	                  thresholds=laid_out(run.thresholds, old, new, bpf, {r: log_cuts(0.05, 0.5, bpf) for r in SS.ROWS}))


def on_the_day(run, task: str, seconds: int):
	"""The packed training config of the ordinary day for this task."""
	from wnn.control_bench.ordinary_day.cells import CONDITIONS
	from wnn.control_bench.teacher_free import run_setup as S
	day, ec = CONDITIONS["day"], run.ec0
	if task == "hold":
		ec = dc.replace(ec, track=dc.replace(ec.track, hold_frac=1.0))
	elif task != "mix":
		ec = dc.replace(ec, track=dc.replace(ec.track, hold_frac=0.0, t_lo=float(task), t_hi=float(task), t_dist="loguniform"))
	ec = dc.replace(day.trained(ec), teacher_privileged=False, teacher_drop_infeasible=False)
	packed = S.train_evaluator(dc.replace(run, ec0=ec)).packed_train_config()
	packed.set_ordinary_day(day.fields(wear_per_flight=True))
	packed.steps_per_episode = seconds * STEPS_PER_S
	return packed


def controller_of(run):
	from wnn.control.evaluator import build_controller, controller_genome_from_arch
	return build_controller(controller_genome_from_arch(run.genome, run.spec, run.thresholds))


def flown(run, task: str, seconds: int, flights: int) -> dict:
	from wnn.control import _accel as A
	from wnn.control.feature_layout import feature_names
	names, c, packed = feature_names(run.spec), controller_of(run), on_the_day(run, task, seconds)
	at, marks = [names.index(n) for n in ("e_x_i", "e_y_i", "e_x", "e_y")], np.arange(1, seconds + 1) * STEPS_PER_S - 1
	out, lost = [], 0
	for i in range(flights):
		cols = A.sample_student_features(c, packed, 1, FIRST_SEED + i)
		x = np.array([cols[k] for k in at])
		if x.shape[1] < seconds * STEPS_PER_S:
			lost += 1
			continue
		out.append(x[:, marks])
	return dict(lost=lost, x=np.array(out))


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--artifact", required=True)
	ap.add_argument("--seed", type=int, required=True)
	ap.add_argument("--task", choices=("mix", "hold", "15", "5.5", "3.5"), required=True)
	ap.add_argument("--seconds", type=int, required=True)
	ap.add_argument("--flights", type=int, default=100)
	ap.add_argument("--bound", type=float, default=1000.0, help="m s; far out of reach by default, to see the free sum")
	ap.add_argument("--out", required=True)
	o = ap.parse_args()
	from wnn.control_bench.teacher_free import run_setup as S
	from wnn.control_bench.teacher_free.val_gate import trained_genome
	run = S.setup("r3b", o.seed, log=lambda *_: None, **{**S.inputs_of(o.artifact), "hold": False})
	run = unread_sum(dc.replace(run, genome=trained_genome(run, o.artifact)[0]), o.bound)
	r = flown(run, o.task, o.seconds, o.flights)
	ry.dump(dict(split="private", first_seed=FIRST_SEED, artifact=o.artifact, task=o.task, seconds=o.seconds, flights=o.flights, bound=o.bound, lost=r["lost"],
	             columns=["sum_x", "sum_y", "e_x", "e_y"], values=np.round(r["x"], 5).tolist()), o.out)


if __name__ == "__main__":
	main()
