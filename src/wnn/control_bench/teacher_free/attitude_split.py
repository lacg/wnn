"""CTRL-170: the attitude error of a teacher-free HOLD controller split into TILT and HEADING (VAL only, a diagnostic).

  python -m wnn.control_bench.teacher_free.attitude_split --row r3q|r3b|rpiq|rpib|r2lq|r2lb|base --seed 1
            [--artifact PATH] [--val-units U] [--threads T] [--out-dir DIR]

val_gate's err is the geodesic angle to a reference with heading 0, so a controller that never regulates its heading reads
a large err even when it hovers level. SimpleFlight's reward (controller/sf_reward.rs) pays position, uprightness and a
low yaw RATE; the heading itself is not in it. This re-scores one trained memory on the same HOLD VAL cell through
val_gate.score_units and arms the CPU scorer's measurement-only sinks on the same calls:
  tilt     the roll/pitch-only angle between the reference and true thrust axes (lit_out; heading-invariant)
  heading  |yaw component| of Log(q_ref^-1 q_true) (axis_out), whole episode / hold window
Never a gate, never a selection. Nothing here reads TEST. Writes <out-dir>/split_<row>_s<N>__hold_val.yaml.
"""
import argparse, math, os, time

from wnn.io import research_yaml as ry

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")

PROBES = ("r3q", "r3b", "rpiq", "rpib")
REFS = ("r2lq", "r2lb", "base")
KEPT = ("err_roll", "err_pitch", "err_yaw", "err_norm", "hold_roll", "hold_pitch", "hold_yaw", "hold_norm")


def log(msg):
	print(f"[ctrl170-split {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class SplitTap:
	"""Arm axis_out + lit_out on every CPU scorer call made inside the block; one entry per call."""
	def __enter__(self):
		import wnn.control._accel as A
		self.A, self.real, self.calls = A, A.score_controllers_cpu, []

		def tapped(*aa, **kk):
			axes, lit = [], []
			rows = self.real(*aa, **{**kk, "axis_out": axes, "lit_out": lit})
			self.calls.append((axes, lit))
			return rows
		A.score_controllers_cpu = tapped
		return self

	def __exit__(self, *exc):
		self.A.score_controllers_cpu = self.real


def split_unit(axes: list, lit: list, episodes: int) -> dict:
	"""Degrees, from one unit's sinks (one controller)."""
	from wnn.control.classical_baseline import AXIS_FIELDS
	if len(axes) != len(AXIS_FIELDS) or len(lit) != 4:
		raise SystemExit(f"attitude_split: expected one controller per call (axes {len(axes)}, lit {len(lit)})")
	named = dict(zip(AXIS_FIELDS, axes, strict=True))
	return dict({k: math.degrees(named[k]) for k in KEPT}, tilt=math.degrees(lit[1] / episodes))


def subject(o) -> tuple:
	"""(scoring context, genome, label) of the row."""
	if o.row in REFS:
		from wnn.control_bench.teacher_free import ref_score as RS
		return RS.cell_of(RS.parse(["--ref", o.row, "--seed", str(o.seed)]))
	from wnn.control_bench.teacher_free import run_setup as S
	from wnn.control_bench.teacher_free.val_gate import trained_genome
	if o.artifact is None:
		raise SystemExit("attitude_split: a probe row needs --artifact (its trained .npz)")
	run = S.setup(o.row, o.seed, log=log, tilt_inputs=S.tilt_inputs_of(o.artifact))
	return run, trained_genome(run, o.artifact)[0], f"{o.row} s{o.seed}"


def split(o) -> dict:
	from wnn.control_bench.registry import run_log as T
	from wnn.control_bench.teacher_free.val_gate import score_units
	cell, genome, label = subject(o)
	units, episodes = T.val_units(cell.tag)[: (o.val_units or 20)], int(cell.a.test_episodes)
	with SplitTap() as tap:
		row = score_units(cell, genome, units, episodes)
	parts = [split_unit(axes, lit, episodes) for axes, lit in tap.calls]
	if len(parts) != len(units):
		raise SystemExit(f"attitude_split: {len(parts)} scorer calls for {len(units)} units")
	mean = {k: sum(p[k] for p in parts) / len(parts) for k in parts[0]}
	return dict(row=o.row, seed=o.seed, label=label, units=units, episodes=episodes, err=row["err"], stable=row["stable"],
	            succ=1 - row["track_fail"], pos=row["pos"], sf_return=row["sf_return"], mean=mean, per_unit=parts)


def parse(argv=None):
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--row", choices=PROBES + REFS, required=True)
	ap.add_argument("--seed", type=int, default=1)
	ap.add_argument("--artifact", default=None, help="the trained .npz of a probe row")
	ap.add_argument("--val-units", type=int, default=None, help="SMOKE ONLY: the first U VAL units")
	ap.add_argument("--threads", type=int, default=2)
	ap.add_argument("--out-dir", required=True)
	return ap.parse_args(argv)


def main(argv=None):
	o = parse(argv)
	os.environ["RAYON_NUM_THREADS"] = str(o.threads)   # before the first import of the wheel
	out = split(o)
	m = out["mean"]
	print(f"SPLIT (VAL, diagnostic)  {out['label']}  err {out['err']:.2f} deg = tilt {m['tilt']:.2f} | heading {m['err_yaw']:.2f} "
	      f"(hold window: heading {m['hold_yaw']:.2f}, roll {m['hold_roll']:.2f}, pitch {m['hold_pitch']:.2f}) | "
	      f"succ {100 * out['succ']:.1f}% | pos {out['pos']:.3f} m | sf_return {out['sf_return']:.2f}", flush=True)
	os.makedirs(o.out_dir, exist_ok=True)
	path = os.path.join(o.out_dir, f"split_{o.row}_s{o.seed}__{'smoke_' if o.val_units else ''}hold_val.yaml")
	ry.dump(out, path, default=float)
	log(f"-> {path}")


if __name__ == "__main__":
	main()
