"""CTRL-170: the REFERENCE rows on the HOLD VAL cell (docs/ctrl170_prereg.md §3) — never targets, never gates.

  python -m wnn.control_bench.teacher_free.ref_score --ref r2lq|r2lb --seed 1 [--artifact PATH] [--threads T]
  python -m wnn.control_bench.teacher_free.ref_score --ref base --seed 1
            [--replicates 5] [--val-units U] [--val-episodes V] [--out-dir DIR]     (U / V shrink a SMOKE)

  r2lq  CTRL-147 R2L-Q (arm r2q, the 100k-iteration artifact logs/controller/ctrl147/data/ctrl147r2lq_s<N>_m100000.npz):
        the CTRL-147 teacher-free run re-built with its episodes on the HOLD cell (run_setup.setup(.., hold=True)) and
        flown with the artifact's OWN stored ladder (what it was trained on). The connections are drawn from the train
        seed exactly as CTRL-147 built them (trained_genome refuses otherwise). Since ABI 106 (CTRL-171's shared quantile
        cut rule) a re-fitted self ladder spreads degenerate tied cuts by ~1e-10 (s1: 27 of 370 cuts, max 9e-10), so the
        stored ladder is used and the count of cuts that differ from the re-fit is logged, never silently ignored.
  r2lb  CTRL-147 R2L-B (arm r2b, ctrl147r2lb_s<N>_m100000.npz): the BINARY twin of R2L-Q, built and flown exactly as r2lq
        (Luiz 21/12/2026: a reference row beside the R3-Q re-flight, docs/ctrl170_prereg.md erratum E1).
  base  the DAgger base sN (run_setup.BASE_ARM, the published winner): its own spec, genome and published ladder
        (scoring_cell.base_hold_cell), the episodes on the HOLD cell.

Both are scored exactly as val_gate scores a CTRL-170 arm (score_units on the paired run's 20 VAL units x its test
episodes, the CPU scorer, the EMPTY replicates of the row's OWN connections and ladder) and the HOLD gate's numbers are
printed for the row, labelled REFERENCE. Writes <out-dir>/ref_<ref>_s<N>__hold_val.yaml. Nothing here reads TEST.
Score-only: LIGHT, run under `nice -n 15`.
"""
import argparse, os, time

from wnn.io import research_yaml as ry

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")

R2L_ARMS = {"r2lq": "r2q", "r2lb": "r2b"}   # the arm each CTRL-147 R2L run flew (r2long.py on the r2q / r2b setup)
R2L_LABELS = {"r2lq": "R2L-Q", "r2lb": "R2L-B"}
REFS = tuple(R2L_ARMS) + ("base",)
R2L_BUDGET = 100_000


def log(msg):
	print(f"[ctrl170-ref {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse(argv=None):
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--ref", choices=REFS, required=True)
	ap.add_argument("--seed", type=int, default=1)
	ap.add_argument("--artifact", default=None, help="r2lq / r2lb: default logs/controller/ctrl147/data/ctrl147<ref>_s<N>_m100000.npz")
	ap.add_argument("--replicates", type=int, default=5)
	ap.add_argument("--val-units", type=int, default=None, help="SMOKE ONLY: the first U VAL units")
	ap.add_argument("--val-episodes", type=int, default=None, help="SMOKE ONLY: episodes per VAL unit")
	ap.add_argument("--threads", type=int, default=2)
	ap.add_argument("--out-dir", default=None, help="default: logs/controller/ctrl170/data")
	return ap.parse_args(argv)


def r2l_artifact(ref: str, seed: int) -> str:
	"""The 100k-iteration CTRL-147 R2L artifact of `ref` (r2lq / r2lb) sN."""
	from wnn.control_bench.teacher_free import rw_train as R
	return os.path.join(R.data_dir(R2L_ARMS[ref]), f"ctrl147{ref}_s{seed}_m{R2L_BUDGET}.npz")


def cell_of(o):
	"""(scoring context, genome, row label): the reference controller on the HOLD cell."""
	if o.ref == "base":
		from wnn.control_bench.teacher_free.scoring_cell import base_hold_cell
		cell = base_hold_cell(o.seed)
		return cell, cell.genome, f"DAgger base {cell.tag}"
	from wnn.control_bench.teacher_free import run_setup as S
	from wnn.control_bench.teacher_free.val_gate import trained_genome
	path = o.artifact or r2l_artifact(o.ref, o.seed)
	run = S.setup(R2L_ARMS[o.ref], o.seed, log=log, hold=True)
	use_stored_ladder(run, path)
	genome, meta = trained_genome(run, path)
	return run, genome, f"{R2L_LABELS[o.ref]} {meta.get('cid', path)}"


def use_stored_ladder(run, artifact: str) -> int:
	"""Fly the artifact's own trained ladder; returns (and logs) how many cuts differ from the run's re-fit."""
	import numpy as np
	stored = [float(t) for t in np.load(artifact, allow_pickle=False)["thresholds"]]
	if len(stored) != len(run.thresholds):
		raise SystemExit(f"CTRL-170 ref: {artifact} has {len(stored)} cuts, the re-built run {len(run.thresholds)}")
	refit = [float(np.float32(t)) for t in run.thresholds]
	moved = [abs(x - y) for x, y in zip(stored, refit) if x != y]
	log(f"stored ladder: {len(moved)} of {len(stored)} cuts differ from the re-fit (max |diff| {max(moved, default=0.0):.3g})")
	run.thresholds = stored
	return len(moved)


def score(o) -> dict:
	from wnn.control_bench.registry import run_log as T
	from wnn.control_bench.teacher_free import hold_gate as H
	from wnn.control_bench.teacher_free.val_gate import score_empties, score_units
	cell, genome, label = cell_of(o)
	units = T.val_units(cell.tag)[: (o.val_units or 20)]
	eps = int(o.val_episodes or cell.a.test_episodes)
	t0 = time.time()
	row = score_units(cell, genome, units, eps)
	log(f"{label} on the HOLD VAL cell: sf_return {row['sf_return']:.2f} | succ {100 * (1 - row['track_fail']):.1f}% | "
	    f"pos {row['pos']:.3f} m | err {row['err']:.2f} | stable {100 * row['stable']:.1f}% | {time.time() - t0:.0f} s")
	empties = score_empties(cell, units, eps, int(o.replicates))
	v = H.verdict(row, empties)
	smoke = o.val_units is not None or o.val_episodes is not None
	print(f"{'SMOKE ' if smoke else ''}REFERENCE (not a gate)  {label}  {H.line(row, v)}", flush=True)
	return dict(ref=o.ref, seed=o.seed, label=label, smoke=smoke, units=units, episodes=eps, row=row, empties=empties, **v)


def main(argv=None):
	o = parse(argv)
	from wnn.control_bench.teacher_free import rw_train as R
	out = score(o)
	out_dir = o.out_dir or R.data_dir("r3q")
	os.makedirs(out_dir, exist_ok=True)
	path = os.path.join(out_dir, f"ref_{o.ref}_s{o.seed}__{'smoke_' if out['smoke'] else ''}hold_val.yaml")
	ry.dump(out, path, default=float)
	log(f"-> {path}")


if __name__ == "__main__":
	main()
