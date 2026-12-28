"""CTRL-202/203: the export model of a stored R3-B memory (.npz), through the shared C exporter.

The memory file carries the wiring, the cuts and the TRUE cells; the controller around them is rebuilt by the R3-B
runner's own set-up, so every constant in the header is the flown one."""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import export_controller_c as exp  # noqa: E402

LOGS = Path("/Users/lacg/wnn/logs/controller")
# story -> (memory file, seeds): the R3-B memories of CTRL-187, CTRL-190 and CTRL-196 arm A at 15 000 steps
MEMORIES = {
	"187": ("ctrl187/data/ctrl170r3b_s{s}__it15000.npz", range(1, 10)),
	"190": ("ctrl190/data/ctrl170r3b_s{s}__it15000.npz", range(1, 10)),
	"196": ("ctrl196/data/hints/ctrl170r3b_s{s}__it15000.npz", range(1, 2)),
}


def memory_path(story: str, seed: int) -> str:
	return str(LOGS / MEMORIES[story][0].format(s=seed))


def r3b_model(path: str, seed: int) -> exp.ExportModel:
	from wnn.control_bench.teacher_free import run_setup
	from wnn.control_bench.teacher_free.val_gate import trained_genome
	run = run_setup.setup("r3b", seed, log=lambda *a: None, **run_setup.inputs_of(path))
	genome = trained_genome(run, path)[0]
	onset = exp.true_onset_genome(genome, run.spec)
	why = exp.cascade_refusals(run.spec, onset)
	if why:
		exp.refuse(why, path)
	est, lgain = exp.wheel_constants(run.spec)
	thr = [float(t) for t in run.thresholds]
	model = exp.ExportModel(source=path, spec=run.spec, onset=onset, thresholds=thr, motor_lag_s=0.0, est_gains=est,
	                        dhat_l_gain=lgain, blocks=exp.wheel_block_constants(run.spec, thr, onset["conn"]))
	exp.check_threshold_count(model)
	return model


def main():
	ap = argparse.ArgumentParser(description=__doc__)
	ap.add_argument("--memory", action="append", required=True, help="story:seed, e.g. 187:1")
	ap.add_argument("--out", type=Path, required=True)
	ap.add_argument("--formats", default=",".join(exp.KEY_FORMATS))
	o = ap.parse_args()
	for m in o.memory:
		story, seed = m.split(":")
		model = r3b_model(memory_path(story, int(seed)), int(seed))
		for fmt in o.formats.split(","):
			tables = exp.encode_keys(model.onset, fmt, model)
			exp.write_header(str(o.out / f"r3b{story}s{seed}_{fmt}.h"), exp.render_header(model.onset, model.source, model, tables))
			print(f"r3b{story}s{seed} {fmt}: " + (f"{tables.nbytes()} B {tables.table_bytes()}" if tables else "plain"), flush=True)


if __name__ == "__main__":
	main()
