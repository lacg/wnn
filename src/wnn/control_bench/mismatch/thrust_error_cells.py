"""CTRL-213: which memory cells the hold reads with and without the thrust error, and what each shown interval of `coll_cmd` does to the command
on the SAME recorded states. Flown on the training simulator (the only one that returns the policy's own input bits), so its tilt is not the table's.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.mismatch.thrust_error_cells --story ctrl190 --seed 1 --out DIR [--flights 32]
"""
import argparse
import dataclasses as dc
import os

import numpy as np

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")

EPISODE_SEED, STEPS, NO_ERROR = 213000, 10000, 1e-30   # not 0: the draws after it must stay
LATE = 8.0                                             # s: the hold window
BANKS = ("thrust", "roll", "pitch", "heading")


def addresses(bits, conns):
	"""(decisions, neurons) cell address; the first connection is the highest bit."""
	n = conns.shape[1]
	out = np.zeros((len(bits), len(conns)), np.int64)
	for k in range(n):
		out |= bits[:, conns[:, k]].astype(np.int64) << (n - 1 - k)
	return out


def lookup(cells, addr):
	"""(written, true) of every read; cells = rows (neuron, address, value)."""
	written, true = np.zeros(addr.shape, bool), np.zeros(addr.shape, bool)
	for j in range(addr.shape[1]):
		c = cells[cells[:, 0] == j]
		c = c[np.argsort(c[:, 1])]
		if len(c):
			i = np.clip(np.searchsorted(c[:, 1], addr[:, j]), 0, len(c) - 1)
			written[:, j] = c[i, 1] == addr[:, j]
			true[:, j] = written[:, j] & (c[i, 2] > 0)
	return written, true


def decode(true):
	"""The antagonist decode of the 4 banks, 0.5 = no change."""
	w = true.reshape(len(true), 4, -1)
	h = w.shape[2] // 2
	return 0.5 + (w[:, :, :h].sum(2) - w[:, :, h:].sum(2)) / w.shape[2]


def record(run, controller, jitter, flights, seed):
	import ram_controller as rc
	from wnn.control_bench.teacher_free import run_setup as S
	p = S.train_evaluator(run).packed_train_config()
	p.collective_jitter = jitter
	return {k: np.asarray(v) for k, v in rc.sample_imitation_records(controller, p, flights, seed, False).items() if k in ("features", "thermo", "decoded", "command", "episode")}


def reads(bits, conns, cells, late):
	addr = addresses(bits[late], conns)
	written, true = lookup(cells, addr)
	distinct = [np.unique(addr[:, j]) for j in range(addr.shape[1])]
	return addr, written, true, dict(written_share=float(written.mean()), true_share=float(true.mean()), distinct_cells=int(sum(map(len, distinct))), by_bank={b: float(written.reshape(len(written), 4, -1)[:, m].mean()) for m, b in enumerate(BANKS)})


def main():
	from wnn.control.feature_layout import feature_names
	from wnn.control_bench.mismatch import plan
	from wnn.control_bench.teacher_free import run_setup as S
	from wnn.control_bench.teacher_free.val_gate import trained_genome
	from wnn.io import research_yaml as ry
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--story", required=True)
	ap.add_argument("--seed", type=int, required=True)
	ap.add_argument("--out", required=True)
	ap.add_argument("--flights", type=int, default=32)
	o = ap.parse_args()
	npz = plan.artifact(plan.arm_of(o.story), o.seed)
	run = S.setup("r3b", o.seed, log=lambda *_: None, **S.inputs_of(npz))
	run.ec0 = dc.replace(run.ec0, train_mass_jitter=0.38, steps_per_episode=STEPS)
	cells = np.load(npz)["output_cells"].astype(np.int64)
	conns = np.array(trained_genome(run, npz)[0].to_connections()[1]).reshape(256, -1)
	names, thr = feature_names(run.spec), np.asarray(run.thresholds, float)
	k, at = len(thr) // len(names), names.index("coll_cmd") * (len(thr) // len(names))
	controller = S.build(run, output_cells=[tuple(map(int, x)) for x in cells])
	wired = ((conns >= at) & (conns < at + k)).any(1).reshape(4, -1).mean(1)
	out = dict(story=o.story, seed=o.seed, cuts=thr[at:at + k].tolist(), neurons_wired_to_coll_cmd={b: float(w) for b, w in zip(BANKS, wired, strict=True)})
	for name, jitter in (("with", 0.1), ("without", NO_ERROR)):
		d = record(run, controller, jitter, o.flights, EPISODE_SEED + o.seed)
		e = d["episode"]
		first = np.r_[0, np.flatnonzero(np.diff(e)) + 1]
		t = (np.arange(len(e)) - np.repeat(first, np.diff(np.r_[first, len(e)]))) * STEPS * 1e-3 * o.flights / len(e)
		late, bits = t >= LATE, d["thermo"].reshape(len(e), -1).astype(bool)
		_, _, true, out[name] = reads(bits, conns, cells, late)
		out[name]["decode_check"] = float(np.abs(decode(true) - d["decoded"][late]).max())
		out[name]["coll_cmd_values"] = int(len(np.unique(d["features"][:, names.index("coll_cmd")])))
		shown = {}
		for i in range(k + 1):   # the same states, another shown interval
			b = bits.copy()
			b[:, at:at + k] = np.arange(k) < i
			_, _, tr, r = reads(b, conns, cells, late)
			dv = decode(tr) - 0.5
			shown[i] = dict(r, mean_push={x: float(dv[:, m].mean()) for m, x in enumerate(BANKS)}, push_size={x: float(np.abs(dv[:, m]).mean()) for m, x in enumerate(BANKS)})
		out[name]["shown"] = shown
	os.makedirs(o.out, exist_ok=True)
	ry.dump(out, os.path.join(o.out, f"{o.story}_s{o.seed}.yaml"))
	print(f"[ctrl213] cells {o.story} s{o.seed}: " + " | ".join(f"{n}: written {out[n]['written_share']:.4f} true {out[n]['true_share']:.4f} distinct {out[n]['distinct_cells']} check {out[n]['decode_check']:.1e} values {out[n]['coll_cmd_values']}" for n in ("with", "without")), flush=True)


if __name__ == "__main__":
	main()
