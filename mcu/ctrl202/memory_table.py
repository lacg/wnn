#!/usr/bin/env python3
"""CTRL-203: the flash bytes of every R3-B memory under each layout, written to mcu/ctrl202/r3b_memory.yaml.

Every layout is lossless: a memory is only counted after its tables decode back to the same 24-bit keys (RankEncoder and
PefEncoder check it), and mcu/ctrl202/host_replay.sh replays recorded flights through three of them.

  python mcu/ctrl202/memory_table.py --memory 187:1-9 --memory 190:1-9 --memory 196:1"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from r3b_model import exp, memory_path, r3b_model  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402

OUT = HERE / "r3b_memory.yaml"
FLOAT_BYTES = 4


def layouts(model) -> dict:
	"""{layout: {part: bytes}} of one memory."""
	o = model.onset
	wire = 1 if o["in_bits"] <= 256 else 2
	shared = {"wiring": wire * len(o["conn"]), "cuts": FLOAT_BYTES * len(model.thresholds)}
	out = {"plain": {"keys": 4 * len(o["keys"]) + 4 * len(o["off"]), **shared}}
	out["pef64"] = {"keys": exp.encode_keys(o, "pef64", model).nbytes(), **shared}
	for fmt in ("rank", "rank_small"):
		parts = {k[len("wnn_rk_"):]: v for k, v in exp.encode_keys(o, fmt, model).table_bytes().items()}
		cuts = sum(parts.pop(k) for k in ("src", "cut_off", "cuts"))
		wiring = sum(parts.pop(k) for k in list(parts) if k.startswith("wire") or k == "weights")
		out[fmt] = {"keys": sum(parts.values()), "wiring": wiring, "cuts": cuts}
	return out


def one(story: str, seed: int) -> dict:
	model = r3b_model(memory_path(story, seed), seed)
	o = model.onset
	return {"story": f"CTRL-{story}", "seed": seed, "neurons": o["neurons"], "bits": o["bits"], "input_bits": o["in_bits"],
	        "stored_true": o["n_true"], "stored_false": o["n_false"], "bytes": layouts(model)}


def seeds_of(text: str) -> range:
	lo, _, hi = text.partition("-")
	return range(int(lo), int(hi or lo) + 1)


def main():
	ap = argparse.ArgumentParser(description=__doc__)
	ap.add_argument("--memory", action="append", required=True)
	rows = []
	for m in ap.parse_args().memory:
		story, seeds = m.split(":")
		for s in seeds_of(seeds):
			rows.append(one(story, s))
			b = {k: round(sum(v.values()) / 1024, 1) for k, v in rows[-1]["bytes"].items()}
			print(f"CTRL-{story} s{s}: {rows[-1]['stored_true']} TRUE, {rows[-1]['stored_false']} FALSE, KB {b}", flush=True)
	ry.dump(rows, OUT, sort_keys=False)


if __name__ == "__main__":
	main()
