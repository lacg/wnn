"""CTRL-172 gate G-H1a (prereg §7, review (f)2): on the FROZEN commit, the production scorer re-scores every H1 row and
must reproduce the standard all-in caches bit for bit; the H1 read is then NOT taken from the caches but re-flown
through the stack (score.py, gated per unit by G-H1b = stack == scorer). Together: stack H1 == the caches.

  PYTHONPATH=src <venv-crazyflow>/bin/python -m wnn.control_bench.crossflow.gh1 <spec> [--controllers k] [--tasks t]

  hold     long_score.score(k, all, 10) per-unit array == <allin_data>/<k>__all+pos-…__10s.npz `units`, every column
           the cache has (np.array_equal, NaN == NaN)
  figure-8 track.compute(k, all, T, laps) == the track cache: track.reproduce_diff (every field but the timing /
           wheel stamps)
  mpcofB88 THE comparator is built in Python from the ABI-109 probe kwargs, while its caches come from the cargo probe
           (rowb). Its G-H1a IS G-B88 (gb88.py): the probe re-run reproduces the standard B88 cache AND the Python-built
           B88 trace == the probe's B88 trace, bit for bit. Run with WNN_CTRL_PYTHON = this (Crazyflow) venv.

A pass writes <out>/gates/GH1a__<k>__<task>.yaml {ok: true}; a failure writes {ok: false, why} and exits 2.
"""
import argparse
import os

os.environ["WNN_CONTROLLER_GPU_EVAL"] = "0"
import numpy as np  # noqa: E402

from wnn.control_bench.crossflow.score import MELLINGER, commit  # noqa: E402
from wnn.control_bench.crossflow.stack_call import set_pos_sensor  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402


def hold_gate(k: str, seconds: float) -> str:
	from wnn.control_bench.scoring import allin as AL
	from wnn.control_bench.scoring import long_score as L
	cache = AL.base(k, seconds) + ".npz"
	if not os.path.exists(cache):
		return f"no standard cache {cache}"
	old = np.load(cache, allow_pickle=True)["units"]
	_, _, _, new = L.score(k, "all", seconds)
	new = np.asarray(new, dtype=np.float64)
	if new.shape[0] != old.shape[0] or not np.array_equal(new[:, : old.shape[1]], old, equal_nan=True):
		bad = np.argwhere(~((new[:, : old.shape[1]] == old) | (np.isnan(old) & np.isnan(new[:, : old.shape[1]]))))
		return f"hold re-score != {os.path.basename(cache)} at (unit row, column) {bad[:3].tolist()}"
	return ""


def track_gate(k: str, T: float, laps: float, ai: str) -> str:
	from wnn.control_bench.scoring import track as TR
	att, own, out = TR._resolve(k, "all", T, None, ai, None)
	if not ry.exists(out):
		return f"no standard cache {out}"
	diff = TR.reproduce_diff(ry.load(out), TR.compute(k, "all", T, laps, None, ai, att, own))
	return "" if not diff else f"track re-score != {os.path.basename(out)}: {diff[:3]}"


def gate(spec, k: str, tn: str) -> str:
	t = spec["tasks"][tn]
	if k == "mpcofB88":
		from wnn.control_bench.crossflow import gb88
		return gb88.gate(t, os.path.join(spec["out"], "gates"))
	ai = spec.get("alt_integral", {}).get(k, "off")
	if t["kind"] == "hold":
		return hold_gate(k, float(t["seconds"]))
	return track_gate(k, float(t["T"]), float(t["laps"]), ai)


def main():
	ap = argparse.ArgumentParser(prog="crossflow.gh1")
	ap.add_argument("spec")
	ap.add_argument("--controllers", default=None)
	ap.add_argument("--tasks", default=None)
	o = ap.parse_args()
	spec = ry.load(o.spec)
	set_pos_sensor(str(spec.get("pos_sensor", "")))
	gates = os.path.join(spec["out"], "gates")
	os.makedirs(gates, exist_ok=True)
	pick = lambda arg, all_: list(all_) if arg is None else arg.split(",")
	rc = 0
	for k in pick(o.controllers, spec["controllers"]):
		if k == MELLINGER:   # flies through the pid passenger stack: pid's G-H1a covers it (score.fly_cell)
			continue
		for tn in pick(o.tasks, spec["tasks"]):
			why = gate(spec, k, tn)
			ry.dump({"ok": not why, "controller": k, "task": tn, "why": why or None, "commit": commit()},
			        os.path.join(gates, f"GH1a__{k}__{tn}.yaml"))
			print(f"[ctrl172 G-H1a] {k} {tn}: {'PASS' if not why else 'FAIL ' + why}", flush=True)
			rc = rc or (0 if not why else 2)
	raise SystemExit(rc)


if __name__ == "__main__":
	main()
