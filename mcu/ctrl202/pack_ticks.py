"""CTRL-202: tick_rec.rs rows (96 f64) -> the packed ticks mcu/ctrl202/replay.c reads: n_episodes, then per episode
n_ticks, the head and the ticks. Every f32 was widened exactly by the recorder, so the narrowing here is checked exact."""
import argparse
from pathlib import Path

import numpy as np

F = "<f4"
WNN_HEAD = np.dtype([("q0", F, 4), ("yaw0", F), ("anchor", F)])
WNN = np.dtype([("in", F, 21), ("decision", "<u4"), ("fired", "<u4", 8), ("sp", F, 4), ("pwm", F, 4), ("feats", F, 37)])
RIVAL_HEAD = np.dtype([("q0", F, 4)])
RIVAL = np.dtype([("gyro", F, 3), ("q", F, 4), ("applied", F, 4), ("alt", F, 2), ("xy", F, 4), ("track", "<u4"),
                  ("law", "<f8", 6), ("label", "<f8", 4), ("target", F, 3), ("pwm", F, 4), ("alt_shaped", F)])


def exact(x, dtype):
	y = x.astype(dtype)
	if not np.array_equal(y.astype(np.float64), x, equal_nan=True):
		raise SystemExit(f"a recorded value is not a {dtype}")
	return y


def wnn_rows(a):
	out = np.zeros(len(a), WNN)
	out["in"] = exact(a[:, 1:22], F)
	out["decision"], out["fired"] = a[:, 22], a[:, 23:31]
	out["sp"], out["pwm"] = exact(a[:, 31:35], F), exact(a[:, 35:39], F)
	if not np.all(a[:, 39] == 37):
		raise SystemExit("expected 37 features")
	out["feats"] = exact(a[:, 40:77], F)
	return out


def rival_rows(a):
	out = np.zeros(len(a), RIVAL)
	for name, lo, hi in (("gyro", 1, 4), ("q", 7, 11), ("applied", 11, 15), ("alt", 15, 17), ("xy", 17, 21), ("target", 28, 31), ("pwm", 35, 39)):
		out[name] = exact(a[:, lo:hi], F)
	out["track"], out["law"], out["label"], out["alt_shaped"] = a[:, 21], a[:, 22:28], a[:, 31:35], exact(a[:, 39], F)
	return out


def pack(files, out: Path):
	"""Every episode of `files`; an R3-B file may open with its calibration flight (rival rows): skipped."""
	kind = None
	blobs = []
	for f in files:
		a = np.fromfile(f).reshape(-1, 96)
		starts = np.flatnonzero(np.isin(a[:, 0], (0, 2)))
		here = 0 if np.any(a[:, 0] == 0) else 2
		kind = here if kind is None else kind
		for s, e in zip(starts, [*starts[1:], len(a)]):
			if a[s, 0] != kind:
				continue
			head = np.zeros(1, WNN_HEAD if kind == 0 else RIVAL_HEAD)
			head["q0"] = exact(a[s, 2:6], F)
			if kind == 0:
				head["yaw0"], head["anchor"] = exact(a[s, 6:7], F), exact(a[s, 7:8], F)
			rows = (wnn_rows if kind == 0 else rival_rows)(a[s + 1:e])
			blobs += [np.uint32(len(rows)).tobytes(), head.tobytes(), rows.tobytes()]
	out.write_bytes(np.uint32(len(blobs) // 3).tobytes() + b"".join(blobs))
	print(f"{out.name}: {len(blobs) // 3} episodes, {out.stat().st_size / 1e6:.0f} MB")


def flip_ticks(source: Path, out: Path, ticks: int = 2000):
	"""A made-up worst case for the rank lookup: every input jumps between +100 and -100 at every decision, so nearly
	every cut is crossed every time. Not a flight: the comparison counts of this replay mean nothing."""
	raw = source.read_bytes()
	rows = np.frombuffer(raw, WNN, ticks, 8 + WNN_HEAD.itemsize).copy()
	rows["in"] = np.where((np.arange(ticks) // 10 % 2 == 0)[:, None], 100.0, -100.0)
	out.write_bytes(np.uint32(1).tobytes() + np.uint32(ticks).tobytes() + raw[8:8 + WNN_HEAD.itemsize] + rows.tobytes())


def main():
	ap = argparse.ArgumentParser(description=__doc__)
	ap.add_argument("--ticks", type=Path, required=True)
	ap.add_argument("--rival", type=Path, required=True, help="the flights from the starts (record_ticks.py --starts)")
	ap.add_argument("--out", type=Path, required=True)
	o = ap.parse_args()
	o.out.mkdir(parents=True, exist_ok=True)
	for name in sorted({f.name.rsplit("_u", 1)[0] for f in o.ticks.glob("*.f64")}):
		pack(sorted(o.ticks.glob(f"{name}_u*.f64")), o.out / f"{name}.bin")
	for f in sorted(o.rival.glob("*.f64")):
		pack([f], o.out / f"{f.stem}.bin")
	for f in sorted(o.out.glob("r3b*_hold.bin")):
		flip_ticks(f, o.out / f.name.replace("_hold", "_flip"))


if __name__ == "__main__":
	main()
