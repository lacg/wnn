"""CTRL-213 (docs/ctrl213_hold_tilt_no_thrust_error.md): why R3-B holds less level without its random thrust error. REPORT-ONLY, no TEST or VAL drone.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.mismatch.thrust_error_probe --story ctrl190 --seed 1 --out DIR [--core-only] [--gate]

The error enters twice: as the thrust the policy starts from, and as its constant input `coll_cmd`. Here the two are set apart. Flown: the call's
ep_collective_frac. Shown: the cuts of `coll_cmd` are pushed to -+BIG so the input always reads one chosen interval. Everything else is the captured
all-in scorer call. One npz per memory: per condition a (flights, STATS) array, flights = drones x flights in order, plus the flights' draws.
"""
import argparse
import copy
import dataclasses as dc
import os
import time

import numpy as np

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")

UNITS = tuple(range(99770001, 99770036))
REPORT_ONLY = range(99990101, 99990401)
CELL, SECONDS, CORE, SWEEP, CHUNK = "all", 10.0, 100, 40, 20
FIXED = (-10.0, -5.0, -2.0, -0.1, 0.0, 0.1, 2.0, 5.0, 10.0)   # % of the hover command
BIG = 1e9
ROW, DT, WINDOW = 37, 1e-3, 8000                    # track_trace.rs TRACE_ROW; the scorer's hold window = steps after 8 s
SECOND = tuple(f"tilt_{i}s" for i in range(10))
STATS = ("tilt", "lean", "osc", "low", "mid", "high", "hz", "roll_rms", "pitch_rms", "lean_x", "lean_y", "height", "sideways", "thrust", "thrust_sd", "steps", "not_stable") + SECOND


def interval_of(cuts, value) -> int:
	"""Which of the len(cuts) + 1 intervals the policy reads `value` in (a bit is on above its cut)."""
	return int(np.searchsorted(np.asarray(cuts, dtype=np.float32), np.float32(value), side="left"))


def pinned(cuts, interval: int) -> list:
	"""Cuts that read as `interval` whatever the value is."""
	return [-BIG if i < interval else BIG for i in range(len(cuts))]


def tilt_vector(q):
	"""(x, y) of the thrust axis in the world frame, from the true quaternion (w, x, y, z), and the tilt from the vertical, deg."""
	w, x, y, z = q.T
	v = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x)], 1)
	return np.degrees(v), np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))


def bands(v):
	"""rms of a (n, 2) signal around its mean under 1, 1 to 10 and over 10 Hz (Parseval on the plain transform)."""
	n = len(v)
	p = (np.abs(np.fft.rfft(v - v.mean(0), axis=0)) ** 2).sum(1) * 2 / n ** 2
	f = np.fft.rfftfreq(n, DT)
	return [float(np.sqrt(p[m].sum())) for m in (f < 1, (f >= 1) & (f < 10), f >= 10)]


def main_frequency(v) -> float:
	"""The strongest line between 1 and 8 Hz."""
	p = (np.abs(np.fft.rfft((v - v.mean(0)) * np.hanning(len(v))[:, None], axis=0)) ** 2).sum(1)
	f = np.fft.rfftfreq(len(v), DT)
	return float(f[np.argmax(p * ((f >= 1) & (f <= 8)))])


def flight(r) -> list:
	"""STATS of one flight's trace rows; NaN for what a diverged flight did not reach."""
	v, tilt = tilt_vector(r[:, 24:28])
	secs = [float(tilt[i * 1000:(i + 1) * 1000].mean()) if len(tilt) >= (i + 1) * 1000 else np.nan for i in range(10)]
	if len(r) < int(SECONDS / DT):
		return [np.nan] * 15 + [len(r), 1.0] + secs
	w, e = v[WINDOW:], r[WINDOW:, 13:16]
	rates = np.degrees(np.diff(r[WINDOW:, 28:30], axis=0) / DT)
	m = w.mean(0)
	return [float(tilt[WINDOW:].mean()), float(np.hypot(*m)), float(np.sqrt(((w - m) ** 2).sum(1).mean())), *bands(w), main_frequency(v[4000:]),
		*np.sqrt((rates ** 2).mean(0)), *m, float(e[:, 2].mean()), float(np.hypot(e[:, 0], e[:, 1]).mean()),
		float((r[WINDOW:, 30] + r[WINDOW:, 16]).mean()), float(r[WINDOW:, 16].std()), len(r), float(r[0, 36])] + secs


class Prober:
	"""One memory: flies chosen flights of a drone with a chosen error and a chosen shown interval."""
	def __init__(self, story: str, seed: int):
		from wnn.control.feature_layout import feature_names
		from wnn.control_bench.mismatch import plan
		from wnn.control_bench.teacher_free.test_read import teacher_free
		self.pc = teacher_free(argparse.Namespace(arm="r3b", seed=seed, artifact=plan.artifact(plan.arm_of(story), seed)))
		names, thr = feature_names(self.pc.spec), np.asarray(self.pc.thr, dtype=float)
		self.k, self.at = len(thr) // len(names), names.index("coll_cmd")
		self.spare = names.index("tgt_r")
		self.cuts = thr[self.at * self.k:(self.at + 1) * self.k]
		af = self.pc.ec0.airframe
		self.hover = float(np.sqrt(af.mass * af.gravity / (4 * af.k_thrust)))
		self.calls = {}

	def interval(self, error: float) -> int:
		return interval_of(self.cuts, self.hover * (1 + error))

	def split_input(self, shown: tuple):
		"""The memory with its thrust neurons reading `coll_cmd` as shown[0] and all others as shown[1]: their wires go to the row of tgt_r, a constant no neuron reads."""
		thr, genome, a, b = list(self.pc.thr), copy.copy(self.pc.genome), self.at * self.k, self.spare * self.k
		if any(b <= w < b + self.k for s in genome.output_sampled for w in s):
			raise SystemExit("thrust_error_probe: tgt_r is read")
		thrust = len(genome.output_sampled) // 4
		genome.output_sampled = [[w - a + b if i < thrust and a <= w < a + self.k else w for w in s] for i, s in enumerate(genome.output_sampled)]
		thr[b:b + self.k], thr[a:a + self.k] = pinned(self.cuts, shown[0]), pinned(self.cuts, shown[1])
		return dc.replace(self.pc, thr=thr, genome=genome)

	def call(self, unit: int, shown):
		"""The captured scorer call of a drone; shown None = the policy's own cuts, an int = one pinned interval, a pair = split_input."""
		from wnn.control_bench.crossflow import stack_call as SC
		if (unit, shown) not in self.calls:
			thr = list(self.pc.thr)
			if isinstance(shown, int):
				thr[self.at * self.k:(self.at + 1) * self.k] = pinned(self.cuts, shown)
			pc = self.split_input(shown) if isinstance(shown, tuple) else dc.replace(self.pc, thr=thr)
			self.calls[unit, shown] = SC.wnn_call("probe", CELL, SC.Task("hold", SECONDS), unit, published=lambda _: pc)
		return self.calls[unit, shown]

	def draws(self, unit: int) -> dict:
		from wnn.control_bench.scoring.gates import bound
		c = self.call(unit, None)
		b = bound(c.real, c.args, c.kwargs)
		return dict(error=np.array(b["ep_collective_frac"], float), mass=np.array(b["ep_mass"]) / b["anchor_mass"], wear=float(np.mean(b["dist_motor_asym"])), weakest=float(min(b["dist_motor_asym"])))

	def fly(self, unit: int, errors, shown, episodes) -> np.ndarray:
		"""STATS of `episodes` (in that order). errors: one value per flight of the drone; shown: None, or one interval per flight."""
		out = np.full((len(episodes), len(STATS)), np.nan)
		groups = {None: list(range(len(episodes)))} if shown is None else {s: [i for i, e in enumerate(episodes) if shown[e] == s] for s in sorted({shown[e] for e in episodes})}
		for s, places in groups.items():
			c = self.call(unit, s)
			for i in range(0, len(places), CHUNK):
				part, rows = places[i:i + CHUNK], []
				c.real(*c.args, **{**c.kwargs, "ep_collective_frac": [float(x) for x in errors], "track_trace_out": rows, "track_trace_eps": [int(episodes[p]) for p in part], "track_trace_only": True})
				t = np.array(rows).reshape(-1, ROW)
				del rows
				for p in part:
					out[p] = flight(t[t[:, 1] == episodes[p]])
		return out


def refuse_used(units, val, train) -> None:
	bad = [u for u in units if u in REPORT_ONLY or u in val or u in train]
	if bad:
		raise SystemExit(f"thrust_error_probe: {bad} are TEST, VAL or training seeds")


def check_units(tag: str, a, units=UNITS) -> None:
	from wnn.control_bench.registry import run_log
	from wnn.control.val_units import _pools
	from wnn.control_bench.scoring.published import UNITS as TEST
	from wnn.seeds import resolve_seed_set
	s = resolve_seed_set(base=a.base_seed, run_index=0, train=a.train_seed, test=a.test_seed, val=a.val_seed)
	val = run_log.val_units(tag)
	refuse_used(units, val, (s.train, s.test, s.val))
	if _pools(units, a.num_eval_folds) & _pools([*TEST, *val, s.train, s.test], a.num_eval_folds):
		raise SystemExit("thrust_error_probe: an episode pool is shared with TEST, VAL or training")


def gate(p: Prober, unit: int) -> None:
	"""The traced tilt == the standard attitude reader's; a pinned interval that is the true one changes nothing."""
	from wnn.control_bench.scoring import level_attitude as LA
	d, c, eps = p.draws(unit), p.call(unit, None), list(range(CORE))
	a = p.fly(unit, d["error"], None, eps)
	std = LA.window(LA.fly(c, False, 10000), LA.fly(c, False, 8000), 10000, 8000)["tilt"]
	b = p.fly(unit, d["error"], [p.interval(e) for e in d["error"]], eps)
	s = p.fly(unit, d["error"], [(p.interval(e),) * 2 for e in d["error"]], eps)
	same = np.array_equal(a, b, equal_nan=True) and np.array_equal(a, s, equal_nan=True)
	print(f"[ctrl213] GATE u{unit}: traced tilt {np.nanmean(a[:, 0]):.6f}, standard reader {std:.6f}; pinned to the true interval: {'IDENTICAL' if same else 'DIFFERENT'}", flush=True)
	if not same or abs(np.nanmean(a[:, 0]) - std) > 1e-4:
		raise SystemExit(2)


def conditions(p: Prober, d: dict, core_only: bool) -> dict:
	"""name -> (errors, shown, flights)."""
	true, zero = [p.interval(e) for e in d["error"]], np.zeros(CORE)
	centre, all_, some = p.interval(0.0), list(range(CORE)), list(range(SWEEP))
	out = {"A": (d["error"], None, all_), "B": (zero, None, all_), "C": (d["error"], [centre] * CORE, all_), "D": (zero, true, all_)}
	if not core_only:
		out |= {f"fixed_{x:g}": (np.full(CORE, x / 100), None, some) for x in FIXED if x != 0}
		out |= {f"flown_{x:g}": (np.full(CORE, x / 100), [centre] * CORE, some) for x in FIXED if abs(x) >= 2}
		out |= {f"shown_{i}": (zero, [i] * CORE, some) for i in range(p.k + 1)}
	return out


def by_bank(p: Prober, d: dict) -> dict:
	"""The error flown; only the thrust neurons (E), or only the others (F), are shown zero."""
	true, zero, all_ = [p.interval(e) for e in d["error"]], p.interval(0.0), list(range(CORE))
	return {"E": (d["error"], [(zero, t) for t in true], all_), "F": (d["error"], [(t, zero) for t in true], all_)}


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--story", required=True)
	ap.add_argument("--seed", type=int, required=True)
	ap.add_argument("--out", required=True)
	ap.add_argument("--core-only", action="store_true")
	ap.add_argument("--gate", action="store_true")
	ap.add_argument("--banks", action="store_true", help="conditions E and F only")
	o = ap.parse_args()
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("thrust_error_probe: set ALLIN_POS_SENSOR=mocap (the standard read)")
	p, t0 = Prober(o.story, o.seed), time.time()
	check_units(p.pc.tag, p.pc.a)
	if o.gate:
		return gate(p, UNITS[0])
	path = os.path.join(o.out, f"{o.story}_s{o.seed}" + ("__banks" if o.banks else "") + ".npz")
	if os.path.exists(path):
		raise SystemExit(f"thrust_error_probe: {path} exists")
	found, draws = {}, []
	for u in UNITS:
		d = p.draws(u)
		draws.append(d)
		for name, (errors, shown, eps) in (by_bank(p, d) if o.banks else conditions(p, d, o.core_only)).items():
			found.setdefault(name, []).append(p.fly(u, errors, shown, eps))
		p.calls.clear()
	per = lambda k: np.array([d[k] for d in draws])  # noqa: E731
	np.savez(path, stats=STATS, units=UNITS, cuts=p.cuts, hover=p.hover, error=per("error"), mass=per("mass"), wear=per("wear"), weakest=per("weakest"), **{f"c_{k}": np.stack(v) for k, v in found.items()})
	tilt = {k: float(np.nanmean(np.stack(found[k])[:, :, 0])) for k in ("EF" if o.banks else "ABCD")}
	print(f"[ctrl213] {o.story} s{o.seed}: tilt " + " ".join(f"{k} {v:.4f}" for k, v in tilt.items()) + f" | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
	main()
