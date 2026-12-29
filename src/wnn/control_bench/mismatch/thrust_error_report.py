"""CTRL-213's numbers from the probe's files (docs/ctrl213_hold_tilt_no_thrust_error.md section 3). Reads files only.
  python -m wnn.control_bench.mismatch.thrust_error_report DIR OUT.yaml      DIR holds flights/ and cells/"""
import sys
from pathlib import Path

import numpy as np

from wnn.io import research_yaml as ry

ROUTES = {"effect (B - A)": ("B", "A"), "input, thrust error on (C - A)": ("C", "A"), "input, thrust error off (B - D)": ("B", "D"),
	"thrust, shown zero (B - C)": ("B", "C"), "thrust, shown random (D - A)": ("D", "A")}
ERROR_RANGE = 0.1


def interval_weights(cuts, hover) -> np.ndarray:
	"""Share of a uniform +-10 % error that falls in each interval."""
	edges = np.clip(np.r_[-np.inf, np.asarray(cuts) / hover - 1, np.inf], -ERROR_RANGE, ERROR_RANGE)
	return np.diff(edges) / (2 * ERROR_RANGE)


def drone_interval(x, seed=0, n=4000) -> tuple:
	"""Mean of a (drones, flights) array and its 95 % interval by resampling drones."""
	m = np.nanmean(x, axis=1)
	b = np.nanmean(m[np.random.default_rng(seed).integers(0, len(m), (n, len(m)))], axis=1)
	return float(np.nanmean(m)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def trimmed(x, share=0.05) -> float:
	"""Mean without the `share` largest |differences|."""
	x = x[np.isfinite(x)]
	return float(np.sort(x)[np.argsort(np.abs(np.sort(x)))[: int(round(len(x) * (1 - share)))]].mean())


class Memory:
	def __init__(self, path: Path):
		z = np.load(path)
		self.name, self.stats = path.stem, [str(s) for s in z["stats"]]
		self.cond = {k[2:]: z[k] for k in z.files if k.startswith("c_")}
		extra = path.with_name(path.stem + "__banks.npz")
		if extra.exists():
			b = np.load(extra)
			self.cond |= {k[2:]: b[k] for k in b.files if k.startswith("c_")}
		self.cuts, self.hover, self.error, self.mass, self.wear = z["cuts"], float(z["hover"]), z["error"], z["mass"], z["wear"]

	def get(self, cond, stat="tilt"):
		return self.cond[cond][:, :, self.stats.index(stat)]

	def needed(self):
		"""The command this flight's mass and wear need, against the nominal hover command, minus 1."""
		return np.sqrt(self.mass / self.wear[:, None]) - 1

	def core(self) -> dict:
		out = {"tilt": {c: float(np.nanmean(self.get(c))) for c in "ABCD"}, "routes": {}}
		for name, (x, y) in ROUTES.items():
			d = self.get(x) - self.get(y)
			out["routes"][name] = dict(zip(("mean", "low", "high"), drone_interval(d), strict=True))
		d = self.get("B") - self.get("A")
		out["effect"] = dict(flights_worse=float((d[np.isfinite(d)] > 0).mean()), median=float(np.nanmedian(d)), without_largest_5pc=trimmed(d.ravel()), drones_worse=int((np.nanmean(d, 1) > 0).sum()))
		out["parts"] = {s: {c: float(np.nanmean(self.get(c, s))) for c in "ABCD"} for s in self.stats[1:]}
		return out

	def banks(self) -> dict:
		"""The shown zero given to the thrust neurons only (E) or to all others only (F), against the standard A."""
		return {name: dict(zip(("mean", "low", "high"), drone_interval(self.get(c) - self.get("A")), strict=True)) for name, c in (("thrust neurons (E - A)", "E"), ("other neurons (F - A)", "F"), ("all (C - A)", "C"))}

	def shown(self) -> dict:
		k, w = len(self.cuts) + 1, interval_weights(self.cuts, self.hover)
		t = np.array([np.nanmean(self.get(f"shown_{i}")) for i in range(k)])
		n = self.get("shown_0").shape[1]
		zero = int(np.searchsorted(self.cuts.astype(np.float32), np.float32(self.hover)))
		osc, lean = (np.array([np.nanmean(self.get(f"shown_{i}", s)) for i in range(k)]) for s in ("osc", "lean"))
		return dict(edges_pct=(100 * (self.cuts / self.hover - 1)).tolist(), weights=w.tolist(), tilt=t.tolist(), osc=osc.tolist(), lean=lean.tolist(), zero_interval=zero, zero_tilt=float(t[zero]),
			rank_of_zero=int((t < t[zero]).sum()) + 1, weighted_mean=float(t @ w), random_shown=float(np.nanmean(self.get("D")[:, :n])), standard_same_flights=float(np.nanmean(self.get("A")[:, :n])))

	def sweep(self) -> dict:
		out = {}
		for kind in ("fixed", "flown"):
			names = sorted((c for c in self.cond if c.startswith(kind)), key=lambda c: float(c.split("_")[1]))
			n = self.get(names[0]).shape[1]
			out[kind] = {float(c.split("_")[1]): float(np.nanmean(self.get(c))) for c in names} | {0.0: float(np.nanmean(self.get("B")[:, :n]))}
			out[kind] = dict(sorted(out[kind].items()))
		return out

	def mismatch(self) -> dict:
		"""Tilt against needed - start command; condition C flies the random error with the input held at zero, so only the thrust varies."""
		r = 100 * (self.needed() - self.error)
		edges = [-100, -20, -10, -5, 5, 10, 20, 30, 200]
		t, b = self.get("C"), self.get("B")
		ok = np.isfinite(t) & np.isfinite(b)
		out = {"needed_minus_start_pct": edges, "flights": [], "tilt_C": [], "tilt_B_same_flights": []}
		for lo, hi in zip(edges[:-1], edges[1:], strict=True):
			m = ok & (r >= lo) & (r < hi)
			out["flights"].append(int(m.sum()))
			out["tilt_C"].append(float(t[m].mean()) if m.any() else None)
			out["tilt_B_same_flights"].append(float(b[m].mean()) if m.any() else None)
		gain = (np.abs(100 * self.needed()) - np.abs(r))[ok]
		out["corr_of_paired_change_with_mismatch_removed"] = float(np.corrcoef(gain, (t - b)[ok])[0, 1])
		return out


def cells(path: Path) -> dict:
	c = ry.load(path)
	return dict(wired=c["neurons_wired_to_coll_cmd"], **{f"{k}_{w}": c[w][k] for w in ("with", "without") for k in ("written_share", "distinct_cells")})


def main():
	out, top = {}, Path(sys.argv[1])
	for f in sorted(p for p in (top / "flights").glob("*.npz") if not p.stem.endswith("__banks")):
		m = Memory(f)
		out[m.name] = dict(core=m.core(), mismatch=m.mismatch(), cells=cells(top / "cells" / f"{f.stem}.yaml"))
		if "shown_0" in m.cond:
			out[m.name] |= dict(shown=m.shown(), sweep=m.sweep())
		if "E" in m.cond:
			out[m.name]["banks"] = m.banks()
	ry.dump(out, sys.argv[2])
	print(f"[ctrl213] {len(out)} memories -> {sys.argv[2]}")


if __name__ == "__main__":
	main()
