"""CTRL-222: the shares, the regressions and the one-thing-away differences of probes/error_split_flights.py's files, as one YAML (docs/ctrl222_error_split.md).

  python -m wnn.control_bench.probes.error_split_report --dir logs/controller/ctrl222 --out FILE.yaml
"""
import argparse
import glob
import os

import numpy as np

from wnn.control_bench.probes.error_split import PARTS, gain_lag
from wnn.io import research_yaml as ry

CAUSES = {"tilt_error": ("att_roll", "att_pitch"), "heading_error": ("att_yaw",), "speed_error": ("vel_x", "vel_y", "vel_z"), "centre_of_gravity": ("cog_x", "cog_y"), "uneven_motors": ("uneven_roll", "uneven_pitch")}


def shares(ms, scale: float) -> dict:
	"""ms (flights, parts, axes) of a signal: root mean square and the parts' shares (%) of the mean square, together and per axis; the parts' own size."""
	m = ms.mean(0)
	return dict(rms=scale * float(np.sqrt(m.sum())), axis_rms=(scale * np.sqrt(m.sum(0))).round(4).tolist(), axis_share_pct=(100 * m.sum(0) / m.sum()).round(1).tolist(),
		share_pct={p: round(float(100 * v / m.sum()), 1) for p, v in zip(PARTS, m.sum(1))}, size={p: round(float(scale * np.sqrt(v)), 4) for p, v in zip(PARTS, m.sum(1))},
		per_axis_share_pct={a: {p: round(float(100 * v / m[:, i].sum()), 1) for p, v in zip(PARTS, m[:, i])} for i, a in enumerate("xyz")})


def standing(mean, z) -> dict:
	"""The standing part: common to all flights against flight to flight, and what each cause explains (R2 lost when it is left out of a linear fit; the fit is in-sample)."""
	out, flights = {}, len(mean)
	fit = lambda names, y: float(1 - np.var(y - (X := np.column_stack([np.ones(flights)] + [z[n] for n in names])) @ np.linalg.lstsq(X, y, rcond=None)[0]) / np.var(y))  # noqa: E731
	every = [n for ns in CAUSES.values() for n in ns]
	for i, a in enumerate("xyz"):
		y = mean[:, i]
		full = fit(every, y)
		X = np.column_stack([np.ones(flights)] + [z[n] for n in every])
		out[a] = dict(common=round(float(y.mean()), 4), spread=round(float(y.std()), 4), common_share_pct=round(float(100 * y.mean() ** 2 / (y ** 2).mean()), 1), r2_all=round(full, 3),
			r2_alone={c: round(fit(ns, y), 3) for c, ns in CAUSES.items()}, r2_lost_without={c: round(full - fit([n for n in every if n not in ns], y), 3) for c, ns in CAUSES.items()},
			slope={n: round(float(v), 5) for n, v in zip(["none"] + every, np.linalg.lstsq(X, y, rcond=None)[0])})
	return out


def path(ratio, period: float) -> dict:
	mean = ratio.mean(0)
	gain, lag = gain_lag(mean, period)
	alike = np.abs(mean) ** 2 / (np.abs(ratio) ** 2).mean(0)
	return dict(gain=gain.round(3).tolist(), lag_s=lag.round(3).tolist(), alike_in_all_flights_pct=(100 * alike).round(1).tolist())


def one(f: str) -> dict:
	z = np.load(f)
	who, task, name = os.path.basename(f)[:-4].split("__")
	out = dict(who=who, task=task, flights=len(z["scored"]), lost=int(z["lost"]), scored_m=round(float(z["scored"].mean()), 4), scored_deg=round(float(z["angle"].mean()), 3),
		position=shares(z["pos_ms"], 1.0), tilt=shares(z["tilt_ms"], float(np.degrees(1))), standing_position=standing(z["pos_mean"], z), standing_tilt=standing(np.degrees(z["tilt_mean"]), z))
	total = {n: z[f"{n}_ms"].sum((1, 2)).mean() for n in ("pos", "tilt")}
	out["fast_share_pct_cut_half_and_2_hz"] = {n: [round(float(100 * z[f"{n}_fast_{c}"].mean() / total[n]), 1) for c in (0.5, 2.0)] for n in total}
	if task == "hold":
		out["first_5_s_share_of_whole_pct"] = round(float(100 * z["first_ms"].mean() / 2 / z["whole_ms"].mean()), 1)
	else:
		out["first_lap_over_all_laps"] = round(float(z["first_ms"].mean() / z["pos_ms"].sum((1, 2)).mean()), 2)
		out["path_position"], out["path_tilt"] = path(z["pos_ratio"], float(task)), path(z["tilt_ratio"], float(task))
	if len(z["checks"]):
		out["check_worst_relative_difference"] = [float(v) for v in np.nanmax(z["checks"][:, 2:], 0)]
	return out


def taken_away(d: str, who: str, task: str) -> dict:
	"""Paired by flight: the mean square with one thing away minus as flown, % of as flown, +- its standard error over the drones."""
	base, out = np.load(os.path.join(d, f"{who}__{task}__as_flown.npz")), {}
	for f in sorted(glob.glob(os.path.join(d, f"{who}__{task}__*.npz"))):
		name, z = os.path.basename(f)[:-4].split("__")[2], np.load(f)
		if name == "as_flown":
			continue
		row = dict(lost=int(z["lost"]), scored_m=round(float(z["scored"].mean()), 4), scored_deg=round(float(z["angle"].mean()), 3))
		pairs = {(a, b): i for i, (a, b) in enumerate(zip(base["drone"], base["flight"]))}
		at = [pairs.get(k, -1) for k in zip(z["drone"], z["flight"])]
		mine = np.array([i for i, j in enumerate(at) if j >= 0])
		ref = np.array([j for j in at if j >= 0])
		for n in ("pos", "tilt"):
			total = base[f"{n}_ms"][ref].sum((1, 2)).mean()
			for part, k in (("all", slice(None)), ("standing", [0]), ("path", [1, 2, 3]), ("slow", [4]), ("fast", [5])):
				diff = z[f"{n}_ms"][mine][:, k].sum((1, 2)) - base[f"{n}_ms"][ref][:, k].sum((1, 2))
				by = np.array([diff[z["drone"][mine] == u].mean() for u in np.unique(z["drone"][mine])])
				row[f"{n}_{part}"] = [round(float(100 * by.mean() / total), 1), round(float(100 * by.std(ddof=1) / np.sqrt(len(by)) / total), 1)]
		out[name] = row
	return dict(who=who, task=task, as_flown=dict(scored_m=round(float(base["scored"].mean()), 4), scored_deg=round(float(base["angle"].mean()), 3)), change_in_mean_square_pct_of_as_flown=out)


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--dir", required=True)
	ap.add_argument("--out", required=True)
	o = ap.parse_args()
	off = os.path.join(o.dir, "off")
	cells = sorted({tuple(os.path.basename(f).split("__")[:2]) for f in glob.glob(os.path.join(off, "*__as_flown.npz"))})
	ry.dump(dict(split="private", split_of=[one(f) for f in sorted(glob.glob(os.path.join(o.dir, "flights", "*.npz")))], taken_away=[taken_away(off, *c) for c in cells]), o.out)


if __name__ == "__main__":
	main()
