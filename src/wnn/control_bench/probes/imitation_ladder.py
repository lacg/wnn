"""CTRL-154 P1 + P5: the imitation ladder and the per-bank command-vs-label read of a published student.
REPORT-ONLY. The ONE Rust path is ram_controller.sample_imitation_records (ABI 100, controller/imitation_records.rs):
the trained student's DAgger rollout on the run's training plant (cells read, never written), per DECISION step:
features, thermometer bits, the bank-space label, the student's raw decode, the trainer's decode target for the label,
the student's COMMAND (held setpoint, delta accumulator included) and the per-neuron majority (aliasing-floor) decode.
Python only fits / scores the records.

Regimes (probes/fsn_records.regime_ec): 'hold' (hover, 10 s) and figure periods (e.g. 3.5 s). Modes: 'teacher' (the
teacher flies: BC states) and 'own' (the student flies: its own states).

P1 (decode space, per bank T/p/q/r; MAE and R2 against the trainer's target):
  const = the target's mean (spread) | RAM = the student's decode | majority = the aliasing floor of ANY memoryless lookup
  on these address functions (fitted on the same records: optimistic) | ridge_raw / ridge_thermo = a linear policy on the
  raw features / on the thermometer bits, fitted on the first half of the episodes, scored on the second half;
  + conflict-cell rate, minority-sample fraction, mean visits per visited cell.
P5 (own states, the label's units): command vs label per bank — MAE, R2, OLS slope of command on label, the transfer
  command / label at < 0.5 Hz and in 1.5-3.5 Hz (gain, lag deg), and the share of the p-bank error power in 1.5-3 Hz.

  python -m wnn.control_bench.probes.imitation_ladder <k> ... [--regimes hold,3.5] [--eps 8] --out <file.yaml>
"""
import argparse

import numpy as np

from wnn.control_bench.probes import fsn_records as FR
from wnn.io import research_yaml as ry

BANKS = ("T", "p", "q", "r")
# CTRL-156 pre-check (ABI 101): the one-round vote-tally decode at these shares (percent) on the record set itself —
# 10 = the tracking base's --vote-share 0.1 (ms01), 50 = the plain majority (in-sample, optimistic like 'majority').
VOTE_SHARES = (10, 30, 50)
RIDGE = 1e-3


def records(pc, t, n_eps, seed, teacher_drives):
	from wnn.control import _accel as ra
	from wnn.control.evaluator import build_controller, controller_genome_from_arch, reference_packed_config
	from wnn.control_bench.probes.fsn_dependence import laps_for
	ec, steps = FR.regime_ec(pc, t, laps_for(t, 4.0, 30.0))
	g = controller_genome_from_arch(pc.genome, pc.spec, list(pc.thr))
	r = ra.sample_imitation_records(build_controller(g), reference_packed_config(ec), int(n_eps), int(seed), bool(teacher_drives),
	                               list(VOTE_SHARES))
	r = {k: (np.asarray(v) if not isinstance(v, float) else v) for k, v in r.items()}
	r["decision_dt"] = float(steps * float(pc.ec0.dt) / np.bincount(r["episode"]).max())
	return r


def mae_r2(pred, y):
	e = pred - y
	var = ((y - y.mean(0)) ** 2).mean(0)
	return np.abs(e).mean(0), 1.0 - (e ** 2).mean(0) / np.maximum(var, 1e-30)


def ridge_fit_predict(xtr, ytr, xte):
	A = np.hstack([xtr, np.ones((len(xtr), 1))])
	B = np.hstack([xte, np.ones((len(xte), 1))])
	w = np.linalg.solve(A.T @ A + RIDGE * len(A) * np.eye(A.shape[1]), A.T @ ytr)
	return np.clip(B @ w, 0.0, 1.0)


def per_bank(mae, r2):
	return {b: [round(float(mae[i]), 4), round(float(r2[i]), 3)] for i, b in enumerate(BANKS)}


def ladder(r):
	"""P1: {rung: {bank: [MAE, R2]}} in decode space (held-out half for the ridges)."""
	y = r["target"]
	half = r["episode"] >= np.median(np.unique(r["episode"]))
	out = {"const": per_bank(*mae_r2(np.broadcast_to(y.mean(0), y.shape), y)),
	       "RAM": per_bank(*mae_r2(r["decoded"], y)),
	       "majority": per_bank(*mae_r2(r["majority"], y))}
	for p in VOTE_SHARES:
		out[f"share{p}"] = per_bank(*mae_r2(r[f"share_{p}"], y))
	for name, x in (("ridge_raw", r["features"].astype(np.float64)), ("ridge_thermo", r["thermo"].astype(np.float64))):
		out[name] = per_bank(*mae_r2(ridge_fit_predict(x[~half], y[~half], x[half]), y[half]))
	out["RAM_heldout_half"] = per_bank(*mae_r2(r["decoded"][half], y[half]))
	out.update(conflict_rate=round(r["conflict_rate"], 4), minority_frac=round(r["minority_frac"], 4),
	           mean_visits=round(r["mean_visits"], 2), rows=int(len(y)))
	return out


def band_transfer(u, y, dt, lo, hi):
	"""Least-squares transfer u / y over the FFT bins in [lo, hi] Hz, summed over episodes: (gain, lag deg)."""
	num = den = 0.0
	for uu, yy in zip(u, y):
		U, Y = np.fft.rfft(uu - uu.mean()), np.fft.rfft(yy - yy.mean())
		f = np.fft.rfftfreq(len(uu), dt)
		s = (f >= lo) & (f <= hi)
		num = num + (U[s] * np.conj(Y[s])).sum()
		den = den + (np.abs(Y[s]) ** 2).sum()
	h = num / den
	return [round(float(abs(h)), 3), round(float(-np.degrees(np.angle(h))), 1)]


def band_share(e, dt, lo, hi):
	tot = part = 0.0
	for ee in e:
		P = np.abs(np.fft.rfft(ee - ee.mean())) ** 2
		f = np.fft.rfftfreq(len(ee), dt)
		tot += P[1:].sum()
		part += P[(f >= lo) & (f <= hi)].sum()
	return round(float(part / max(tot, 1e-30)), 3)


def by_episode(x, ep):
	return [x[ep == e] for e in np.unique(ep)]


def command_vs_label(r):
	"""P5: per bank, the student's command against the teacher's label on the same decision rows."""
	u, y, ep, dt = r["command"].astype(np.float64), r["label"].astype(np.float64), r["episode"], r["decision_dt"]
	mae, r2 = mae_r2(u, y)
	out = {}
	for i, b in enumerate(BANKS):
		slope = float(np.polyfit(y[:, i], u[:, i], 1)[0]) if y[:, i].std() > 0 else None
		ue, ye = by_episode(u[:, i], ep), by_episode(y[:, i], ep)
		out[b] = dict(mae=round(float(mae[i]), 4), r2=round(float(r2[i]), 3), slope=None if slope is None else round(slope, 3),
		              sd_label=round(float(y[:, i].std()), 4), sd_command=round(float(u[:, i].std()), 4),
		              gain_lag_lt0p5hz=band_transfer(ue, ye, dt, 0.05, 0.5), gain_lag_1p5_3p5hz=band_transfer(ue, ye, dt, 1.5, 3.5),
		              err_share_1p5_3hz=band_share([a - c for a, c in zip(ue, ye)], dt, 1.5, 3.0),
		              label_share_1p5_3hz=band_share(ye, dt, 1.5, 3.0))
	return out


def run(k, regimes, n_eps, seed):
	from wnn.control_bench.scoring.published import load_published
	pc = load_published(k)
	res = {}
	for reg in regimes:
		t = None if reg == "hold" else float(reg)
		for mode in ("teacher", "own"):
			r = records(pc, t, n_eps, seed, mode == "teacher")
			res[f"{reg}/{mode}"] = dict(ladder=ladder(r), command_vs_label=command_vs_label(r))
			print(f"[C154] {k} {reg}/{mode}: RAM {res[f'{reg}/{mode}']['ladder']['RAM']} | p cmd/label "
			      f"{res[f'{reg}/{mode}']['command_vs_label']['p']}", flush=True)
	return dict(controller=k, tag=pc.tag, delta_control=bool(pc.spec.delta_control), delta_max=float(pc.spec.delta_max),
	            delta_leak=float(pc.spec.delta_leak), eps=n_eps, seed=seed, regimes=res)


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("controllers", nargs="+")
	ap.add_argument("--regimes", default="hold,3.5")
	ap.add_argument("--eps", type=int, default=8)
	ap.add_argument("--seed", type=int, default=154)
	ap.add_argument("--out", required=True)
	o = ap.parse_args()
	out = {k: run(k, o.regimes.split(","), o.eps, o.seed) for k in o.controllers}
	print(f"[C154] -> {ry.dump(dict(story='CTRL-154', probe='P1 imitation ladder + P5 command vs label', results=out), o.out)}")


if __name__ == "__main__":
	main()
