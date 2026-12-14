"""all-in: pos over the NON-FAILED episodes (Luiz 29/11: failed episodes drift metres away and inflate the all-episodes
mean). REPORT-ONLY. Adds `pos_ok` (+ `episodes_ok`) to data/<k>__all__<H>s.yaml; the all-episodes `pos` is unchanged.

  python -m wnn.control_bench.scoring.allin_pos <controller> [--horizon 10] [--part i/N]   (rivals: N parts, then --merge)
  python -m wnn.control_bench.scoring.allin_pos <controller> --merge [--horizon 10]
WNN-7: moved from logs/controller/ctrl83/allin_pos.py.

No scorer has a per-episode pos output, and a single-episode re-issue would fly another weather (the weather is keyed
on the SLOT index, dist_seed + e). So: PREFIX DIFFERENCING on the scored call (the rival_rows.rival_episodes method).
Both scorers aggregate pos as sum over episodes of the episode's step-mean / n (cpu_score.rs sum_poserr / n), so
pos_e = e*P_e - (e-1)*P_(e-1) exactly, P_k = the call's pos on its first k slots.
  WNN    the failed set is known from the per-episode err sink (episode_errs: diverged = sentinel, else mean err >
         stable_deg) — only failed episodes need pos: two prefix calls each, only on units with fails.
         pos_ok_u = (n*pos_u - sum_failed pos_e) / (n - f_u).
         Gates: |failed set| == the cached unit fails; every prefix call's per-episode err == the full call's prefix
         (prefix exactness); the full call's err / pos == the cached unit row.
  rival  no per-episode output at all: the full prefix series 1..n (O(n^2), the --rival-tail cost) gives per-episode
         stable, err and pos. Gates: per-episode stable in {0, 1}; sum == the cached unit fails, err, pos.
A controller with 0 fails needs nothing: pos_ok == pos exactly (written as such).
"""
import argparse
import inspect
import math
import os
import sys
import time

import numpy as np

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.registry import controller_ids as ids
from wnn.control_bench.registry import mlp_ids as M
from wnn.control_bench.scoring import long_score as L
from wnn.control_bench.scoring import stress_cells as C
from wnn.control_bench.scoring.capture import N_MET, SENT, OneCall
from wnn.control_bench.scoring.gates import die
from wnn.control_bench.scoring.published import UNITS, load_published, load_run, unit_evaluator
from wnn.control_bench.scoring.rival_rows import rival_call
from wnn.io import research_yaml as ry


def base(k, h):
	# CTRL-100: a pos-sensor variant (ALLIN_POS_SENSOR set) reads/extends its own cache, beside the standard one.
	return os.path.join(str(BenchPaths.from_env().allin_data), f"{k}__all{C.pos_sensor_tag()}{C.err_ref_tag()}__{h:g}s")


def passed(real, aa, kk):
	"""{name: value} of the arguments the captured call actually passed (no signature placeholders)."""
	names = list(inspect.signature(real).parameters)
	return {**dict(zip(names, aa)), **kk}


def prefix(named, k):
	"""The scored (floor-SELECTED) call on its first k slots: slot indices (hence weather) unchanged."""
	R = C._FLOOR_ROLE["wnn" if "q0" in named else "rival"]
	out = dict(named)
	for key, s in R["ep"].items():
		out[key] = named[key][:s * k]
	if R["n"] is not None:
		out[R["n"]] = k
	return out


def published_for(k):
	"""(published run, MLP payload or None). An MLP id (registry mlp_ids) flies its VAL-selected head on its PAIRED WNN
	run's plant / episodes / spec — long_score.score_wnn's own path (ev.score_mlp: the same Rust score_controllers_cpu
	call and per-episode err sink as a WNN), so it takes the WNN prefix-differencing branch, never the rival one."""
	if M.is_mlp(k):
		from wnn.control.mlp_payload import MlpPayload
		return load_published(M.base_id(k)), MlpPayload.load(M.payload_path(k))
	return load_published(k), None


def fly(ev, pc, mlp):
	"""The one scored call of a unit evaluator: the winner genome, or the MLP head (CTRL-84 score_mlp)."""
	return ev.score_genomes([pc.genome]) if mlp is None else ev.score_mlp([mlp])


def uses_wnn_path(k) -> bool:
	"""WNN winners and MLP heads (scored through score_controllers_cpu with the per-episode err sink); else a rival."""
	return ids.is_wnn(k) or M.is_mlp(k)


def wnn_unit(k, unit, Urow, pc, ec, mlp=None):
	"""(sum of pos over non-failed episodes, n non-failed) on one unit."""
	import wnn.control._accel as A
	real = A.score_controllers_cpu
	cap = OneCall("score_controllers_cpu", "all", "wnn")
	try:
		fly(unit_evaluator(pc, pc.spec, ec, unit, "all"), pc, mlp)
	finally:
		A.score_controllers_cpu = real
	named = passed(real, *cap.calls[0])
	row = cap.rows[0]
	n = int(row[N_MET]); ep = np.array(row[N_MET + 1:N_MET + 1 + n])
	if abs(math.degrees(row[1]) - Urow[2]) > 1e-9 or abs(row[13] - Urow[8]) > 1e-12:
		die(f"{k} u{unit}: full call != cached unit row")
	stable_deg = 5.0   # cpu_score.rs: stable_thresh_rad = 5 deg, fixed (not an argument); the count gate below pins it
	failed = [i for i, e in enumerate(ep) if e >= SENT or e > stable_deg]
	if len(failed) != int(Urow[4]):
		die(f"{k} u{unit}: failed set {len(failed)} != cached fails {int(Urow[4])}")
	P = prefix_pos(k, unit, real, named, failed, ep)
	pos_f = sum((i + 1) * P[i + 1] - i * P[i] for i in failed)
	return n * float(row[13]) - pos_f, n - len(failed)


def prefix_pos(k, unit, real, named, failed, ep):
	"""{k: the call's pos on its first k slots} for every prefix a failed episode's differencing needs."""
	P = {0: 0.0}
	for kk in sorted({j for i in failed for j in (i, i + 1)} - {0}):
		r = real(**{**prefix(named, kk), "episode_errs": True, "tail_diverged_err_deg": SENT})[0]
		if int(r[N_MET]) != kk or not np.array_equal(np.array(r[N_MET + 1:N_MET + 1 + kk]), ep[:kk]):
			die(f"{k} u{unit}: prefix {kk} does not reproduce the full call's first {kk} episodes")
		P[kk] = float(r[13])
	return P


def score_wnn(k, h, units):
	U = np.load(base(k, h) + ".npz")["units"]
	pc, mlp = published_for(k)
	ec, _ = L.long_ec(pc.ec0, "all", h)
	if mlp is not None:   # CTRL-110: a preview head's tables carry its preview tail (as long_score.score_wnn)
		from wnn.control.mlp_payload import with_preview_tail
		ec = with_preview_tail(ec, mlp)
	out = []
	for Urow in U:
		unit = int(Urow[0])
		if unit not in units:
			continue
		if int(Urow[4]) == 0:
			out.append([unit, 100 * Urow[8], 100])
		else:
			out.append([unit, *wnn_unit(k, unit, Urow, pc, ec, mlp)])
	return out


def score_rival(k, h, units):
	U = np.load(base(k, h) + ".npz")["units"]
	tag, txt, a, ec0 = load_run("l2bnm_s1")
	ec, _ = L.long_ec(ec0, "all", h)
	out = []
	for Urow in U:
		unit = int(Urow[0])
		if unit not in units:
			continue
		if int(Urow[4]) == 0:
			out.append([unit, 100 * Urow[8], 100]); continue
		r, call, real, _ = rival_call(a, ec, unit, L.RIVAL[k], "all")
		named = passed(real, *call)
		n = int(a.test_episodes)
		prev = np.zeros(3)
		st, er, po = [], [], []
		for kk in range(1, n + 1):
			v = real(**prefix(named, kk))
			cur = np.array([v[0], v[1], v[4]]) * kk
			d = cur - prev; prev = cur
			st.append(d[0]); er.append(d[1]); po.append(d[2])
		st, er, po = np.array(st), np.array(er), np.array(po)
		if np.abs(st - np.round(st)).max() > 1e-6:
			die(f"{k} u{unit}: differenced stable is not 0/1")
		ok = np.round(st) == 1
		if int((~ok).sum()) != int(Urow[4]) or abs(er.mean() - Urow[2]) > 1e-6 or abs(po.mean() - Urow[8]) > 1e-9:
			die(f"{k} u{unit}: per-episode series does not reproduce the cached unit row")
		out.append([unit, float(po[ok].sum()), int(ok.sum())])
	return out


def merge(k, h):
	js = base(k, h) + ".yaml"
	d = ry.load(js)
	if d["fails"] == 0:
		d["pos_ok"], d["episodes_ok"], d["pos_ok_method"] = d["pos"], d["episodes"], "0 fails: pos_ok == pos"
	else:
		stem = base(k, h)
		parts = ry.glob(os.path.dirname(stem), os.path.basename(stem) + ".posok.part*.yaml")
		rows = [r for p in parts for r in ry.load(p)]
		if sorted(int(r[0]) for r in rows) != UNITS:
			sys.exit(f"allin_pos: {k} parts cover {len(rows)} of 35 units")
		s, n = sum(r[1] for r in rows), sum(r[2] for r in rows)
		if n != d["episodes"] - d["fails"]:
			die(f"{k}: {n} non-failed episodes != {d['episodes']} - {d['fails']}")
		d["pos_ok"], d["episodes_ok"], d["pos_ok_method"] = s / n, n, "prefix differencing (allin_pos.py)"
	ry.dump(d, js)
	print(f"[allin-pos] {k:10s} {h:g}s pos(all) {d['pos']:.3f} pos(non-failed) {d['pos_ok']:.3f} over {d['episodes_ok']}/{d['episodes']}")


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("controller")
	ap.add_argument("--horizon", type=float, default=10.0)  # THE standard (Luiz 28/11); 50 = endurance, final winners only
	ap.add_argument("--part", default="0/1")
	ap.add_argument("--merge", action="store_true")
	o = ap.parse_args()
	k, h = o.controller, o.horizon
	d = ry.load(base(k, h) + ".yaml")
	if o.merge or d["fails"] == 0 or k == "mpcofB":
		if k == "mpcofB" and d["fails"] != 0:
			sys.exit("allin_pos: row B with fails needs a per-episode probe output (Rust) — not available")
		return merge(k, h)
	i, N = (int(x) for x in o.part.split("/"))
	units = UNITS[i::N]
	t0 = time.time()
	rows = score_wnn(k, h, units) if uses_wnn_path(k) else score_rival(k, h, units)
	ry.dump(rows, base(k, h) + f".posok.part{i}of{N}.yaml")
	print(f"[allin-pos] {k} part {i}/{N}: {len(rows)} units in {time.time() - t0:.0f}s", flush=True)
	if N == 1:
		merge(k, h)


if __name__ == "__main__":
	main()
