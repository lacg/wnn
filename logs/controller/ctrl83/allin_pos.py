"""all-in: pos over the NON-FAILED episodes (Luiz 29/11: failed episodes drift metres away and inflate the all-episodes
mean). REPORT-ONLY. Adds `pos_ok` (+ `episodes_ok`) to data/<k>__all__<H>s.json; the all-episodes `pos` is unchanged.

  allin_pos.py <controller> [--horizon 10] [--part i/N]   (rivals: N parallel parts, then `--merge`)
  allin_pos.py <controller> --merge [--horizon 10]

No scorer has a per-episode pos output, and a single-episode re-issue would fly another weather (the weather is keyed
on the SLOT index, dist_seed + e). So: PREFIX DIFFERENCING on the scored call (the score_cell.rival_episodes method).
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
import argparse, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "ctrl93"))
import numpy as np
import cells as C
import long_score as L
import score_cell as S

SENT = L.SENT


def base(k, h):
	# CTRL-100: a pos-sensor variant (ALLIN_POS_SENSOR set) reads/extends its own cache, beside the standard one
	# (cells.pos_sensor_tag; '' without the variable or before ABI 75's cells.py).
	return os.path.join(HERE, "data", f"{k}__all{getattr(C, 'pos_sensor_tag', lambda: '')()}__{h:g}s")


def passed(real, aa, kk):
	"""{name: value} of the arguments the captured call actually passed (no signature placeholders)."""
	import inspect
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


def wnn_unit(k, unit, Urow, a, ec0, ec, spec, genome, thr):
	"""(sum of pos over non-failed episodes, n non-failed) on one unit."""
	import wnn.control._accel as A
	from wnn.control.phased_ga import _rg_config
	from wnn.control.evaluator import ControllerEvaluator
	real = A.score_controllers_cpu
	cap = L.OneCall("score_controllers_cpu", "all", "wnn")
	try:
		ev = ControllerEvaluator(spec, num_eval_episodes=S.pool_episodes(a, "all"), seed=unit, episode_config=ec,
		                         thresholds=thr, rg_config=_rg_config(a, ec, unit), max_train_workers=1,
		                         num_eval_folds=a.num_eval_folds, max_eval_workers_gpu=False)
		ev.score_genomes([genome])
	finally:
		A.score_controllers_cpu = real
	named = passed(real, *cap.calls[0])
	row = cap.rows[0]
	n = int(row[S.N_MET]); ep = np.array(row[S.N_MET + 1:S.N_MET + 1 + n])
	if abs(math.degrees(row[1]) - Urow[2]) > 1e-9 or abs(row[13] - Urow[8]) > 1e-12:
		S.die(f"{k} u{unit}: full call != cached unit row")
	stable_deg = 5.0   # cpu_score.rs: stable_thresh_rad = 5 deg, fixed (not an argument); the count gate below pins it
	failed = [i for i, e in enumerate(ep) if e >= SENT or e > stable_deg]
	if len(failed) != int(Urow[4]):
		S.die(f"{k} u{unit}: failed set {len(failed)} != cached fails {int(Urow[4])}")
	P = {0: 0.0}
	for kk in sorted({j for i in failed for j in (i, i + 1)} - {0}):
		r = real(**{**prefix(named, kk), "episode_errs": True, "tail_diverged_err_deg": SENT})[0]
		if int(r[S.N_MET]) != kk or not np.array_equal(np.array(r[S.N_MET + 1:S.N_MET + 1 + kk]), ep[:kk]):
			S.die(f"{k} u{unit}: prefix {kk} does not reproduce the full call's first {kk} episodes")
		P[kk] = float(r[13])
	pos_f = sum((i + 1) * P[i + 1] - i * P[i] for i in failed)
	return n * float(row[13]) - pos_f, n - len(failed)


def score_wnn(k, h, units):
	from wnn.control.phased_ga import _test_thresholds, _ctl_load
	from wnn.seeds import resolve_seed_set
	U = np.load(base(k, h) + ".npz")["units"]
	tag, txt, a, ec0 = S.load_run(k)
	seeds = resolve_seed_set(base=a.base_seed, run_index=0, train=a.train_seed, test=a.test_seed, val=a.val_seed)
	pay = _ctl_load(f"/Users/lacg/wnn/logs/controller/ctrl48/{tag}_winner.yaml.gz")
	spec, genome = pay["spec"], pay["best_genome"]
	thr = _test_thresholds(a, ec0, spec, S.UNITS[0], seeds.train, use_score=True)
	ec, _ = L.long_ec(ec0, "all", h)
	out = []
	for Urow in U:
		unit = int(Urow[0])
		if unit not in units:
			continue
		if int(Urow[4]) == 0:
			out.append([unit, 100 * Urow[8], 100])
		else:
			out.append([unit, *wnn_unit(k, unit, Urow, a, ec0, ec, spec, genome, thr)])
	return out


def score_rival(k, h, units):
	U = np.load(base(k, h) + ".npz")["units"]
	tag, txt, a, ec0 = S.load_run("l2bnm_s1")
	ec, _ = L.long_ec(ec0, "all", h)
	out = []
	for Urow in U:
		unit = int(Urow[0])
		if unit not in units:
			continue
		if int(Urow[4]) == 0:
			out.append([unit, 100 * Urow[8], 100]); continue
		r, call, real, _ = L.rival_call(a, ec, unit, L.RIVAL[k], "all")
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
			S.die(f"{k} u{unit}: differenced stable is not 0/1")
		ok = np.round(st) == 1
		if int((~ok).sum()) != int(Urow[4]) or abs(er.mean() - Urow[2]) > 1e-6 or abs(po.mean() - Urow[8]) > 1e-9:
			S.die(f"{k} u{unit}: per-episode series does not reproduce the cached unit row")
		out.append([unit, float(po[ok].sum()), int(ok.sum())])
	return out


def merge(k, h):
	js = base(k, h) + ".json"
	d = json.load(open(js))
	if d["fails"] == 0:
		d["pos_ok"], d["episodes_ok"], d["pos_ok_method"] = d["pos"], d["episodes"], "0 fails: pos_ok == pos"
	else:
		import glob
		rows = [r for p in sorted(glob.glob(base(k, h) + ".posok.part*.json")) for r in json.load(open(p))]
		if sorted(int(r[0]) for r in rows) != S.UNITS:
			sys.exit(f"allin_pos: {k} parts cover {len(rows)} of 35 units")
		s, n = sum(r[1] for r in rows), sum(r[2] for r in rows)
		if n != d["episodes"] - d["fails"]:
			S.die(f"{k}: {n} non-failed episodes != {d['episodes']} - {d['fails']}")
		d["pos_ok"], d["episodes_ok"], d["pos_ok_method"] = s / n, n, "prefix differencing (allin_pos.py)"
	json.dump(d, open(js + ".tmp", "w"), indent=1)
	os.replace(js + ".tmp", js)
	print(f"[allin-pos] {k:10s} {h:g}s pos(all) {d['pos']:.3f} pos(non-failed) {d['pos_ok']:.3f} over {d['episodes_ok']}/{d['episodes']}")


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("controller")
	ap.add_argument("--horizon", type=float, default=10.0)  # THE standard (Luiz 28/11); 50 = endurance, final winners only
	ap.add_argument("--part", default="0/1")
	ap.add_argument("--merge", action="store_true")
	o = ap.parse_args()
	k, h = o.controller, o.horizon
	d = json.load(open(base(k, h) + ".json"))
	if o.merge or d["fails"] == 0 or k == "mpcofB":
		if k == "mpcofB" and d["fails"] != 0:
			sys.exit("allin_pos: row B with fails needs a per-episode probe output (Rust) — not available")
		return merge(k, h)
	i, N = (int(x) for x in o.part.split("/"))
	units = S.UNITS[i::N]
	t0 = time.time()
	rows = score_wnn(k, h, units) if C.is_wnn(k) else score_rival(k, h, units)
	json.dump(rows, open(base(k, h) + f".posok.part{i}of{N}.json", "w"))
	print(f"[allin-pos] {k} part {i}/{N}: {len(rows)} units in {time.time() - t0:.0f}s", flush=True)
	if N == 1:
		merge(k, h)


if __name__ == "__main__":
	main()
