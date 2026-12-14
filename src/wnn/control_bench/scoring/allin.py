"""THE controller experiment "all-in" (Luiz 28/11/2026): one standard readout for every controller. REPORT-ONLY.

all-in = cell `all` of stress_cells (Amendment 5; the internal id stays `all`). Every perturbation is drawn at once,
per episode: loss-only wear U(0.64, 1.00), mass ±38 %, plant lag T_e ~ U(0.16, 0.24) s, sensor noise x1.2, inertia
±20 %, control latency 8-12 ms, T/W >= 1.44 floor with pool resampling. Default horizon 10 s = THE standard (Molchanov
2019, Crazyflie 10 s hover; literature 5-50 s). --horizon 50 = the ENDURANCE check (RAPTOR), FINAL WINNERS ONLY.
35 TEST units x 100 episodes = 3500 episodes per controller. A variant is "all-in + <what differs>".

  python -m wnn.control_bench.scoring.allin score <controller> [--horizon 10] [--pos-sensor SPEC]
  python -m wnn.control_bench.scoring.allin score mpcofBt --pos-sensor mocap --alt-integral pi
  python -m wnn.control_bench.scoring.allin score mpcofA --pos-sensor mocap --rival-teacher-omega 2
      CTRL-153: the CTRL-152 flown omega for mpcofA / pid / lqi too (long_score -> score_classical_baseline
      teacher_pos_omega); cache <k>[+ai-<mode>]+tpo-<w>__..., controller id '<k><tag>' (the standard read skips it).
      --rival-knobs binds only mpcofBt (row B88's MPC knobs); every other id refuses it.
      CTRL-148 (Luiz 12/12; 13/12: + the rivals mpcofA / pid / lqi via long_score): re-flown with the L3 altitude integrator (altitude_integrator.rs, the law the
      TWTM teacher flies, nothing tuned); cache <k>+ai-<mode>__all[+pos-..]__<H>s (controller id '<k>+ai-<mode>': a
      table that does not know the row skips it, and the one-sensor-hash glob of ctrl_seed_table stays one hash)
  python -m wnn.control_bench.scoring.allin run [--horizon 10] [--controllers k1,k2] [--streams 3]
  python -m wnn.control_bench.scoring.allin tag <run tag | controller id>
  python -m wnn.control_bench.scoring.allin after-end <run tag | controller id>   score + pos_ok + the standard table
      (replaces the untracked logs/controller/ctrl83/allin_after_end.sh)

controller = a registry controller id | mpcofA | pid | lqi | mpcofB (row B, the cargo probe) | an MLP id.
Env: WNN_CTRL_SITE is PREPENDED to the scorer's PYTHONPATH (an UNPACKED wheel, e.g. a new ABI beside the installed one;
never installed; was CTRL84_SITE); the src tree is THIS checkout's. ALLIN_DATA overrides the cache dir.
Scorers (never reimplemented): WNN + rivals = scoring/long_score.py, row B = scoring/rowb.py long.
Cache: <allin_data>/<k>__all[+pos-<spec>-<hash>]__<H>s.npz (per unit) + .yaml (the summary the standard table reads:
stable floored from fails, err / steady / pos means, fails, track_fail, the CTRL-114 literature block, tag).
Reproduction gate: when the CTRL-93 probe cache of the same (controller, horizon) exists, err / steady / fails must
match it (exit 2, nothing kept).
WNN-7: moved from logs/controller/ctrl83/allin.py; byte-compatible caches. WNN-12: the summary is .yaml (a legacy
.json summary still reads), the npz meta string is one-line YAML (a legacy JSON meta still reads).
"""
import argparse
import math
import os
import subprocess
import sys
import time

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.registry import controller_ids as ids
from wnn.control_bench.registry import mlp_ids as M
from wnn.control_bench.scoring import stress_cells as C
from wnn.control_bench.scoring.rival_variant import RivalVariant
from wnn.io import research_yaml as ry

CELL = "all"           # internal id of the all-in cell (stress_cells, Amendment 5)
EXPERIMENT = "all-in"
RIVAL_IDS = ("mpcofB", "mpcofA", "pid", "lqi")
STANDARD_WNN = ("l2bnm_s1", "l2bnm_s2", "l2bnm_s3", "l2bnmi_s1", "l2bnmi_s2", "l2bnmi_s3",
                "l2bnmr_s1", "l2bnmr_s2", "l2bnmr_s3")


def experiment():
	"""The experiment name the summary carries: "all-in", or "all-in + pos sensor <SPEC>" (CTRL-100)."""
	spec = C.pos_sensor_spec()
	return EXPERIMENT + (f" + pos sensor {spec}" if spec else "")


def base(k, h, variant=None):
	# CTRL-100: a pos-sensor variant ("all-in + pos sensor") caches beside, never over, the standard one.
	# CTRL-148 / CTRL-152: so does a row-B re-score variant (RivalVariant.tag: '+ai-<mode>' '+tpo-<w>' '+k-..'), as its
	# own controller id '<k><tag>' (the published row = the name of before), and the own-law read ('+ref-own').
	tag = "" if variant is None else variant.tag()
	return os.path.join(str(BenchPaths.from_env().allin_data), f"{k}{tag}__{CELL}{C.pos_sensor_tag()}{C.err_ref_tag()}__{h:g}s")


def done(k, h, variant=None):
	return ry.exists(base(k, h, variant) + ".yaml")


def floor_pct(fails, n):
	return math.floor(10000 * (1 - fails / n) + 1e-9) / 100


def summary_npz(k, h, npz):
	import numpy as np
	z = np.load(npz)
	U, meta = z["units"], ry.loads(str(z["meta"]))
	if U.shape[1] < 9:
		sys.exit(f"allin: {npz} has no pos column (pre-28/11 long_score)")
	n = int(len(U) * meta["episodes"])
	fails = int(U[:, 4].sum())
	extra = dict(paired=meta["tag"], mlp_payload=meta.get("mlp_payload")) if M.is_mlp(k) else {}
	track_fail = int(U[:, 9].sum()) if U.shape[1] >= 10 else None   # CTRL-110 column (long_score.py)
	# CTRL-114: the literature block (long_score.py columns 9-13); a pre-CTRL-114 cache has none (the table prints "?").
	lit = {k2: v for k2, v in lit_block(U).items() if k2 != "track_fail"} if U.shape[1] >= 16 else {}
	return dict(controller=k, tag=meta["tag"] if ids.is_wnn(k) else None, **extra, experiment=experiment(), cell=CELL, horizon_s=h,
	            units=int(len(U)), episodes=n, stable=floor_pct(fails, n), err=float(U[:, 2].mean()),
	            steady=float(U[:, 3].mean()), pos=float(U[:, 8].mean()), fails=fails, track_fail=track_fail, **lit,
	            abi=meta["abi"], wall_s=meta["wall_s"])


def lit_block(U):
	"""lit.lit_summary on long_score's layout (LIT_COLS from column 9) + the roll / pitch split (columns 14-15)."""
	from wnn.control_bench.scoring.lit import lit_summary
	return {**lit_summary(U, 9), "err_roll": float(U[:, 14].mean()), "err_pitch": float(U[:, 15].mean())}


def gate_vs_probe(k, h, s):
	"""The CTRL-93 probe cache at the same (controller, horizon) must be reproduced (prefix-identical scorer calls)."""
	import numpy as np
	p = os.path.join(str(BenchPaths.from_env().long_data), f"{k}__{CELL}{C.pos_sensor_tag()}{C.err_ref_tag()}__{h:g}.npz")
	if not os.path.exists(p):
		return "probe gate n/a"
	U = np.load(p)["units"]
	if abs(U[:, 2].mean() - s["err"]) > 1e-9 or abs(U[:, 3].mean() - s["steady"]) > 1e-9 or int(U[:, 4].sum()) != s["fails"]:
		print(f"ALLIN GATE FAIL: {k} {h:g}s does not reproduce the ctrl93 probe cache {p}", file=sys.stderr)
		sys.exit(2)
	return "probe gate ok"


def child_env():
	P = BenchPaths.from_env()
	return {**os.environ, "PYTHONPATH": ":".join(x for x in (os.environ.get("WNN_CTRL_SITE"), str(P.src)) if x)}


def write_summary(path, s):
	if C.err_ref_mode():
		s = {**s, "err_ref": "own teacher law"}   # CTRL-152: the added column, not THE read
	ry.dump(s, path)


def run_child(module, args):
	P = BenchPaths.from_env()
	p = subprocess.run(["nice", "-n", "15", P.python, "-m", module] + args, env=child_env(), capture_output=True, text=True)
	if p.returncode != 0:
		sys.stderr.write(p.stderr[-2000:]); sys.exit(p.returncode)


# CTRL-139 (Luiz 08/12/2026): mpcofBt = row B88 of the same probe (the CTRL-88 TUNED knobs). Its cache was hand-written
# from the CTRL-88 TEST log (no literature columns); the probe row must reproduce that TEST row exactly (the gate below).
ROW_B_OF = {"mpcofB": "B", "mpcofBt": "B88"}
CTRL88_TEST_ROW = dict(err=0.432, steady=0.313, pos=0.349, fails=0)


def _gate_tuned(k, b, variant):
	"""mpcofBt only: the probe's B88 must equal the CTRL-88 TEST row at the log's 3 decimals (exit 2 otherwise). The
	CTRL-88 row flew the published variant only (no integrator, omega 1, its own knobs) on THE read: any other variant
	or the own-law read has no such row (gate n/a)."""
	if k != "mpcofBt" or CELL != "all" or not variant.is_published() or C.err_ref_mode():
		return None
	got = dict(err=round(b["err"], 3), steady=round(b["steady"], 3), pos=round(b["pos"], 3), fails=b["fails"])
	if got != CTRL88_TEST_ROW:
		sys.stderr.write(f"CTRL139 GATE FAIL: probe B88 {got} != CTRL-88 TEST row {CTRL88_TEST_ROW}\n"); sys.exit(2)
	return "CTRL-88 TEST row reproduced (CTRL-139)"


def score_row_b(k, h, variant):
	out, tmp = base(k, h, variant) + ".yaml", base(k, h, variant) + ".probe.yaml"
	run_child("wnn.control_bench.scoring.rowb", ["long", CELL, str(h), tmp] + variant.argv())
	r = ry.load(tmp)
	b = r["rows"][ROW_B_OF[k]]
	tuned_gate = _gate_tuned(k, b, variant)
	s = dict(controller=k + variant.tag(), tag=None, experiment=experiment(), cell=CELL, horizon_s=h, units=35, episodes=b["episodes"],
	         stable=floor_pct(b["fails"], b["episodes"]), err=b["err"], steady=b["steady"], pos=b["pos"],
	         fails=b["fails"], track_fail=b.get("track_fail"),
	         **{k2: b[k2] for k2 in ("n_succ", "tilt", "tilt_succ", "pos_succ") if k2 in b},   # CTRL-114 (probe)
	         abi=r["abi_wheel"], gate=r["gate"] if tuned_gate is None else f'{r["gate"]}; {tuned_gate}',
	         **variant_keys(variant))
	write_summary(out, s)
	os.remove(ry.find(tmp))
	_print_row(k, h, s, "")


def score(k, h, variant=None):
	variant = RivalVariant() if variant is None else variant
	refuse_variant(k, variant)
	if done(k, h, variant):
		_print_row(k, h, ry.load(base(k, h, variant) + ".yaml"), " (cached)")
		return
	if k in ROW_B_OF:
		return score_row_b(k, h, variant)
	score_long(k, h, variant)


# The ids whose flown row binds --rival-knobs: row B88 of the probe (mpcofB reads row B, which flies the CTRL-152 omega
# but never the knobs; mpcofA / pid / lqi go through the classical scorer, which has no knob binding).
KNOB_ROWS = ("mpcofBt",)


def refuse_variant(k, variant):
	"""Exit on a variant k cannot fly (never silently ignored, Rule 6b)."""
	if not variant.is_published() and (ids.is_wnn(k) or M.is_mlp(k)):
		# a WNN / MLP carries its own run's --alt-integral / --teacher-pos-omega (argv); the options re-score a RIVAL only
		sys.exit(f"allin --alt-integral / --rival-*: a rival or row-B id (got {k}: it flies its run's own flags)")
	if variant.knobs is not None and k not in KNOB_ROWS:
		sys.exit(f"allin --rival-knobs: row B88's MPC retune binds only {list(KNOB_ROWS)} (got {k}: no knob binding)")


def score_long(k, h, variant):
	"""A rival (mpcofA / pid / lqi) or a WNN / MLP through long_score; a rival variant (CTRL-148 altitude integral,
	CTRL-152/153 flown omega) is its own controller id '<k><tag>' (the published row = the name of before)."""
	npz = base(k, h, variant) + ".npz"
	run_child("wnn.control_bench.scoring.long_score", [k, CELL, str(h), npz] + variant.long_score_argv())
	s = summary_npz(k, h, npz)
	if not variant.is_published():
		s.update(controller=k + variant.tag(), **variant_keys(variant))
	s["gate"] = gate_vs_probe(k, h, s) if variant.is_published() else \
		f"probe gate n/a ({'alt-integral' if variant.tpo is None else 'rival variant'} re-score)"
	write_summary(base(k, h, variant) + ".yaml", s)
	_print_row(k, h, s, "")


def variant_keys(variant) -> dict:
	"""The summary keys a variant adds (the row-B summary carries the same ones)."""
	out = {} if variant.ai == "off" else {"alt_integral": variant.ai}
	out.update({} if variant.tpo is None else {"teacher_pos_omega": float(variant.tpo)})
	return out if variant.knobs is None else {**out, "tuned_knobs": [float(x) for x in variant.knobs]}


def _print_row(k, h, s, note):
	"""The one '[allin]' line the driver copies into runs.log; a cache hit prints it too (else the log row is empty)."""
	wall = f" | {s['wall_s']}s" if "wall_s" in s else ""
	print(f"[allin] {k:10s} {h:g}s stable {s['stable']:.2f} err {s['err']:.3f} steady {s['steady']:.3f} pos {s['pos']:.3f} "
	      f"fails {s['fails']}/{s['episodes']} | {s.get('gate', '?')}{wall}{note}", flush=True)


def log(msg):
	with open(os.path.join(str(BenchPaths.from_env().allin_data), "allin.log"), "a") as f:
		f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + msg + "\n")


def available(ks):
	"""WNN ids whose winner exists (an arm not yet flown is skipped, not an error)."""
	P = BenchPaths.from_env()
	return [k for k in ks if not ids.is_wnn(k) or P.winner(ids.wnn_tag(k)).exists()]


def run(h, ks, streams):
	"""Score ks with `streams` serial streams in parallel (the WNN scorer is 1 core per genome; rivals RAYON 3)."""
	P = BenchPaths.from_env()
	todo = [k for k in available(ks) if not done(k, h)]
	log(f"RUN {h:g}s {len(todo)} pending: {todo}")
	lanes = [todo[i::streams] for i in range(streams)]
	procs = [subprocess.Popen([P.python, "-m", "wnn.control_bench.scoring.allin", "lane", str(h), ",".join(lane)])
	         for lane in lanes if lane]
	rc = max([p.wait() for p in procs] or [0])
	log(f"RUN {h:g}s done rc={rc}")
	return rc


def lane(h, ks):
	P = BenchPaths.from_env()
	for k in ks:
		t0 = time.time()
		os.environ["RAYON_NUM_THREADS"] = "3" if not (ids.is_wnn(k) or M.is_mlp(k)) else "1"
		p = subprocess.run([P.python, "-m", "wnn.control_bench.scoring.allin", "score", k, "--horizon", str(h)],
		                   capture_output=True, text=True)
		line = [l for l in p.stdout.splitlines() if l.startswith("[allin]")]
		log(f"{k} rc={p.returncode} {time.time() - t0:.0f}s {line[-1] if line else p.stderr.strip()[-400:]}")
		print(line[-1] if line else f"[allin] {k} rc={p.returncode}", flush=True)
		if p.returncode != 0:
			return p.returncode
	return 0


def after_end(x, h, table_args):
	"""After a controller END: score the winner on all-in, add pos over the non-failed episodes, print the table."""
	P = BenchPaths.from_env()
	k = ids.controller_id(x)
	if ids.is_wnn(k) and not P.winner(ids.wnn_tag(k)).exists():
		sys.exit(f"no winner yet for {k} ({P.winner(ids.wnn_tag(k))})")
	os.environ["RAYON_NUM_THREADS"] = "1"
	score(k, h)
	if "pos_ok" not in ry.load(base(k, h) + ".yaml"):
		run_child("wnn.control_bench.scoring.allin_pos", [k, "--horizon", str(h)])
	table = [P.python, str(P.repo / "scripts" / "ctrl_seed_table.py"), "--experiment", "all-in", "--horizon", f"{h:g}"]
	return subprocess.run(table + table_args).returncode


def parser():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("cmd", choices=("score", "run", "tag", "lane", "after-end"))
	ap.add_argument("what", nargs="*")
	ap.add_argument("--horizon", type=float, default=10.0,
	                help="episode seconds: 10 = THE standard; 50 = endurance, final winners only; 120 = 28/11 history")
	ap.add_argument("--controllers", default=",".join(STANDARD_WNN + RIVAL_IDS))
	ap.add_argument("--streams", type=int, default=3)
	ap.add_argument("--table-args", default="", help="after-end: extra args for scripts/ctrl_seed_table.py")
	ap.add_argument("--pos-sensor", default=None, metavar="SPEC",
	                help="CTRL-100 (controller ABI >= 75): 'all-in + pos sensor' — every controller (WNN, MLP, "
	                     "rivals, row B) reads the position sensor SPEC: a preset (mocap | flow, "
	                     "docs/position_sensor_params_sources.md) or 11 comma-separated values "
	                     "sigma_pos,sigma_vel,sigma_alt,sigma_vz,delay_ms,rate_xy_hz,rate_z_hz,mode(0 white|1 integrated),"
	                     "vel_scale_err,alt_offset_m,drop_prob. Cached as <k>__all+pos-<SPEC>__<H>s. Unset = the standard all-in.")
	ap.add_argument("--err-ref", choices=("fixed", "own"), default="fixed",
	                help="CTRL-152: 'own' = the added column — err° / steady° against the row's own teacher law (a --teacher-pos-omega "
	                     "run, or --rival-teacher-omega); '+ref-own' cache beside THE read, never replacing it. Default = the "
	                     "fixed 1 rad/s law.")
	RivalVariant.add_options(ap)   # CTRL-148 --alt-integral, CTRL-152/153 --rival-teacher-omega (every rival) / --rival-knobs (mpcofBt only)
	return ap


def main():
	o = parser().parse_args()
	if o.pos_sensor:
		os.environ["ALLIN_POS_SENSOR"] = o.pos_sensor  # inherited by every lane / scorer subprocess
	if o.err_ref == "own":
		os.environ["ALLIN_ERR_REF"] = "own"  # CTRL-152: inherited like the sensor
	os.makedirs(str(BenchPaths.from_env().allin_data), exist_ok=True)
	if o.cmd == "tag":
		print(ids.controller_id(o.what[0]))
	elif o.cmd == "score":
		score(o.what[0] if o.what[0] in ROW_B_OF else ids.controller_id(o.what[0]), o.horizon, RivalVariant.from_options(o))
	elif o.cmd == "lane":
		sys.exit(lane(float(o.what[0]), o.what[1].split(",")))
	elif o.cmd == "after-end":
		sys.exit(after_end(o.what[0], o.horizon, o.table_args.split()))
	else:
		sys.exit(run(o.horizon, o.controllers.split(","), o.streams))


if __name__ == "__main__":
	main()
