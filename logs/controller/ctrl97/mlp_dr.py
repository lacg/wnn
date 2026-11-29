"""CTRL-97 step 2: the DR-trained MLP. REPORT-ONLY (trains a baseline head; never touches TEST).

  mlp_dr.py <arm a|b|c> <seed 1..3> [--hp all|i,j] [--dry-run]

= ctrl84/mlp_baseline.py (the CTRL-84 recipe: same paired l2bnm sN argv / spec / thresholds, same DAgger trainer config
via ControllerEvaluator.packed_train_config, same 5 CRN training fold seeds accumulated, the same pre-declared 8-config
HP grid, the same VAL rule on the same 20 VAL units: fewest fails, then err, then steady) with ONE change: the TRAINING
EpisodeConfig carries the all-in ranges through the ABI-70 training-only fields (common97.dr_ec = what phased_ga sets
from --train-motor-asym-range 0.64 1.00 --train-mass-jitter 0.38 --train-noise-scale 1.2 --train-motor-lag-range
0.16 0.24 --train-inertia-jitter 0.20 --train-latency-range 8 12). VAL is scored on the in-range preset, exactly as the
original MLPs and the WNN DR arm's stage-select (those flags are training-only: VAL / TEST keep the preset).
Gate (exit 2): parsing the paired argv + those six flags with phased_ga's own parser gives the IDENTICAL training fields.
Fit on CPU (the GPU belongs to the IDS worker); torch threads = OMP_NUM_THREADS.
Writes ctrl97/data/mlp<arm>dr_s<N>__hp<i>.npz, mlp<arm>dr_s<N>.npz (selected; scorable id), mlp<arm>dr_s<N>__val.json.
"""
import argparse, json, os, shlex, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common97 import *
import mlp_baseline as B


def log(msg):
	print(f"[ctrl97 dr {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def gate_flags(tag, ec_dr):
	"""phased_ga's parser on the paired argv + the six DR flags must give dr_ec's training fields exactly."""
	from wnn.control.phased_ga import build_arg_parser, episode_config_from_args
	txt = open(f"/Users/lacg/wnn/logs/controller/ctrl48/{tag}.out", errors="replace").read()
	argv = [l for l in txt.splitlines() if l.startswith("[argv]")][0][len("[argv]"):]
	ec_p = episode_config_from_args(build_arg_parser().parse_args(shlex.split(argv) + DR_FLAGS.split()))
	bad = {f: (getattr(ec_p, f, None), getattr(ec_dr, f, None)) for f in DR_FIELDS if getattr(ec_p, f, None) != getattr(ec_dr, f, None)}
	if bad:
		print(f"CTRL97 GATE FAIL: DR training fields differ from phased_ga's parse of the flags: {bad}", file=sys.stderr)
		sys.exit(2)
	return {f: getattr(ec_dr, f) for f in DR_FIELDS}


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("arm", choices=("a", "b", "c"))
	ap.add_argument("seed", type=int, choices=(1, 2, 3))
	ap.add_argument("--hp", default="all")
	ap.add_argument("--dry-run", action="store_true")
	o = ap.parse_args()
	import ctrl_gap_student_trace as T
	from wnn.control.mlp_dagger import MlpDaggerTrainer
	from wnn.control.mlp_fitter import MlpFitConfig
	from wnn.control.mlp_payload import MlpPayload
	k = f"mlp{o.arm}dr_s{o.seed}"
	out = M.payload_path(k)
	if os.path.exists(out):
		log(f"{k}: exists, skipped"); return
	hps = list(range(len(B.HP_GRID))) if o.hp == "all" else [int(i) for i in o.hp.split(",")]
	tag, a, ec0, spec, seeds = B.load_pair(o.seed)
	M.check_base_train(ec0)
	ec_dr = dr_ec(ec0)
	fields = gate_flags(tag, ec_dr)
	units = T.val_units(tag)
	K = int(a.num_eval_folds)
	folds = [seeds.train * 100 + j for j in range(K)]
	v_eps = int(a.test_episodes)
	log(f"{k}: paired {tag} | {spec.num_features()} -> {M.ARMS[o.arm]} -> {spec.num_motors} | train folds {folds} | "
	    f"VAL {len(units)} units {units[0]}..{units[-1]} x {v_eps} eps (in-range preset) | HP {hps}")
	log(f"  DR training fields (gate ok = phased_ga parse of '{DR_FLAGS}'): {fields}")
	if o.dry_run:
		log("dry run: nothing trained or scored"); return
	thr = B.thresholds_for(a, ec0, spec, seeds)   # the paired WNN's address fn, as CTRL-84 (the head never reads it)
	ev = B.train_evaluator(a, ec_dr, spec, seeds, thr)
	if not (ev.train_spread and ev.episode_config.train_spread_on()):
		print("CTRL97 GATE FAIL: the training evaluator does not carry the DR spread", file=sys.stderr); sys.exit(2)
	os.makedirs(DATA, exist_ok=True)
	rows = []
	for i in hps:
		hp = B.HP_GRID[i]
		t0 = time.time()
		fc = MlpFitConfig(hidden=M.ARMS[o.arm], activation=B.ACT, lr=hp["lr"], epochs=hp["epochs"], weight_decay=hp["weight_decay"],
		                  batch_size=B.BATCH, seed=o.seed * 1000 + i, device="cpu")
		payload, stats, fitter = MlpDaggerTrainer(ev, fc).train(folds, log=log)
		t_train = time.time() - t0
		payload.meta.update(dict(cid=k, hp=i, paired=tag, dr=fields, cost=payload.cost()))
		payload.save(os.path.join(DATA, f"{k}__hp{i}.npz"))
		t1 = time.time()
		U = B.score_units(a, ec0, spec, thr, payload, units, v_eps)   # VAL on the in-range preset (ec0)
		val = B.summary(U)
		rows.append(dict(hp=i, cfg=hp, val=val, train_s=round(t_train, 1), val_s=round(time.time() - t1, 1),
		                 records=fitter.n_records, fit_log=fitter.fit_log[-3:], folds=stats))
		log(f"  hp{i} {hp}: VAL stable {val['stable']:.2f} err {val['err']:.3f} steady {val['steady']:.3f} "
		    f"fails {val['fails']}/{len(units) * v_eps} | train {t_train:.0f}s val {rows[-1]['val_s']:.0f}s")
	best = B.select(rows)
	sel = MlpPayload.load(os.path.join(DATA, f"{k}__hp{best}.npz"))
	sel.meta["selected_on"] = "VAL (in-range preset): fewest fails, then err, then steady"
	sel.save(out)
	json.dump(dict(cid=k, paired=tag, val_units=units, val_episodes=v_eps, selected=best, rows=rows, grid=B.HP_GRID,
	               dr=fields, dr_flags=DR_FLAGS), open(os.path.join(DATA, f"{k}__val.json"), "w"), indent=1, default=float)
	log(f"{k}: selected hp{best} {B.HP_GRID[best]} on VAL -> {out}")


if __name__ == "__main__":
	main()
