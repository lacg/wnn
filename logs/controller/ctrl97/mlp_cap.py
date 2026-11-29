"""CTRL-97 step 1: the CAPPED MLP — no retraining. REPORT-ONLY.

  mlp_cap.py <arm a|b|c> <seed 1..3> [--q 99.5] [--eps 48]

For the VAL-selected head mlp<arm>_s<N> (ctrl84/data): fly the head itself (the student) on the 5 TRAINING fold seeds
(train_seed*100 + k, k < 5 — the seeds its DAgger trained on) under its OWN training conditions (the paired l2bnm sN
argv, nominal = in-range), <eps> episodes each, and record the features it visits (ram_controller.sample_student_features,
the training-cascade sampler). Cap = each hidden unit's activation clamped to its p<q> over those TRAIN features.
No VAL / TEST unit is touched. The capped net is the EXACT doubled 2-hidden-layer ReLU net of the CTRL-96 audit
(ctrl96/probe.py saturated(): min(relu(a), M) = relu(a) - relu(a - M); checked against numpy, max |d| <= 1e-3, else exit),
so it flies through the same Rust MLP head (2 hidden layers) — no Rust change.
Writes ctrl97/data/mlp<arm>cap_s<N>.npz (the scorable id mlp<arm>cap_s<N>, ctrl84/mlp_ids.py) + .json (caps, sizes).
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common97 import *
sys.path.insert(0, os.path.join(LOGS, "ctrl96"))
import probe as P96   # saturated() / np_forward (the audit's exact construction)
import mlp_baseline as B


def train_features(seed, mlp, eps):
	from wnn.control import _accel as ra
	from wnn.control.evaluator import random_connectivity
	tag, a, ec0, spec, seeds = B.load_pair(seed)
	M.check_base_train(ec0)   # the head's own training conditions (nominal, no spread)
	thr = B.thresholds_for(a, ec0, spec, seeds)
	ev = B.train_evaluator(a, ec0, spec, seeds, thr)
	sc, oc = random_connectivity(spec, seed=0)
	c = ev.new_train_controller(spec, sc, oc)
	mlp.attach(c)
	cfg = ev.packed_train_config()
	folds = [seeds.train * 100 + k for k in range(int(a.num_eval_folds))]
	X = [np.asarray(ra.sample_student_features(c, cfg, eps, f), dtype=np.float64).T for f in folds]
	return tag, folds, np.vstack(X)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("arm", choices=("a", "b", "c"))
	ap.add_argument("seed", type=int, choices=(1, 2, 3))
	ap.add_argument("--q", type=float, default=99.5)
	ap.add_argument("--eps", type=int, default=48)
	o = ap.parse_args()
	from wnn.control.mlp_payload import MlpPayload
	k0, k = f"mlp{o.arm}_s{o.seed}", f"mlp{o.arm}cap_s{o.seed}"
	out = M.payload_path(k)
	if os.path.exists(out):
		print(f"[ctrl97 cap] {k}: exists, skipped"); return
	t0 = time.time()
	p = MlpPayload.load(M.payload_path(k0))
	tag, folds, X = train_features(o.seed, p, o.eps)
	s, d, (M1, M2) = P96.saturated(p, X, o.q)
	s.meta.update(dict(cid=k, base=k0, cap_q=o.q, cap_source="TRAIN fold seeds %s x %d eps, student-flown, nominal" % (folds, o.eps)))
	os.makedirs(os.path.dirname(out), exist_ok=True)
	s.save(out)
	info = dict(controller=k, base=k0, paired=tag, q=o.q, train_folds=folds, eps_per_fold=o.eps, rows=int(len(X)),
	            exact_maxdiff=d, hidden_in=list(p.hidden), hidden_out=list(s.hidden),
	            cap_l1=dict(min=float(M1.min()), median=float(np.median(M1)), max=float(M1.max()), dead=int((M1 <= 0).sum())),
	            cap_l2=dict(min=float(M2.min()), median=float(np.median(M2)), max=float(M2.max()), dead=int((M2 <= 0).sum())),
	            wall_s=round(time.time() - t0, 1))
	json.dump(info, open(out.replace(".npz", ".json"), "w"), indent=1)
	print(f"[ctrl97 cap] {k}: {len(X)} TRAIN feature rows (folds {folds[0]}..{folds[-1]} x {o.eps} eps) -> caps p{o.q}; "
	      f"hidden {tuple(p.hidden)} -> {tuple(s.hidden)}, exact max|d| {d:.2e} | {info['wall_s']}s -> {out}", flush=True)


if __name__ == "__main__":
	main()
