"""CTRL-110 Step 2: train the SimpleFlight head with PPO (its own learner) on the Rust env, paired with the TR sN run.
REPORT-ONLY training driver (no TEST read here: the campaign scores the selected head with allin.py / track.py).

  ppo_sf.py --seed N [--arm r] [--iterations I] [--n-envs E] [--rollout-len L] [--episode-s S] [--threads T]
            [--device auto|cpu|mps] [--gpu-util-max P] [--select-last K] [--val-units U] [--val-episodes V]
            [--out-dir DIR] [--dry-run]

PAIRING (the CTRL-108 rule, ctrl84/mlp_baseline.py): the paired TR sN run's own argv / EpisodeConfig (plant, lab-mocap
position sensor, the figure-8 TRAIN mix with its holds, weather, CTBR delta-law decode and the inner rate loop) via
the SAME evaluator construction, so the PPO head flies exactly the plant its WNN and DAgger rivals fly. The env
(ram_controller.PpoEnvBatch) draws each episode as the DAgger trainer does; the reward is SimpleFlight's
r_task + 0.4 r_smooth (controller/ppo_env.rs). DEVIATION from the paper (stated): the training references are OUR
figure-8 mix, not SimpleFlight's polynomial + zigzag mix (that needs new reference kinds — CTRL-110 open item), so
the figure-8 is NOT out of distribution here — exactly as for the WNN and the DAgger rivals (a paired comparison).

SELECTION (VAL only, the CTRL-84 rule): a checkpoint every --ckpt-every iterations; the last --select-last are scored
on the run's 20 VAL units (its VAL figure) and the fewest-fails / err / steady one is kept. TEST is never touched here.

LIGHT, LOW PRIORITY (Luiz 04/12): run it under `nice -n 19`; the env uses --threads rayon workers (default 2) and torch
--threads; the update runs on MPS only while the GPU is at <= --gpu-util-max % (wnn/control/gpu_gate.py), else on the
CPU — no GPU reservation, never a block on the IDS worker.

Writes (out-dir, default mlp_ids.PAIRS['trsf']['data']): mlptrsf<arm>_s<N>__ckpt<it>.npz, mlptrsf<arm>_s<N>.npz (the
VAL-selected head), mlptrsf<arm>_s<N>__val.json (the CTRL-84 __val.json shape: rows per checkpoint + selection) and
mlptrsf<arm>_s<N>__ppo.json (the per-iteration training log).
"""
import argparse, dataclasses as dc, json, os, sys, time

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")  # CPU scorer for VAL (the GPU belongs to the IDS worker)
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "logs", "controller", "ctrl83"))
sys.path.insert(0, os.path.join(REPO, "logs", "controller", "ctrl84"))
import mlp_ids as M
import mlp_baseline as B

PAIR = "trsf"


def log(msg):
	print(f"[ctrl110 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_env(ev, spec, arm, cfg_ppo, seed):
	"""The template controller (the paired spec + an SF head: the env reads its observation, never its weights) and
	the PPO env on the paired run's packed training config."""
	from wnn.control._accel import PpoEnvBatch
	from wnn.control.evaluator import random_connectivity
	from wnn.control.mlp_fitter import MlpFitConfig, MlpFitter
	sc, oc = random_connectivity(spec, seed=0)
	c = ev.new_train_controller(spec, sc, oc)
	nf = int(c.mlp_obs_dim(arm["obs"]))
	MlpFitter(MlpFitConfig(hidden=arm["hidden"], activation=arm["kind"], obs=arm["obs"], device="cpu"), nf,
	          int(spec.num_motors), float(c.neutral_decode)).payload().attach(c)
	cfg = ev.packed_train_config()
	steps = int(round(cfg_ppo.episode_s / float(cfg.dt)))
	env = PpoEnvBatch(c, cfg, int(cfg_ppo.n_envs), int(seed), episode_steps=steps, tilt_deg=cfg_ppo.tilt_deg,
	                  k_task=cfg_ppo.k_task, lambda_smooth=cfg_ppo.lambda_smooth, crash_m=cfg_ppo.crash_m,
	                  threads=int(cfg_ppo.threads))
	return env, c


def select_on_val(a, ec0, spec, thr, ckpts, units, v_eps):
	"""Score the candidate checkpoints on VAL; the CTRL-84 rule picks one. -> (rows, selected index)."""
	from wnn.control.mlp_payload import MlpPayload
	rows = []
	for i, (it, path) in enumerate(ckpts):
		t0 = time.time()
		val = B.summary(B.score_units(a, ec0, spec, thr, MlpPayload.load(path), units, v_eps))
		rows.append(dict(hp=i, cfg=dict(iteration=it), val=val, val_s=round(time.time() - t0, 1)))
		log(f"  ckpt it {it}: VAL stable {val['stable']:.2f} err {val['err']:.3f} steady {val['steady']:.3f} "
		    f"pos {val['pos']:.4f} fails {val['fails']}/{len(units) * v_eps} | {rows[-1]['val_s']:.0f}s")
	return rows, B.select(rows)


def parse():
	from wnn.control.ppo_config import PpoConfig
	d = PpoConfig()
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--seed", type=int, choices=M.SEEDS, required=True)
	ap.add_argument("--arm", default="r", help="a method='ppo' arm of mlp_ids.PAIRS['trsf']")
	for name, typ in (("iterations", int), ("n_envs", int), ("rollout_len", int), ("episode_s", float), ("threads", int),
	                  ("torch_threads", int), ("gpu_util_max", float), ("ckpt_every", int), ("lr", float)):
		ap.add_argument("--" + name.replace("_", "-"), type=typ, default=getattr(d, name))
	ap.add_argument("--device", choices=("auto", "cpu", "mps"), default=d.device)
	ap.add_argument("--select-last", type=int, default=4, help="checkpoints scored on VAL at the end")
	ap.add_argument("--val-units", type=int, default=None, help="SMOKE ONLY: the first U VAL units")
	ap.add_argument("--val-episodes", type=int, default=None, help="SMOKE ONLY: episodes per VAL unit")
	ap.add_argument("--out-dir", default=None)
	ap.add_argument("--dry-run", action="store_true")
	return ap.parse_args(), d


def main():
	o, d = parse()
	P = M.PAIRS[PAIR]
	arm = M.arm_spec(P["arms"], o.arm)
	if arm["method"] != "ppo":
		sys.exit(f"--arm {o.arm}: a {arm['method']} arm (train it with ctrl84/mlp_baseline.py --pair {PAIR})")
	cfg_ppo = dc.replace(d, hidden=arm["hidden"], kind=arm["kind"], obs=arm["obs"], seed=o.seed, device=o.device,
	                     **{k: getattr(o, k) for k in ("iterations", "n_envs", "rollout_len", "episode_s", "threads",
	                                                    "torch_threads", "gpu_util_max", "ckpt_every", "lr")})
	out = o.out_dir or P["data"]
	cid = f"mlp{PAIR}{o.arm}_s{o.seed}"
	smoke = o.val_units is not None or o.val_episodes is not None or cfg_ppo.iterations < d.iterations
	import ctrl_gap_student_trace as T
	tag, a, ec0, spec, seeds = B.load_pair(o.seed, P["base_arm"])
	spread = M.pair_train_conditions(PAIR, ec0)
	units = T.val_units(tag)[: (o.val_units or 20)]
	v_eps = int(o.val_episodes or a.test_episodes)
	batch = cfg_ppo.n_envs * cfg_ppo.rollout_len
	log(f"{cid}: paired WNN {tag} | obs {arm['obs']} -> {arm['hidden']} {arm['kind']} | PPO {cfg_ppo.iterations} it x "
	    f"{cfg_ppo.n_envs} envs x {cfg_ppo.rollout_len} dec = {batch} dec/it ({cfg_ppo.iterations * batch:.3g} decisions) | "
	    f"episodes {cfg_ppo.episode_s:g} s | reward exp(-{cfg_ppo.k_task:g} d) + {cfg_ppo.lambda_smooth:g} exp(-|du|) | "
	    f"threads env {cfg_ppo.threads} torch {cfg_ppo.torch_threads} | device {cfg_ppo.device} (GPU <= {cfg_ppo.gpu_util_max:g}%)"
	    + (" | SMOKE (shrunk; not a cohort result)" if smoke else ""))
	log(f"  training conditions (= {P['base_arm']}): {spread}")
	if o.dry_run:
		log("dry run: nothing trained or scored")
		return
	run(o, cfg_ppo, arm, cid, out, tag, a, ec0, spec, seeds, units, v_eps, smoke)


def run(o, cfg_ppo, arm, cid, out, tag, a, ec0, spec, seeds, units, v_eps, smoke):
	from wnn.control.ppo_trainer import PpoTrainer
	os.makedirs(out, exist_ok=True)
	thr = B.thresholds_for(a, ec0, spec, seeds)
	ev = B.train_evaluator(a, ec0, spec, seeds, thr)
	env, c = build_env(ev, spec, arm, cfg_ppo, seeds.train * 100 + 77)
	tr = PpoTrainer(env, cfg_ppo, float(c.neutral_decode), c.mlp_head_obs(), log=log)
	ckpts = []

	def on_ckpt(it, payload):
		payload.meta.update(dict(cid=cid, paired=tag, smoke=smoke, ppo=dc.asdict(cfg_ppo)))
		path = os.path.join(out, f"{cid}__ckpt{it}.npz")
		payload.save(path)
		ckpts.append((it, path))

	t0 = time.time()
	hist = tr.train(cfg_ppo.iterations, on_ckpt)
	t_train = time.time() - t0
	json.dump(dict(cid=cid, paired=tag, cfg=dc.asdict(cfg_ppo), train_s=round(t_train, 1), history=hist),
	          open(os.path.join(out, f"{cid}__ppo.json"), "w"), indent=1, default=float)
	rows, best = select_on_val(a, ec0, spec, thr, ckpts[-int(o.select_last):], units, v_eps)
	from wnn.control.mlp_payload import MlpPayload
	sel = MlpPayload.load(ckpts[-int(o.select_last):][best][1])
	sel.meta["selected_on"] = "VAL: fewest fails, then err, then steady (among the last checkpoints)"
	sel.save(os.path.join(out, f"{cid}.npz"))
	json.dump(dict(cid=cid, paired=tag, val_units=units, val_episodes=v_eps, smoke=smoke, selected=best, rows=rows,
	               grid=[r["cfg"] for r in rows], train_s=round(t_train, 1)),
	          open(os.path.join(out, f"{cid}__val.json"), "w"), indent=1, default=float)
	log(f"{cid}: trained {t_train / 3600:.2f} h; selected checkpoint it {rows[best]['cfg']['iteration']} on VAL -> {out}/{cid}.npz")


if __name__ == "__main__":
	main()
