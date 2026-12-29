"""CTRL-110 Step 2: train the SimpleFlight head with PPO (its own learner) on the Rust env, paired with the TR sN run.
REPORT-ONLY training driver (no TEST read here: the campaign scores the deployed head with allin.py / track.py).

  python -m wnn.control_bench.rivals.ppo_trainer --seed N --iterations I [--arm r] [--n-envs E] [--rollout-len L] [--episode-s S] [--threads T]
            [--device auto|cpu|mps] [--gpu-util-max P] [--check-last K] [--val-units U] [--val-episodes V]
            [--out-dir DIR] [--dry-run]

PAIRING (the CTRL-108 rule, rivals/mlp_trainer.py): the paired TR sN run's own argv / EpisodeConfig (plant, lab-mocap
position sensor, the figure-8 TRAIN mix with its holds, weather, CTBR delta-law decode and the inner rate loop) via
the SAME evaluator construction, so the PPO head flies exactly the plant its WNN and DAgger rivals fly. The env
(ram_controller.PpoEnvBatch) draws each episode as the DAgger trainer does; the reward is SimpleFlight's CODE reward
5e^-d (1 + r_up + r_spin) + 2 r_smooth (controller/ppo_env.rs sf_reward; paper eq. 4 is it / 5). DEVIATION from the paper (stated): the training references are OUR
figure-8 mix, not SimpleFlight's polynomial + zigzag mix (that needs new reference kinds — CTRL-110 open item), so
the figure-8 is NOT out of distribution here — exactly as for the WNN and the DAgger rivals (a paired comparison).

SELECTION (experiment-design ruling 04/12/2026, docs/ctrl110_ppo_selection_ruling.md §3.1): the deployed head is the
FINAL checkpoint at --iterations, the budget DECLARED in the recipe (mlp_ids.PAIRS['trsf'] arm spec "iterations"; the
campaign passes it) before the seeds launch — as SimpleFlight (checkpoint_final.pt) and the literature do. The last
--check-last checkpoints are scored on the run's 20 VAL units as a LOGGED LATE-COLLAPSE CHECK only (incl. track-fail
and the err split roll/pitch/yaw): it never picks the head. VAL may tune HPs (lr, iterations) — declared before launch.
TEST is never touched here.

LIGHT, LOW PRIORITY (Luiz 04/12): run it under `nice -n 19`; the env uses --threads rayon workers (default 2) and torch
--threads; the update runs on MPS only while the GPU is at <= --gpu-util-max % (wnn/control/gpu_gate.py), else on the
CPU — no GPU reservation, never a block on the IDS worker.

Writes (out-dir, default mlp_ids.PAIRS['trsf']['data']): mlptrsf<arm>_s<N>__ckpt<it>.npz, mlptrsf<arm>_s<N>.npz (the
FINAL checkpoint), mlptrsf<arm>_s<N>__val.yaml (the late-collapse check rows; `selected` = the final checkpoint's row)
and mlptrsf<arm>_s<N>__ppo.yaml (the per-iteration training log).
"""
import argparse, dataclasses as dc, os, sys, time

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")  # CPU scorer for VAL (the GPU belongs to the IDS worker)
from wnn.control_bench.registry import mlp_ids as M
from wnn.control_bench.registry import run_log as T
from wnn.control_bench.rivals import mlp_trainer as B
from wnn.io import research_yaml as ry

PAIR = "trsf"   # the default pair (CTRL-110); CTRL-167 --pair pssf = the paper set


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
	                  crash_m=cfg_ppo.crash_m, threads=int(cfg_ppo.threads))
	return env, c


def late_collapse_check(a, ec0, spec, thr, ckpts, units, v_eps, day=None):
	"""Score the last checkpoints on VAL — a LOGGED diagnostic only (ruling §3.1): it never picks the head."""
	from wnn.control.mlp_payload import MlpPayload
	rows = []
	for i, (it, path) in enumerate(ckpts):
		t0 = time.time()
		val = B.summary(B.score_units(a, ec0, spec, thr, MlpPayload.load(path), units, v_eps, day))
		rows.append(dict(hp=i, cfg=dict(iteration=it), val=val, val_s=round(time.time() - t0, 1)))
		n = len(units) * v_eps
		log(f"  [late-collapse check] ckpt it {it}: VAL pos {val['pos']:.4f} track-fail {val['track_fail']}/{n} | "
		    f"stable {val['stable']:.2f} err {val['err']:.3f} (roll {val['err_roll']:.2f} pitch {val['err_pitch']:.2f} "
		    f"yaw {val['err_yaw']:.2f}) steady {val['steady']:.3f} fails {val['fails']}/{n} | {rows[-1]['val_s']:.0f}s")
	return rows


def parse():
	from wnn.control.ppo_config import PpoConfig
	d = PpoConfig()
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--seed", type=int, choices=M.all_seeds(), required=True)
	ap.add_argument("--pair", choices=sorted(M.PAIRS), default=PAIR, help="mlp_ids.PAIRS key (CTRL-167: pssf = the paper set)")
	ap.add_argument("--arm", default="r", help="a method='ppo' arm of mlp_ids.PAIRS[--pair]")
	for name, typ in (("iterations", int), ("n_envs", int), ("rollout_len", int), ("episode_s", float), ("threads", int),
	                  ("torch_threads", int), ("gpu_util_max", float), ("ckpt_every", int), ("lr", float)):
		ap.add_argument("--" + name.replace("_", "-"), type=typ, default=getattr(d, name))
	ap.add_argument("--device", choices=("auto", "cpu", "mps"), default=d.device)
	ap.add_argument("--check-last", type=int, default=4, help="last checkpoints scored on VAL as the logged late-collapse "
	                "check (never selects)")
	ap.add_argument("--val-units", type=int, default=None, help="SMOKE ONLY: the first U VAL units")
	ap.add_argument("--val-episodes", type=int, default=None, help="SMOKE ONLY: episodes per VAL unit")
	ap.add_argument("--out-dir", default=None)
	ap.add_argument("--dry-run", action="store_true")
	return ap.parse_args(), d


def main():
	o, d = parse()
	if o.iterations <= 0:
		sys.exit("--iterations: the DECLARED training budget (> 0) — the recipe's arm spec carries it (ruling §3.1)")
	P = M.PAIRS[o.pair]
	if o.arm not in P["arms"] or o.seed not in M.arm_seeds(P, o.arm):
		sys.exit(f"--pair {o.pair} --arm {o.arm} --seed {o.seed}: not an arm / seed of that pair")
	arm = M.arm_spec(P["arms"], o.arm)
	if arm["method"] != "ppo":
		sys.exit(f"--arm {o.arm}: a {arm['method']} arm (train it with python -m wnn.control_bench.rivals.mlp_trainer --pair {o.pair})")
	cfg_ppo = dc.replace(d, hidden=arm["hidden"], kind=arm["kind"], obs=arm["obs"], seed=o.seed, device=o.device,
	                     **{k: getattr(o, k) for k in ("iterations", "n_envs", "rollout_len", "episode_s", "threads",
	                                                    "torch_threads", "gpu_util_max", "ckpt_every", "lr")})
	out = o.out_dir or P["data"]
	cid = f"mlp{o.pair}{o.arm}_s{o.seed}"
	declared = arm.get("iterations")
	smoke = o.val_units is not None or o.val_episodes is not None or declared is None or cfg_ppo.iterations != int(declared)
	tag, a, ec0, spec, seeds = B.load_pair(o.seed, P["base_arm"])
	spread = M.pair_train_conditions(o.pair, ec0)
	units = T.val_units(tag)[: (o.val_units or 20)]
	v_eps = int(o.val_episodes or a.test_episodes)
	batch = cfg_ppo.n_envs * cfg_ppo.rollout_len
	log(f"{cid}: paired WNN {tag} | obs {arm['obs']} -> {arm['hidden']} {arm['kind']} | PPO {cfg_ppo.iterations} it x "
	    f"{cfg_ppo.n_envs} envs x {cfg_ppo.rollout_len} dec = {batch} dec/it ({cfg_ppo.iterations * batch:.3g} decisions) | "
	    f"episodes {cfg_ppo.episode_s:g} s | reward SimpleFlight code: 5e^-d (1 + r_up + r_spin) + 2 r_smooth | "
	    f"deploys the FINAL checkpoint (declared budget {declared}) | "
	    f"threads env {cfg_ppo.threads} torch {cfg_ppo.torch_threads} | device {cfg_ppo.device} (GPU <= {cfg_ppo.gpu_util_max:g}%)"
	    + (" | SMOKE (shrunk; not a cohort result)" if smoke else ""))
	log(f"  training conditions (= {P['base_arm']}): {spread}" + (f", flown on the ordinary day ({P['ordinary_day']})" if P.get("ordinary_day") else ""))
	if o.dry_run:
		log("dry run: nothing trained or scored")
		return
	run(o, cfg_ppo, arm, cid, out, tag, a, ec0, spec, seeds, units, v_eps, smoke)


def run(o, cfg_ppo, arm, cid, out, tag, a, ec0, spec, seeds, units, v_eps, smoke):
	from wnn.control.ppo_trainer import PpoTrainer
	os.makedirs(out, exist_ok=True)
	thr = B.thresholds_for(a, ec0, spec, seeds)
	day = M.PAIRS[o.pair].get("ordinary_day")
	ev = B.train_evaluator(a, ec0, spec, seeds, thr, day)
	env, c = build_env(ev, spec, arm, cfg_ppo, seeds.train * 100 + 77)
	tr = PpoTrainer(env, cfg_ppo, float(c.neutral_decode), c.mlp_head_obs(), log=log)
	ckpts = []

	def on_ckpt(it, payload):
		payload.meta.update(dict(cid=cid, paired=tag, smoke=smoke, ppo=dc.asdict(cfg_ppo), **({"ordinary_day": day} if day else {})))
		path = os.path.join(out, f"{cid}__ckpt{it}.npz")
		payload.save(path)
		ckpts.append((it, path))

	t0 = time.time()
	hist = tr.train(cfg_ppo.iterations, on_ckpt)
	t_train = time.time() - t0
	ry.dump(dict(cid=cid, paired=tag, cfg=dc.asdict(cfg_ppo), train_s=round(t_train, 1), history=hist),
	        os.path.join(out, f"{cid}__ppo.yaml"), default=float)
	from wnn.control.mlp_payload import MlpPayload
	final_it, final_path = ckpts[-1]
	if final_it != cfg_ppo.iterations:
		sys.exit(f"{cid}: the last checkpoint is it {final_it}, not the declared budget {cfg_ppo.iterations}")
	sel = MlpPayload.load(final_path)
	sel.meta["selected_on"] = f"FINAL checkpoint at the declared budget ({cfg_ppo.iterations} iterations; ruling §3.1)"
	sel.save(os.path.join(out, f"{cid}.npz"))
	checked = ckpts[-int(o.check_last):]
	rows = late_collapse_check(a, ec0, spec, thr, checked, units, v_eps, day)
	ry.dump(dict(cid=cid, paired=tag, val_units=units, val_episodes=v_eps, smoke=smoke, selected=len(rows) - 1,
	             selection="final checkpoint at the declared budget; rows = the late-collapse check (never selects)",
	             declared_iterations=cfg_ppo.iterations, rows=rows, grid=[r["cfg"] for r in rows], train_s=round(t_train, 1)),
	        os.path.join(out, f"{cid}__val.yaml"), default=float)
	log(f"{cid}: trained {t_train / 3600:.2f} h; deployed the FINAL checkpoint it {final_it} -> {out}/{cid}.npz")


if __name__ == "__main__":
	main()
