"""CTRL-168 driver: the Differentiable Weightless Controller rival (docs/ctrl168_dwc_baseline_design.md). Paired per seed
with the paper set's run sN (registry/mlp_ids.py PAIRS['dwc']; Luiz D1), under its argv / EpisodeConfig verbatim
(rivals/mlp_trainer.load_pair). Observation = "feat", the WNN's own feature vector (equal information).

  python -m wnn.control_bench.rivals.dwc_trainer dagger --seed N [--hp auto|grid|fixed|paper] [--base-arm ARM]
            [--rounds R --episodes E --folds K --val-units U --val-episodes V (SMOKE ONLY)] [--device cpu|mps|auto]
      B1: DAgger against the paired run's teacher and budget (DwcDaggerTrainer). --hp (Luiz D3; dwc/dwc_hp_grid.py):
        grid  = the 4 configs, each scored on the run's 20 VAL units; writes mlpdwcb1_sN__hp<i>.npz + __val.yaml (s1-s3);
        fixed = the config `pick` chose (dwcb1_pick.yaml; refused before it exists), deployed as mlpdwcb1_sN.npz;
        paper = config 0 (lr 3e-4, 4 epochs); auto (default) = grid on s1-s3, fixed on s4+.
        --arm b1x (CTRL-181) = the one declared LARGE config (16,384 LUTs per layer, robust scaling): mlpdwcb1x_sN, no grid.
  python -m wnn.control_bench.rivals.dwc_trainer pick
      the POOLED VAL pick over s1-s3 -> dwcb1_pick.yaml, and mlpdwcb1_s{1,2,3}.npz = the picked config's heads.
  python -m wnn.control_bench.rivals.dwc_trainer sac --seed N [--steps S] [--n-envs E] [--device mps|cpu|auto] ...
      B2: SAC + EFD with float critics (the paper's learner, CleanRL HPs, 1M steps) on the Rust RL env (PpoEnvBatch, the
      SF-PPO rival's env and reward); deploys the FINAL checkpoint (CTRL-110 ruling §3.1). Luiz D2: n = 10, MPS.

TEST is never read here (allin / track score the deployed mlpdwc*_sN.npz). The last line of a finished training is
'MLP <id> TRAIN done (<N> min)', the line the experiment driver's [[controller]] wait_for and the table's train-minutes
column read (the campaign appends the trainer's output to runs.log, as run_mlp.sh does).
"""
import argparse
import dataclasses as dc
import os
import shutil
import time

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")   # CPU scorer by default (the GPU belongs to the IDS worker); ABI 109 has the Metal twin
from wnn.control_bench.registry import mlp_ids as M
from wnn.control_bench.registry import run_log as T
from wnn.control_bench.rivals import mlp_trainer as B
from wnn.control_bench.rivals.dwc import dwc_hp_grid as G
from wnn.io import research_yaml as ry

PAIRS = ("dwc", "dwcp", "day")                  # the paper set (default) | the CTRL-172 pilot seeds (amendment A3) | CTRL-219, the ordinary day
DECLARED_SAC_STEPS = 1_000_000                  # the paper's budget (Kresse & Lampert 2026 Sec. 4, CleanRL SAC)
PICK_FILE = "dwcb1_pick.yaml"


def log(msg):
	print(f"[ctrl168 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def base_arm(o) -> str:
	arm = o.base_arm or M.PAIRS[o.pair]["base_arm"]
	if arm is None:
		raise SystemExit("[ctrl168] the paper-set arm is not defined yet (mlp_ids.PAPER_SET_ARM, CTRL-167): pass --base-arm "
		                 "explicitly (smoke) or set it once CTRL-167 names it")
	return arm


def day_of(o):
	"""CTRL-219: the flight conditions the pair names; None = the paired run's own."""
	return M.PAIRS[o.pair].get("ordinary_day")


def paired(seed: int, arm: str, day=None):
	tag, a, ec0, spec, seeds = B.load_pair(seed, arm)
	thr = B.thresholds_for(a, ec0, spec, seeds)
	return tag, a, ec0, spec, seeds, thr, B.train_evaluator(a, ec0, spec, seeds, thr, day)


def resolve_device(want: str, gpu_util_max: float) -> str:
	import torch
	from wnn.control.gpu_gate import pick_device
	dev, why = pick_device(torch, want, gpu_util_max)
	log(f"device {dev} ({why}; fixed for the run)")
	return str(dev)


def train_done(cid: str, t0: float) -> None:
	log(f"MLP {cid} TRAIN done ({round((time.time() - t0) / 60)} min)")


# ---- B1 ------------------------------------------------------------------------------------------------------------

def hp_plan(o) -> list:
	if o.arm == "b1x":
		return [0]
	mode = o.hp if o.hp != "auto" else ("grid" if o.seed in G.GRID_SEEDS else "fixed")
	if mode == "grid":
		return list(range(len(G.GRID)))
	if mode == "paper":
		return [G.PAPER]
	path = os.path.join(o.out_dir, PICK_FILE)
	if not os.path.exists(path):
		raise SystemExit(f"[ctrl168] --hp fixed: {path} does not exist (fly the grid on s1-s3, then `pick`)")
	return [int(ry.load(path)["picked"])]


def b1_config(o, arm, i: int, dev: str, neutral: float):
	from wnn.control_bench.rivals.dwc.dwc_config import DwcConfig
	from wnn.control_bench.rivals.dwc.dwc_fit_config import DwcFitConfig
	hp, large = G.GRIDS[o.arm][i], o.arm == "b1x"
	circuit = {k: v for k, v in hp.items() if k not in G.FIT_KEYS}
	arch = DwcConfig(squash="clamp01", beta_init=neutral, seed=o.seed * 1000 + i, **circuit)
	snaps = os.path.join(o.snapshot_root or o.out_dir, f"snapshots_{o.pair}{o.arm}_s{o.seed}") if large else ""
	return arch, DwcFitConfig(lr=hp["lr"], epochs=hp["epochs"], seed=o.seed * 1000 + i, device=dev, fused=large, snapshot_dir=snaps)


def decode_neutral(ev, spec) -> float:
	"""The decode NEUTRAL (B1's declared beta init: the untrained head = the empty WNN's hold policy)."""
	from wnn.control.evaluator import random_connectivity
	return float(ev.new_train_controller(spec, *random_connectivity(spec, seed=0)).neutral_decode)


def run_dagger(o):
	cid, arm = f"mlp{o.pair}{o.arm}_s{o.seed}", base_arm(o)
	hps = hp_plan(o)
	smoke = any(v is not None for v in (o.rounds, o.episodes, o.folds, o.val_units, o.val_episodes))
	log(f"{cid}: B1 DAgger-DWC paired with {arm}_s{o.seed} | HP configs {hps} of {G.GRIDS[o.arm]}" + (" | SMOKE (not a cohort result)" if smoke else ""))
	if o.dry_run:
		return
	t0 = time.time()
	tag, a, ec0, spec, seeds, thr, ev = paired(o.seed, arm, day_of(o))
	units = T.val_units(tag)[: (o.val_units or 20)]
	v_eps = int(o.val_episodes or a.test_episodes)
	folds = [seeds.train * 100 + k for k in range(int(a.num_eval_folds))][: (o.folds or int(a.num_eval_folds))]
	dev = resolve_device(o.device, 25.0)
	neutral = decode_neutral(ev, spec)
	os.makedirs(o.out_dir, exist_ok=True)
	rows = []
	for i in hps:
		rows.append(train_one(o, cid, tag, i, b1_config(o, arm, i, dev, neutral), ev, folds, (a, ec0, spec, thr, units, v_eps), smoke))
	ry.dump(dict(cid=cid, paired=tag, val_units=units, val_episodes=v_eps, smoke=smoke, rows=rows, grid=list(G.GRIDS[o.arm]), rule=G.RULE if o.arm == "b1" else "one declared config"),
	        os.path.join(o.out_dir, f"{cid}__val.yaml"), default=float)
	if len(hps) == 1:
		shutil.copyfile(os.path.join(o.out_dir, f"{cid}__hp{hps[0]}.npz"), os.path.join(o.out_dir, f"{cid}.npz"))
		log(f"{cid}: deployed config {hps[0]} -> {cid}.npz")
	else:
		log(f"{cid}: grid flown; the deployed head waits for `pick` (pooled over s1-s3, VAL only)")
	train_done(cid, t0)


def train_one(o, cid, tag, i, cfgs, ev, folds, val_ctx, smoke) -> dict:
	from wnn.control_bench.rivals.dwc.dwc_dagger_trainer import DwcDaggerTrainer
	a, ec0, spec, thr, units, v_eps = val_ctx
	t0 = time.time()
	payload, stats, fitter = DwcDaggerTrainer(ev, cfgs[0], cfgs[1], o.rounds, o.episodes).train(folds, log=log)
	t_train = time.time() - t0
	payload.meta.update(dict(cid=cid, hp=i, paired=tag, smoke=smoke, cost=payload.cost(), **({"ordinary_day": day_of(o)} if day_of(o) else {})))
	payload.save(os.path.join(o.out_dir, f"{cid}__hp{i}.npz"))
	t1 = time.time()
	val = B.summary(B.score_units(a, ec0, spec, thr, payload, units, v_eps, day_of(o)))
	n = len(units) * v_eps
	log(f"  hp{i} {G.GRIDS[o.arm][i]}: VAL stable {val['stable']:.2f} err {val['err']:.3f} steady {val['steady']:.3f} pos {val['pos']:.4f} "
	    f"fails {val['fails']}/{n} track-fail {val['track_fail']}/{n} | train {t_train:.0f}s val {time.time() - t1:.0f}s")
	return dict(hp=i, cfg=G.GRIDS[o.arm][i], val=val, train_s=round(t_train, 1), val_s=round(time.time() - t1, 1), records=fitter.n_records,
	            fit_log=fitter.fit_log[-3:], folds=stats)


def run_pick(o):
	cid = lambda s: f"mlp{o.pair}b1_s{s}"
	by_seed = {s: ry.load(os.path.join(o.out_dir, f"{cid(s)}__val.yaml"))["rows"] for s in G.GRID_SEEDS}
	table = G.pooled(by_seed)
	best = G.pick(by_seed)
	ry.dump(dict(picked=best, cfg=G.GRID[best], rule=G.RULE, pooled=[dict(hp=i, fails=f, err=e, steady=st) for i, f, e, st in table],
	             seeds=list(G.GRID_SEEDS)), os.path.join(o.out_dir, PICK_FILE), default=float)
	for s in G.GRID_SEEDS:
		shutil.copyfile(os.path.join(o.out_dir, f"{cid(s)}__hp{best}.npz"), os.path.join(o.out_dir, f"{cid(s)}.npz"))
	for i, f, e, st in table:
		log(f"  hp{i} {G.GRID[i]}: pooled VAL fails {f} err {e:.3f} steady {st:.3f}" + ("  <- PICKED" if i == best else ""))
	log(f"picked config {best} {G.GRID[best]} ({G.RULE}); s1-s3 deploy it, s4-s30 train it alone (--hp fixed)")


# ---- B2 ------------------------------------------------------------------------------------------------------------

def template_controller(ev, spec):
	"""A controller carrying an obs-"feat" head: the RL env reads its observation spec (never its weights)."""
	from wnn.control.evaluator import random_connectivity
	from wnn.control_bench.rivals.dwc.dwc_config import DwcConfig
	from wnn.control_bench.rivals.dwc.dwc_policy import DwcPolicy
	sc, oc = random_connectivity(spec, seed=0)
	c = ev.new_train_controller(spec, sc, oc)
	DwcPolicy(DwcConfig(sizes=(64, 64), bits=7), int(c.mlp_obs_dim("feat")), int(spec.num_motors)).eval().payload("feat").attach(c)
	return c


def run_sac(o):
	from wnn.control._accel import PpoEnvBatch
	from wnn.control_bench.rivals.dwc.dwc_config import DwcConfig
	from wnn.control_bench.rivals.dwc.dwc_sac_trainer import DwcSacTrainer
	from wnn.control_bench.rivals.dwc.sac_config import SacConfig
	cid, smoke, arm = f"mlp{o.pair}b2_s{o.seed}", o.steps != DECLARED_SAC_STEPS, base_arm(o)
	sac = SacConfig(total_steps=o.steps, n_envs=o.n_envs, episode_s=o.episode_s, threads=o.threads, torch_threads=o.torch_threads,
	                seed=o.seed, ckpt_every=min(SacConfig.ckpt_every, o.steps), learning_starts=min(SacConfig.learning_starts, o.steps // 2))
	arch = DwcConfig(squash="tanh01", seed=o.seed)
	log(f"{cid}: B2 SAC-DWC paired with {arm}_s{o.seed} | {arch} | {sac}" + (" | SMOKE (not a cohort result)" if smoke else ""))
	if o.dry_run:
		return
	t0 = time.time()
	tag, a, ec0, spec, seeds, thr, ev = paired(o.seed, arm, day_of(o))
	c = template_controller(ev, spec)
	cfg = ev.packed_train_config()
	env = PpoEnvBatch(c, cfg, sac.n_envs, seeds.train * 100 + 77, episode_steps=int(round(sac.episode_s / float(cfg.dt))),
	                  tilt_deg=sac.tilt_deg, crash_m=sac.crash_m, threads=sac.threads)
	sac = dc.replace(sac, device=resolve_device(o.device, sac.gpu_util_max))
	os.makedirs(o.out_dir, exist_ok=True)
	meta = dict(cid=cid, paired=tag, smoke=smoke, arch=dc.asdict(arch), sac=dc.asdict(sac), **({"ordinary_day": day_of(o)} if day_of(o) else {}))

	def on_ckpt(step, payload):
		payload.meta.update(meta)
		payload.save(os.path.join(o.out_dir, f"{cid}__ckpt{step}.npz"))

	tr = DwcSacTrainer(env, sac, arch, log=log)
	hist = tr.train(sac.total_steps, on_ckpt)
	final = tr.payload(dict(meta, step=sac.total_steps, selected_on="FINAL checkpoint at the declared budget"))
	final.save(os.path.join(o.out_dir, f"{cid}.npz"))
	ry.dump(dict(meta, train_s=round(time.time() - t0, 1), history=hist, cost=final.cost()),
	        os.path.join(o.out_dir, f"{cid}__sac.yaml"), default=float)
	train_done(cid, t0)


def parser():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	sub = ap.add_subparsers(dest="cmd", required=True)
	for name in ("dagger", "pick", "sac"):
		p = sub.add_parser(name)
		p.add_argument("--pair", choices=PAIRS, default=PAIRS[0])
		p.add_argument("--out-dir", default=None, help="default: the pair's data folder")
		if name == "pick":
			continue
		p.add_argument("--seed", type=int, required=True)
		p.add_argument("--base-arm", default=None, help="default: mlp_ids.PAPER_SET_ARM (CTRL-167)")
		p.add_argument("--device", choices=("cpu", "mps", "auto"), default="auto")
		p.add_argument("--dry-run", action="store_true")
	d = sub.choices["dagger"]
	d.add_argument("--arm", choices=tuple(G.GRIDS), default="b1", help="b1x = CTRL-181: the DWC paper's largest circuit, robust scaling")
	d.add_argument("--snapshot-root", default=None, help="b1x: where one fold's round snapshots go (about 100 GB; default --out-dir)")
	d.add_argument("--hp", choices=("auto", "grid", "fixed", "paper"), default="auto")
	for flag in ("--rounds", "--episodes", "--folds", "--val-units", "--val-episodes"):
		d.add_argument(flag, type=int, default=None, help="SMOKE ONLY")
	s = sub.choices["sac"]
	s.add_argument("--steps", type=int, default=DECLARED_SAC_STEPS)
	s.add_argument("--n-envs", type=int, default=1)
	s.add_argument("--episode-s", type=float, default=5.0)
	s.add_argument("--threads", type=int, default=2)
	s.add_argument("--torch-threads", type=int, default=2)
	return ap


def main():
	o = parser().parse_args()
	o.out_dir = o.out_dir or M.PAIRS[o.pair]["data"]
	{"dagger": run_dagger, "pick": run_pick, "sac": run_sac}[o.cmd](o)


if __name__ == "__main__":
	main()
