"""CTRL-168 driver: the Differentiable Weightless Controller rival (docs/ctrl168_dwc_baseline_design.md).

  python -m wnn.control_bench.rivals.dwc_trainer sac --seed N [--base-arm ARM] [--steps S] [--n-envs E] [--episode-s S]
            [--device cpu|mps|auto] [--threads T] [--torch-threads T] [--out-dir DIR] [--dry-run]
      B2: SAC + EFD surrogate gradients with float critics (the paper's learner, CleanRL HPs) on the Rust RL env
      (PpoEnvBatch, the SF-PPO rival's env and reward), paired with the base arm's sN run (argv / EpisodeConfig verbatim,
      rivals/mlp_trainer.load_pair). Observation = "feat", the WNN's own feature vector (equal information).
      Deploys the FINAL checkpoint at the declared budget (the CTRL-110 ruling §3.1 rule). Writes dwcb2_s<N>.npz,
      dwcb2_s<N>__ckpt<step>.npz, dwcb2_s<N>__sac.yaml.
  python -m wnn.control_bench.rivals.dwc_trainer dagger-tap --seed N [--base-arm ARM] [--rounds R --episodes E --folds K]
      B1 PLUMBING SMOKE ONLY (dwc/record_tap_fitter.py): the paired run's DAgger loop flown by an MLP head, every round's
      records also fitted by the DWC. Not B1 (needs the Rust DwcHead, design §5).

VAL / TEST: none here. Scoring a DWC (VAL late-collapse check, all-in, track) needs the Rust DwcHead (DwcPayload.attach
raises until then). Smoke flags (--steps / --rounds below the declared budget) mark the outputs SMOKE.
"""
import argparse
import dataclasses as dc
import os
import time

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")
from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.rivals import mlp_trainer as B
from wnn.io import research_yaml as ry

BASE_ARM = "l2bnmp_mocap_trpl2h5otb10twtmmg"   # TWTMMG, the tracking base since 19/12 (CTRL-159); the paper set may pick another
DECLARED_SAC_STEPS = 1_000_000                  # the paper's budget (Kresse & Lampert 2026 Sec. 4, CleanRL SAC)
OUT = os.path.join(str(BenchPaths.from_env().logs), "ctrl168", "data")


def log(msg):
	print(f"[ctrl168 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def template_controller(ev, spec):
	"""A controller carrying an obs-"feat" MLP head: the RL env / DAgger loop read the head's observation from it."""
	from wnn.control.evaluator import random_connectivity
	from wnn.control.mlp_fitter import MlpFitConfig, MlpFitter
	sc, oc = random_connectivity(spec, seed=0)
	c = ev.new_train_controller(spec, sc, oc)
	nf = int(c.mlp_obs_dim("feat"))
	fitter = MlpFitter(MlpFitConfig(hidden=(64, 64), obs="feat", device="cpu"), nf, int(spec.num_motors), float(c.neutral_decode))
	fitter.payload().attach(c)
	return c, fitter


def paired(seed: int, base_arm: str):
	tag, a, ec0, spec, seeds = B.load_pair(seed, base_arm)
	thr = B.thresholds_for(a, ec0, spec, seeds)
	return tag, a, spec, seeds, B.train_evaluator(a, ec0, spec, seeds, thr)


def resolve_device(want: str, gpu_util_max: float) -> str:
	import torch
	from wnn.control.gpu_gate import pick_device
	dev, why = pick_device(torch, want, gpu_util_max)
	log(f"device {dev} ({why}; fixed for the run)")
	return str(dev)


def run_sac(o):
	from wnn.control._accel import PpoEnvBatch
	from wnn.control_bench.rivals.dwc.dwc_config import DwcConfig
	from wnn.control_bench.rivals.dwc.dwc_sac_trainer import DwcSacTrainer
	from wnn.control_bench.rivals.dwc.sac_config import SacConfig
	cid, smoke = f"dwcb2_s{o.seed}", o.steps != DECLARED_SAC_STEPS
	sac = SacConfig(total_steps=o.steps, n_envs=o.n_envs, episode_s=o.episode_s, threads=o.threads, torch_threads=o.torch_threads,
	                seed=o.seed, ckpt_every=min(SacConfig.ckpt_every, o.steps), learning_starts=min(SacConfig.learning_starts, o.steps // 2))
	arch = DwcConfig(squash="tanh01", seed=o.seed)
	log(f"{cid}: B2 SAC-DWC paired with {o.base_arm}_s{o.seed} | {arch} | {sac}" + (" | SMOKE (not a cohort result)" if smoke else ""))
	if o.dry_run:
		return
	tag, a, spec, seeds, ev = paired(o.seed, o.base_arm)
	c, _ = template_controller(ev, spec)
	cfg = ev.packed_train_config()
	env = PpoEnvBatch(c, cfg, sac.n_envs, seeds.train * 100 + 77, episode_steps=int(round(sac.episode_s / float(cfg.dt))),
	                  tilt_deg=sac.tilt_deg, crash_m=sac.crash_m, threads=sac.threads)
	sac = dc.replace(sac, device=resolve_device(o.device, sac.gpu_util_max))
	os.makedirs(o.out_dir, exist_ok=True)
	meta = dict(cid=cid, paired=tag, smoke=smoke, arch=dc.asdict(arch), sac=dc.asdict(sac))

	def on_ckpt(step, payload):
		payload.meta.update(meta)
		payload.save(os.path.join(o.out_dir, f"{cid}__ckpt{step}.npz"))

	t0 = time.time()
	tr = DwcSacTrainer(env, sac, arch, log=log)
	hist = tr.train(sac.total_steps, on_ckpt)
	final = tr.payload(dict(meta, step=sac.total_steps, selected_on="FINAL checkpoint at the declared budget"))
	final.save(os.path.join(o.out_dir, f"{cid}.npz"))
	ry.dump(dict(meta, train_s=round(time.time() - t0, 1), history=hist, cost=final.cost()),
	        os.path.join(o.out_dir, f"{cid}__sac.yaml"), default=float)
	log(f"{cid}: trained {time.time() - t0:.0f} s -> {o.out_dir}/{cid}.npz (scoring needs the Rust DwcHead)")


def run_tap(o):
	from wnn.control import _accel as ra
	from wnn.control_bench.rivals.dwc.dwc_config import DwcConfig
	from wnn.control_bench.rivals.dwc.dwc_fit_config import DwcFitConfig
	from wnn.control_bench.rivals.dwc.dwc_fitter import DwcFitter
	from wnn.control_bench.rivals.dwc.record_tap_fitter import RecordTapFitter
	tag, a, spec, seeds, ev = paired(o.seed, o.base_arm)
	c, mlp = template_controller(ev, spec)
	dev = resolve_device(o.device, 25.0)
	dwc = DwcFitter(DwcConfig(squash="clamp01", beta_init=float(c.neutral_decode), seed=o.seed), DwcFitConfig(device=dev, seed=o.seed),
	                int(c.mlp_obs_dim("feat")), int(spec.num_motors), "feat")
	tap = RecordTapFitter(mlp, dwc)
	cfg = ev.packed_train_config()
	cfg.num_rounds, cfg.episodes_per_round = int(o.rounds), int(o.episodes)
	target = list(getattr(ev.rg_config, "target_rpy", None) or [0.0, 0.0, 0.0])
	t0 = time.time()
	for k in range(int(o.folds)):
		ts = ra.dagger_train_mlp(c, cfg, tap, target, int(seeds.train * 100 + k))
		tap.end_fold(list(ts.iter_fitness), bool(cfg.keep_best_checkpoint))
		log(f"[tap] fold {k}: records {dwc.n_records} | DWC fit loss {[round(r['loss'], 5) for r in dwc.fit_log[-int(o.rounds):]]} | "
		    f"DWC fit {tap.dwc_s:.0f} s of {time.time() - t0:.0f} s")
	log(f"[tap] SMOKE done: {dwc.n_records} records, {dwc.n_fits} DWC fits, DWC fit time {tap.dwc_s:.1f} s on {dev}")


def parser():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	sub = ap.add_subparsers(dest="cmd", required=True)
	for name in ("sac", "dagger-tap"):
		p = sub.add_parser(name)
		p.add_argument("--seed", type=int, required=True)
		p.add_argument("--base-arm", default=BASE_ARM)
		p.add_argument("--device", choices=("cpu", "mps", "auto"), default="auto")
		p.add_argument("--out-dir", default=OUT)
		p.add_argument("--dry-run", action="store_true")
	s = sub.choices["sac"]
	s.add_argument("--steps", type=int, default=DECLARED_SAC_STEPS)
	s.add_argument("--n-envs", type=int, default=1)
	s.add_argument("--episode-s", type=float, default=5.0)
	s.add_argument("--threads", type=int, default=2)
	s.add_argument("--torch-threads", type=int, default=2)
	t = sub.choices["dagger-tap"]
	t.add_argument("--rounds", type=int, default=2)
	t.add_argument("--episodes", type=int, default=4)
	t.add_argument("--folds", type=int, default=1)
	return ap


def main():
	o = parser().parse_args()
	run_sac(o) if o.cmd == "sac" else run_tap(o)


if __name__ == "__main__":
	main()
