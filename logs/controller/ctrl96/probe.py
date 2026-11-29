"""CTRL-96 adversarial audit of "WNN >> MLP on all-in" (Luiz 29/11). REPORT-ONLY, VAL units only, no src edits.

  probe.py gate  <seed> <arm>                       G2: MLP vs WNN vs rival plant kwargs, VAL unit 0, all-in 10 s
  probe.py feat  <seed> <arm>                       student-visited feature ranges: in-range vs all-in-spread rollouts
  probe.py score <seed> <arm|payload.npz|wnn> <variant> <cell> <n_units> [horizon]
                 variant: raw | clipT (clip x to the WNN thermometer range) | clipP (clip to the MLP's own in-range
                 student-visited p0.5..p99.5, from `feat`) ; cell: nom | all | f_wear | f_mass | f_lag | f_noise |
                 f_inertia | f_latency (single factors of `all`, T/W floor kept)
  probe.py train <seed> <arm> <mode>                retrain the VAL-selected HP: base | r2 (2x rounds) | e4 (4x episodes)
                 | dr (domain randomisation on the all-in ranges: train-spread wear 0.64-1.00, mass 0.38, noise x1.2,
                   lag U(0.16,0.24), inertia 0.2, latency 8-12 ms; no floor), CPU fit

The clip is EXACT and needs no Rust: a ReLU pre-layer of 2*24 units computes u = relu(z - lo), v = relu(z - hi), and
the old first layer reads lo + u - v = clip(z, lo, hi) (W1' = [W1, -W1], b1' = b1 + W1 lo). Checked against numpy.
"""
import dataclasses as dc, json, os, sys, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import long_score as L

OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)
A = C.ALL_LEVELS


def _floor_cell(cid, levels, fn):
	C.CELL[cid] = (cid, "diag", cid, False, fn)
	C.CELL_LEVELS[cid] = {**levels, "tw_floor": A["tw_floor"]}


def _lag_only(ec):
	C._check_joint_plant(ec, "f_lag")
	return C._per_episode_lag(ec, A["lag_range"])


_floor_cell("f_wear", {}, C._wear_range(*A["wear_range"]))
_floor_cell("f_mass", {}, C._mass(A["mass"]))
_floor_cell("f_lag", {}, _lag_only)
_floor_cell("f_noise", {}, C._noise(A["noise"]))
_floor_cell("f_inertia", {"inertia": A["inertia"]}, C._plant_jitter({"inertia": A["inertia"]}))
_floor_cell("f_latency", {"latency_ms": A["latency_ms"]}, C._plant_jitter({"latency_ms": A["latency_ms"]}))
_floor_cell("nomf", {}, lambda ec: ec)
_NL = {k: v for k, v in A.items() if k != "latency_ms"}
C.CELL["allnolat"] = ("allnolat", "joint", "all-in minus latency", False, C._zhang_joint("allnolat", _NL))
C.CELL_LEVELS["allnolat"] = _NL
for _ms in (1, 2, 4, 6, 8, 12):   # latency dose-response (fixed latency, ms)
	_floor_cell(f"lat{_ms}", {"latency_ms": (float(_ms), float(_ms))}, C._plant_jitter({"latency_ms": (float(_ms), float(_ms))}))   # nom + the floor (control for the floor's resampling)


# ---------------- MLP helpers ----------------
def np_forward(p, X):
	z = (X - p.shift) * p.scale
	widths = (p.in_dim, *p.hidden, p.out_dim)
	off, h = 0, z.astype(np.float64)
	for li, (a, b) in enumerate(zip(widths[:-1], widths[1:])):
		W = p.params[off:off + a * b].reshape(b, a).astype(np.float64); off += a * b
		bb = p.params[off:off + b].astype(np.float64); off += b
		h = h @ W.T + bb
		if li < len(widths) - 2:
			h = np.maximum(h, 0)
	return np.clip(h, 0, 1)


def clipped(p, lo_x, hi_x):
	from wnn.control.mlp_payload import MlpPayload
	n = p.in_dim
	lo = ((lo_x - p.shift) * p.scale).astype(np.float64)
	hi = ((hi_x - p.shift) * p.scale).astype(np.float64)
	lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
	h1 = p.hidden[0]
	W1 = p.params[:h1 * n].reshape(h1, n).astype(np.float64)
	b1 = p.params[h1 * n:h1 * n + h1].astype(np.float64)
	WA = np.vstack([np.eye(n), np.eye(n)])
	bA = np.concatenate([-lo, -hi])
	W1n = np.hstack([W1, -W1])
	b1n = b1 + W1 @ lo
	rest = p.params[h1 * n + h1:]
	params = np.concatenate([WA.ravel(), bA, W1n.ravel(), b1n, rest]).astype(np.float32)
	q = MlpPayload(in_dim=n, hidden=(2 * n, *p.hidden), activation=p.activation, shift=p.shift, scale=p.scale,
	               params=params, out_dim=p.out_dim, meta=dict(p.meta, clip=True))
	# exactness check vs numpy clip-then-forward
	rng = np.random.default_rng(0)
	X = p.shift + rng.normal(0, 5, (4000, n)) / np.where(p.scale > 0, p.scale, 1)
	Xc = np.clip(X, np.minimum(lo_x, hi_x), np.maximum(lo_x, hi_x))
	Xc[:, p.scale == 0] = X[:, p.scale == 0]
	d = np.abs(np_forward(q, X) - np_forward(p, Xc)).max()
	if d > 1e-4:
		sys.exit(f"clip wrapper not exact: max |d| {d}")
	return q, float(d)


def _layers(p):
	widths = (p.in_dim, *p.hidden, p.out_dim)
	out, off = [], 0
	for a, b in zip(widths[:-1], widths[1:]):
		W = p.params[off:off + a * b].reshape(b, a).astype(np.float64); off += a * b
		out.append((W, p.params[off:off + b].astype(np.float64))); off += b
	return out


def np_forward_sat(p, X, M):
	"""p's forward with hidden activations clamped to [0, M_l] (the wrapper's reference)."""
	h = ((X - p.shift) * p.scale).astype(np.float64)
	Ls = _layers(p)
	for li, (W, b) in enumerate(Ls):
		h = h @ W.T + b
		if li < len(Ls) - 1:
			h = np.minimum(np.maximum(h, 0), M[li])
	return np.clip(h, 0, 1)


def saturated(p, X_in, q):
	"""EXACT 2-hidden-layer ReLU net whose hidden activations saturate at their in-range q-th percentile:
	min(relu(a), M) = relu(a) - relu(a - M) -> each hidden layer doubled, the next layer reads [W, -W]."""
	from wnn.control.mlp_payload import MlpPayload
	if len(p.hidden) != 2:
		sys.exit("saturated: 2 hidden layers expected")
	(W1, b1), (W2, b2), (W3, b3) = _layers(p)
	z = ((X_in - p.shift) * p.scale).astype(np.float64)
	a1 = np.maximum(z @ W1.T + b1, 0); M1 = np.percentile(a1, q, axis=0)
	a2 = np.maximum(np.minimum(a1, M1) @ W2.T + b2, 0); M2 = np.percentile(a2, q, axis=0)
	L1W, L1b = np.vstack([W1, W1]), np.concatenate([b1, b1 - M1])
	W2r = np.hstack([W2, -W2])
	L2W, L2b = np.vstack([W2r, W2r]), np.concatenate([b2, b2 - M2])
	L3W, L3b = np.hstack([W3, -W3]), b3
	params = np.concatenate([L1W.ravel(), L1b, L2W.ravel(), L2b, L3W.ravel(), L3b]).astype(np.float32)
	s = MlpPayload(in_dim=p.in_dim, hidden=(2 * p.hidden[0], 2 * p.hidden[1]), activation=p.activation, shift=p.shift,
	               scale=p.scale, params=params, out_dim=p.out_dim, meta=dict(p.meta, sat_q=q))
	rng = np.random.default_rng(0)
	X = np.vstack([X_in[rng.integers(0, len(X_in), 2000)], X_in[rng.integers(0, len(X_in), 2000)] * rng.uniform(0, 30, (2000, 1))])
	d = np.abs(np_forward(s, X) - np_forward_sat(p, X, (M1, M2))).max()
	if d > 1e-3:
		sys.exit(f"saturated wrapper not exact: max |d| {d}")
	sat_ood = None
	return s, float(d), (M1, M2)


def therm_range(thr, nf, bpf):
	t = np.asarray(thr, dtype=np.float64).reshape(nf, bpf)
	return t.min(1), t.max(1)


def load_payload(arm_or_path, seed):
	from wnn.control.mlp_payload import MlpPayload
	if arm_or_path.endswith(".npz"):
		return MlpPayload.load(arm_or_path)
	return MlpPayload.load(M.payload_path(f"mlp{arm_or_path}_s{seed}"))


# ---------------- scoring (= long_score.score_wnn on VAL units) ----------------
def score(seed, what, variant, cell, n_units, horizon):
	import wnn.control._accel as Acc
	from wnn.control.phased_ga import _rg_config
	from wnn.control.evaluator import ControllerEvaluator
	import ctrl_gap_student_trace as T
	tag, a, ec0, spec, seeds, thr, genome = load(seed)
	units = T.val_units(tag)[:n_units]
	mlp, clipinfo = None, None
	if what != "wnn":
		mlp = load_payload(what, seed)
		if variant == "clipT":
			lo, hi = therm_range(thr, spec.num_features(), spec.bits_per_feature)
			mlp, d = clipped(mlp, lo, hi); clipinfo = dict(kind="thermometer", exact_maxdiff=d)
		elif variant.startswith("sat"):
			f = np.load(os.path.join(OUT, f"feat_{what}_s{seed}.npz"))
			q = float(variant[3:].replace("_", ".") or 99.5)
			mlp, d, _ = saturated(mlp, f["X0"].astype(np.float64), q)
			clipinfo = dict(kind=f"hidden activations saturate at in-range p{q}", exact_maxdiff=d)
		elif variant == "clipP":
			f = np.load(os.path.join(OUT, f"feat_{what}_s{seed}.npz"))
			mlp, d = clipped(mlp, f["p_lo"], f["p_hi"]); clipinfo = dict(kind="student p0.5-p99.5 in-range", exact_maxdiff=d)
	ec, steps = L.long_ec(ec0, cell, horizon)
	real = Acc.score_controllers_cpu
	U = []
	t0 = time.time()
	for unit in units:
		cap = L.OneCall("score_controllers_cpu", cell, "wnn")
		try:
			ev = ControllerEvaluator(spec, num_eval_episodes=S.pool_episodes(a, cell), seed=unit, episode_config=ec,
			                         thresholds=thr, rg_config=_rg_config(a, ec, unit), max_train_workers=1,
			                         num_eval_folds=a.num_eval_folds, max_eval_workers_gpu=False)
			m = ev.score_genomes([genome])[0] if mlp is None else ev.score_mlp([mlp])[0]
		finally:
			Acc.score_controllers_cpu = real
		row = cap.rows[0]
		ne = int(row[S.N_MET])
		assert ne == a.test_episodes and len(cap.calls) == 1
		assert int(S.bound(real, *cap.calls[0])["steps"]) == steps
		st = float(row[2])
		U.append([unit, st, m.mean_attitude_error_deg, m.mean_steady_error_deg, round((1 - st) * ne), m.mean_position_error_m])
	U = np.array(U)
	name = os.path.basename(what).replace(".npz", "") if what.endswith(".npz") else what
	r = dict(seed=seed, what=name, variant=variant, cell=cell, horizon=horizon, units=len(U), episodes=int(len(U) * a.test_episodes),
	         stable=100 * U[:, 1].mean(), err=U[:, 2].mean(), steady=U[:, 3].mean(), fails=int(U[:, 4].sum()),
	         pos=U[:, 5].mean(), per_unit_fails=U[:, 4].astype(int).tolist(), clip=clipinfo, wall_s=round(time.time() - t0, 1),
	         partition="VAL", val_units=[int(u) for u in units])
	fn = os.path.join(OUT, f"score_{name}_s{seed}_{variant}_{cell}_{horizon:g}s_u{n_units}.json")
	json.dump(r, open(fn, "w"), indent=1)
	print(f"[ctrl96] s{seed} {name:10s} {variant:5s} {cell:9s} {horizon:g}s VAL {len(U)}u: stable {r['stable']:.2f} err {r['err']:.3f} "
	      f"steady {r['steady']:.3f} fails {r['fails']}/{r['episodes']} | {r['wall_s']}s", flush=True)


# ---------------- G2: plant identity MLP vs WNN vs rival ----------------
def gate(seed, arm):
	import wnn.control._accel as Acc
	from wnn.control.phased_ga import _rg_config
	from wnn.control.evaluator import ControllerEvaluator
	import ctrl_gap_student_trace as T
	tag, a, ec0, spec, seeds, thr, genome = load(seed)
	unit = T.val_units(tag)[0]
	cell = "all"
	ec, steps = L.long_ec(ec0, cell, 10.0)
	mlp = load_payload(arm, seed)
	real = Acc.score_controllers_cpu
	calls = {}
	for kind in ("wnn", "mlp"):
		cap = S.Capture("score_controllers_cpu", cell, "wnn")
		try:
			ev = ControllerEvaluator(spec, num_eval_episodes=S.pool_episodes(a, cell), seed=unit, episode_config=ec,
			                         thresholds=thr, rg_config=_rg_config(a, ec, unit), max_train_workers=1,
			                         num_eval_folds=a.num_eval_folds, max_eval_workers_gpu=False)
			m = ev.score_genomes([genome])[0] if kind == "wnn" else ev.score_mlp([mlp])[0]
		finally:
			Acc.score_controllers_cpu = real
		calls[kind] = (S.bound(real, *cap.calls[0]), cap.kept, m)
	w, mm = calls["wnn"][0], calls["mlp"][0]
	diff = []
	for k in sorted(set(w) | set(mm)):
		if k in ("controllers", "py"):
			continue
		try:
			x, y = S.as_arr(w.get(k)), S.as_arr(mm.get(k))
		except (TypeError, ValueError):
			x, y = repr(w.get(k)), repr(mm.get(k))
		if isinstance(x, str) or isinstance(y, str):
			same = x == y
		elif x is None or y is None:
			same = x is None and y is None
		else:
			same = x.shape == y.shape and np.array_equal(x, y)
		if not same:
			diff.append(k)
	print(f"[gate] s{seed} mlp{arm} VAL unit {unit} all-in 10 s: {len(w)} kwargs compared, differing (excl. controllers): {diff or 'NONE'}")
	print(f"[gate] floor accepted WNN {calls['wnn'][1]} MLP {calls['mlp'][1]} | steps {w['steps']} (want {steps})")
	for k in ("inertia_jitter", "control_latency_ms", "train_motor_lag_range", "dist_gyro_sigma", "dist_motor_asym", "dist_motor_asym_mag",
	          "model_motor_lag_s", "motor_lag_s"):
		print(f"   {k:24s} wnn {w.get(k)!s:40.40s} mlp {mm.get(k)!s:40.40s}")
	em = np.asarray(w["ep_mass"]); print(f"   ep_mass n={len(em)} range {em.min():.4f}..{em.max():.4f} identical={np.array_equal(em, np.asarray(mm['ep_mass']))}")
	_, rcall, rreal, rkept = L.rival_call(a, ec, unit, L.RIVAL["mpcofA"], cell)
	S.plant_identity(w, S.bound(rreal, *rcall), unit)
	S.plant_identity(mm, S.bound(rreal, *rcall), unit)
	S._gate_jitter(cell, mm)
	print(f"[gate] G2 plant identity vs rival mpcofA: WNN ok, MLP ok; G3 jitter levels reached the MLP call: ok; rival floor kept {rkept}")
	print(f"[gate] unit metrics: WNN stable {calls['wnn'][2].stable_rate:.2f} err {calls['wnn'][2].mean_attitude_error_deg:.2f} | "
	      f"MLP stable {calls['mlp'][2].stable_rate:.2f} err {calls['mlp'][2].mean_attitude_error_deg:.2f}")


# ---------------- feature ranges ----------------
def dr_ec(ec0):
	return dc.replace(ec0, train_motor_asym_range=tuple(A["wear_range"]), train_mass_jitter=float(A["mass"]),
	                  train_noise_scale=float(A["noise"]), train_motor_lag_range=tuple(A["lag_range"]),
	                  train_inertia_jitter=float(A["inertia"]), train_latency_ms=tuple(A["latency_ms"]))


def feat(seed, arm):
	from wnn.control import _accel as ra
	from wnn.control.evaluator import random_connectivity
	import ctrl_gap_student_trace as T
	tag, a, ec0, spec, seeds, thr, genome = load(seed)
	mlp = load_payload(arm, seed)
	vu = int(T.val_units(tag)[0])
	lo_t, hi_t = therm_range(thr, spec.num_features(), spec.bits_per_feature)
	res = {}
	for name, ec in (("nom", ec0), ("allspread", dr_ec(ec0))):
		ev = B.train_evaluator(a, ec, spec, seeds, thr)
		sc, oc = random_connectivity(spec, seed=0)
		c = ev.new_train_controller(spec, sc, oc)
		mlp.attach(c)
		cfg = ev.packed_train_config()
		F = np.asarray(ra.sample_student_features(c, cfg, 48, vu), dtype=np.float64)  # [nf, steps]
		res[name] = F
		print(f"[feat] {name}: {F.shape[1]} student-flown steps (48 eps, seed = VAL unit {vu})")
	X0, X1 = res["nom"], res["allspread"]
	p_lo, p_hi = np.percentile(X0, 0.5, axis=1), np.percentile(X0, 99.5, axis=1)
	np.savez(os.path.join(OUT, f"feat_{arm}_s{seed}.npz"), p_lo=p_lo, p_hi=p_hi, lo_t=lo_t, hi_t=hi_t,
	         X0=X0[:, ::4].T.astype(np.float32), X1=X1[:, ::4].T.astype(np.float32))
	sc = mlp.scale.astype(np.float64)
	print(" f | therm range            | nom p0.5..p99.5        | out-of-therm nom / all | out-of-nomP all | max|z| nom / all")
	for i in range(X0.shape[0]):
		if sc[i] == 0:
			continue
		ot0 = np.mean((X0[i] < lo_t[i]) | (X0[i] > hi_t[i])); ot1 = np.mean((X1[i] < lo_t[i]) | (X1[i] > hi_t[i]))
		op1 = np.mean((X1[i] < p_lo[i]) | (X1[i] > p_hi[i]))
		z0 = np.abs((X0[i] - mlp.shift[i]) * sc[i]).max(); z1 = np.abs((X1[i] - mlp.shift[i]) * sc[i]).max()
		print(f"{i:2d} | {lo_t[i]:9.3f}..{hi_t[i]:9.3f} | {p_lo[i]:9.3f}..{p_hi[i]:9.3f} | {100*ot0:6.2f}% / {100*ot1:6.2f}% | {100*op1:6.2f}% | {z0:8.1f} / {z1:8.1f}")


# ---------------- retrain (budget / DR) ----------------
def train(seed, arm, mode):
	from wnn.control.mlp_dagger import MlpDaggerTrainer
	from wnn.control.mlp_fitter import MlpFitConfig
	tag, a, ec0, spec, seeds, thr, genome = load(seed)
	cid = f"mlp{arm}_s{seed}"
	sel = json.load(open(os.path.join(M.DATA, f"{cid}__val.json")))["selected"]
	hp = B.HP_GRID[sel]
	ec = dr_ec(ec0) if mode == "dr" else ec0
	ev = B.train_evaluator(a, ec, spec, seeds, thr)
	base_cfg = ev.packed_train_config()
	rounds = {"r2": 2 * base_cfg.num_rounds}.get(mode)
	eps = {"e4": 4 * base_cfg.episodes_per_round}.get(mode)
	fc = MlpFitConfig(hidden=M.ARMS[arm], activation=B.ACT, lr=hp["lr"], epochs=hp["epochs"], weight_decay=hp["weight_decay"],
	                  batch_size=B.BATCH, seed=seed * 1000 + sel, device="cpu")
	t0 = time.time()
	payload, stats, fitter = MlpDaggerTrainer(ev, fc, num_rounds=rounds, episodes_per_round=eps).train(
		[seeds.train * 100 + k for k in range(int(a.num_eval_folds))], log=lambda m: print(m, flush=True))
	payload.meta.update(dict(cid=cid, hp=sel, mode=mode, records=fitter.n_records))
	fn = os.path.join(OUT, f"{cid}__{mode}.npz")
	payload.save(fn)
	print(f"[train] {cid} {mode} hp{sel} {hp}: rounds {rounds or base_cfg.num_rounds} eps/round {eps or base_cfg.episodes_per_round} "
	      f"records {fitter.n_records} | {time.time() - t0:.0f}s -> {fn}", flush=True)


if __name__ == "__main__":
	cmd = sys.argv[1]
	if cmd == "gate":
		gate(int(sys.argv[2]), sys.argv[3])
	elif cmd == "feat":
		feat(int(sys.argv[2]), sys.argv[3])
	elif cmd == "score":
		score(int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]), float(sys.argv[7]) if len(sys.argv) > 7 else 10.0)
	elif cmd == "train":
		train(int(sys.argv[2]), sys.argv[3], sys.argv[4])
