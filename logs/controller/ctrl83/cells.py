"""CTRL-83 stress panel: THE pre-registered grid (docs/ctrl83_stress_panel_prereg.md §2).

ONE source for every cell. A cell is a pure function nominal EpisodeConfig -> stressed
EpisodeConfig; it changes ONE plant parameter, never the controller. The controller is
frozen: the published genome AND its thermometer thresholds, which are always fitted on
the NOMINAL config (score_cell.py), so a stressed cell never re-quantizes the inputs.

The stressed config is handed to BOTH scorers: ControllerEvaluator.score_genomes (WNN)
and classical_baseline.teacher_metrics (rivals). score_cell.py gates that the plant
kwargs the two Rust calls receive are identical (plant_identity_gate).

Do not add, drop or re-level a cell after the first scored result: the prereg fixes the
grid, the primary cells and the read (§4).

CELL `all` (ABI 69, Luiz 28/11/2026 — prereg Amendment 2): THE single joint-OOD headline,
"the default standard golden value to pursue". Every episode draws ALL the stresses at once:
wear ±30 %, mass spread ±25 %, a per-episode plant lag T_e ~ U(0.15, 0.30) s, sensor noise
x2; everything else is the TEST preset (35 CF2.1 units x 100 episodes). The lag is drawn in
Rust (train_lag_range::scorer_episode_lags, keyed on each episode's weather seed) by ALL
three scorers — the WNN CPU/Metal scorers and score_classical_baseline (rivals, row-B probe) —
from ONE kwarg, train_motor_lag_range, carried by EpisodeConfig.stress_motor_lag_range via
stress_kwargs(). Every model (the WNN twin, the rivals' designs) stays at the nominal 0.20 (D1).
From 28/11 `all` is the ONLY robustness number reported; the one-factor cells below are
DIAGNOSTIC (kept, scorable, never reported). `nom` stays as the in-range reference + G4 gate.

CELL `all` RE-LEVELLED (Luiz 28/11/2026 — prereg Amendment 3, "Zhang rule on the l2b reference ranges"):
Zhang 2022 Table I rule — every test bound = training lower x0.8 / training upper x1.2 — applied to ONE FIXED
reference, the training ranges of the ORIGINAL base l2b (never an arm's own: the yardstick must not move with the
arm). l2b trained wear factor 0.80-1.20, mass 0.85-1.15, lag T 0.20 fixed, noise x1  ->  `all` = wear factor
U(0.64, 1.44) per motor (EXACT: fixed base 1.04 x (1 + U(-0.3846, 0.3846)), the multiplier composition
apply_motor_fault already uses), mass 1 + U(-0.38, 0.38) (SYMMETRIC FALLBACK, 0.62-1.38: the mass draw has no base
factor, so the exact 0.68-1.38 needs code; harsher at the low end), lag T_e ~ U(0.16, 0.24) s, noise x1.2 FIXED
(the training noise is a point, so the Zhang interval is [x0.8, x1.2]; less noise is not a stress, the scorer has no
per-episode noise draw, x1.2 = the range's worst case). Inertia ±20 % and latency 8-12 ms JOINED on ABI 70 (Luiz
28/11, prereg Amendment 4): `all` now also flies inertia_jitter 0.20 (diag scale U(0.8, 1.2) per episode) and
control_latency_ms (8, 12) (Zhang's 10 ms x0.8 / x1.2). The ABI-69 `all` (no inertia / latency) is kept, scorable, as
`all_a69` (diagnostic); its caches were renamed data/<k>__all_a69.* (their meta still says cell "all").
The Amendment-2 cell (wear +-30 %, mass +-25 %, lag U(0.15, 0.30), noise x2) is kept, scorable, as `all_v1`
(diagnostic): every number quoted as "all" before this amendment is an all_v1 number (caches renamed
data/<k>__all_v1.npz; their meta still says cell "all" — that is the v1 definition).

CELL `all` CORRECTED (Luiz 28/11/2026 after the sanity audit, prereg Amendment 5; no Rust, ABI 70):
  wear is a LOSS only: per-motor thrust factor U(0.64, 1.00) (Zhang's x0.8 on l2b's 0.80 low bound; the old upper
    1.44 meant motors 44 % stronger than THRUST_MAX). Exact by the same base x mag trick: base 0.82, mag 0.36/1.64.
  T/W FLOOR 1.44 (= the worst in-range episode): an episode is flown only if its equal-thrust T/W
    4 * k_thrust * min(motor factor) / (episode mass * g) >= 1.44. Wear is per UNIT, mass per EPISODE, so a unit keeps
    100 episodes: each unit's episodes are drawn from a POOL of FLOOR_POOL (prefix-stable: its first 100 are the
    un-floored cell's 100), slot i < 100 keeps its own episode when accepted, and a rejected slot takes the next
    accepted pool episode i >= 100 (in pool order). The selection (floor_args) is a pure function of the call's own
    arguments, applied to the CAPTURED scorer call (score_cell.py) and to the row-B fixture (rowb.py), so every scorer
    flies the identical 100 episodes per unit; the weather / lag / inertia / latency draws stay keyed on the SLOT
    index (disturbance_episode_seed(dist_seed, slot)), identical on every scorer. No whole unit can be rejected
    (worst motor 0.64 at the lightest mass 0.62 is T/W 2.1). The other levels are unchanged.
  The Amendment-4 cell (wear U(0.64, 1.44), no floor) is kept, scorable, as `all_a70` (diagnostic); caches renamed
  data/<k>__all_a70.* (their meta still says cell "all").

CTRL-83 fairness fixes (ABI 66, Luiz 28/11 "fix it properly"):
  D1  a lag cell changes the PLANT's lag only. Every controller's design-time model stays
      at the nominal T = 0.20 (EpisodeConfig.model_motor_lag_s): MPCOF / LQI are no longer
      re-derived for the stressed aircraft, and the WNN's actuator twin is held at 0.20
      too. Audited: no rival re-derives from wear, noise, rotor drag or the mass draw (hover
      and altitude PD are built on the nominal mass), so only the lag cells carry it. At
      T = 0.20 the override is the plant's own value — bit-identical (ctrl83_flag_off_pins).
      Lag cells scored before ABI 66 were matched-model and must be re-scored.
  D3  payload cells (SECONDARY, added after the prereg on Luiz's 28/11 brief; no rank
      claim): the plant mass becomes the episode's draw x scale at t_step — the identical
      event on every scorer; no controller is told, every model stays nominal.
  D2  the collective anchor keeps the lineage's TRUE-mass anchor (EpisodeConfig.anchor_mass
      'true'): the published WNN was trained on it, so switching it here would be a
      distribution shift, not a stress (see the ABI-66 D2 note).
"""
import dataclasses as dc
import os
import numpy as np

# Training values of the adopted base (l2b, argv of every *_l2b_full_s{1..5}.out):
#   --disturbance L4C  -> motor_asym_mag 0.20, torque_scale_jitter 0.20, ADIS16448 noise
#   --mass-jitter default 0.15, --motor-lag-s 0.20 (2% settling time T; tau = T/4)
NOMINAL = dict(wear=0.20, mass=0.15, lag_T=0.20, noise=1.0)


def _wear(mag):
	def f(ec):
		return dc.replace(ec, disturbance=dc.replace(ec.disturbance, motor_asym_mag=float(mag)))
	return f


def _mass(jit):
	def f(ec):
		return dc.replace(ec, mass_jitter=float(jit))
	return f


def _lag(T):
	def f(ec):
		if float(getattr(ec, "motor_lag_down_s", 0.0)) != 0.0 or float(getattr(ec, "pwm_min", 0.0)) != 0.0:
			raise SystemExit("ctrl83: lag cell on an asymmetric/floored actuator — not the pre-registered plant")
		# D1: the plant flies T; every controller's MODEL stays at the nominal design lag.
		return dc.replace(ec, motor_lag_s=float(T), model_motor_lag_s=float(NOMINAL["lag_T"]))
	return f


# The FIXED Zhang reference (Amendment 3): the ORIGINAL base l2b's training ranges. Never an arm's own.
ZHANG_REF = dict(wear_factor=(0.80, 1.20), mass_factor=(0.85, 1.15), lag_T=(0.20, 0.20), noise=(1.0, 1.0))
ZHANG_LO, ZHANG_HI = 0.8, 1.2   # Zhang 2022 Table I: test = train lower x0.8, train upper x1.2

# CELL `all_v1` levels (Amendment 2, scored 28/11 on ABI 69 — superseded as the headline by Amendment 3).
ALL_LEVELS_V1 = dict(wear=0.30, mass=0.25, lag_range=(0.15, 0.30), noise=2.0)
# CELL `all` levels (Amendments 3+4, Luiz 28/11): Zhang on ZHANG_REF. wear_range = the per-motor thrust factor range
# (exact); mass = symmetric jitter (fallback for 0.68-1.38, see the module doc); lag_range s; noise = fixed multiplier;
# inertia -> EpisodeConfig.inertia_jitter (diag scale U(0.8, 1.2); l2b trained the nominal inertia);
# latency_ms -> EpisodeConfig.control_latency_ms (Zhang's 10 ms observation latency x0.8 / x1.2). ABI 70.
# CELL `all_a70`: the Amendment-4 cell (wear up to x1.44, no T/W floor), kept for its caches (diagnostic).
ALL_LEVELS_A70 = dict(wear_range=(0.64, 1.44), mass=0.38, lag_range=(0.16, 0.24), noise=1.2,
                      inertia=0.20, latency_ms=(8.0, 12.0))
# CELL `all` (Amendment 5, Luiz 28/11): wear LOSS only U(0.64, 1.00) + the T/W floor 1.44; the rest as all_a70.
ALL_LEVELS = {**ALL_LEVELS_A70, "wear_range": (0.64, 1.00), "tw_floor": 1.44}
# CELL `all_a69`: the Amendment-3 cell as scored on ABI 69 (no inertia / latency), kept for its caches (diagnostic).
ALL_LEVELS_A69 = {k: v for k, v in ALL_LEVELS_A70.items() if k not in ("inertia", "latency_ms")}


def _wear_range(lo, hi):
	"""Per-motor thrust factor U(lo, hi), exact: fixed base b = (lo+hi)/2 times the scorer's own (1 + U(-m, m)),
	m = (hi-lo)/(hi+lo). Composes like apply_motor_fault (the base multiplier flows to every scorer's resolved draw)."""
	def f(ec):
		d = ec.disturbance
		if any(abs(float(x) - 1.0) > 1e-12 for x in d.motor_asym):
			raise SystemExit(f"ctrl83: wear range on a faulted base multiplier {d.motor_asym} — not the amended plant")
		b, m = 0.5 * (lo + hi), (hi - lo) / (hi + lo)
		return dc.replace(ec, disturbance=dc.replace(d, motor_asym=(b, b, b, b), motor_asym_mag=float(m)))
	return f


def _check_joint_plant(ec, cell):
	if float(getattr(ec, "motor_lag_down_s", 0.0)) != 0.0 or float(getattr(ec, "pwm_min", 0.0)) != 0.0:
		raise SystemExit(f"ctrl83: cell {cell} on an asymmetric/floored actuator — not the amended plant")
	if float(ec.motor_lag_s) != float(NOMINAL["lag_T"]):
		raise SystemExit(f"ctrl83: cell {cell} needs the nominal plant lag {NOMINAL['lag_T']} (got {ec.motor_lag_s})")


def _per_episode_lag(ec, rng):
	# The plant lag is drawn PER EPISODE (Rust); every MODEL stays at the nominal design lag (D1).
	return dc.replace(ec, model_motor_lag_s=float(NOMINAL["lag_T"]), stress_motor_lag_range=tuple(float(x) for x in rng))


def _all_v1(ec):
	_check_joint_plant(ec, "all_v1")
	L = ALL_LEVELS_V1
	return _per_episode_lag(_noise(L["noise"])(_mass(L["mass"])(_wear(L["wear"])(ec))), L["lag_range"])


# CTRL-90 SECONDARY readout (docs/ctrl90_zhang_trained_prereg.md): Zhang x0.8/x1.2 applied to the l2bnmwz arm's OWN
# training ranges = the honest OOD read for an arm trained on `all`. From ABI 70 the arm trains the FULL golden cell
# (--train-motor-asym-range 0.64 1.44, --train-mass-jitter 0.38, --train-noise-scale 1.2, --train-motor-lag-range
# 0.16 0.24, --train-inertia-jitter 0.20, --train-latency-range 8 12), so every axis is derived by the same rule:
#   wear    factor 0.64-1.00      -> U(0.512, 1.00)   (Amendment 5: loss only, the x1.2 upper is clamped to 1.00;
#                                                      was 0.64-1.44 -> U(0.512, 1.728) before the fix)
#   T/W     floor 1.44 (Amendment 5, the same feasibility floor as `all`; the arm trains WITHOUT one — no such code)
#   mass    factor 0.62-1.38      -> 0.496-1.656      -> ±0.656 (SYMMETRIC FALLBACK, max deviation; harsher low end)
#   lag     U(0.16, 0.24) s       -> U(0.128, 0.288)  (exact)
#   noise   x1.2 (a point)        -> x1.44            (the interval's worst case, as `all`)
#   inertia scale 0.8-1.2         -> 0.64-1.44        -> ±0.44 (SYMMETRIC FALLBACK: inertia_jitter has no base factor)
#   latency 8-12 ms               -> (6.4, 14.4) ms   (exact; the scorer rounds to physics steps)
# Report-only for l2bnmwz (+ its l2bnmw pair); NOT a headline.
ALLZ90_LEVELS = dict(wear_range=(0.512, 1.00), mass=0.656, lag_range=(0.128, 0.288), noise=1.44,
                     inertia=0.44, latency_ms=(6.4, 14.4), tw_floor=1.44)

# --- Amendment 5: the T/W floor (a deterministic selection on the scorer call's own arguments; no Rust) ---
FLOOR_POOL = 1000   # episodes drawn per unit for a floored cell; the first N_EPISODES are the un-floored cell's
N_EPISODES = 100    # episodes flown per unit (TEST preset), floored or not
# Per-episode arguments of each scorer signature: name -> values per episode. floor_args refuses any OTHER argument
# carrying a multiple of the pool size, so a new per-episode kwarg cannot slip through unselected.
_FLOOR_ROLE = {
	"wnn": dict(ep=dict(q0=4, omega0=3, init_z=1, init_vz=1, ep_mass=1, ep_collective_frac=1, init_x=1, init_y=1),
	            mass="ep_mass", k="k_thrust", g="gravity", n="num_episodes"),
	"rival": dict(ep=dict(init_qs=4, init_omegas=3, s1_init_z=1, s1_init_vz=1, s1_mass=1, s1_collective_frac=1,
	                      s2_init_x=1, s2_init_y=1),
	              mass="s1_mass", k="af_k_thrust", g="af_gravity", n=None),
}


def floor_of(cell_id):
	"""The cell's T/W floor (None = no floor: the call is untouched)."""
	f = CELL_LEVELS.get(cell_id, {}).get("tw_floor")
	return None if f is None else float(f)


def tw_equal_thrust(motor_asym, mass, k_thrust, gravity):
	"""Equal-thrust T/W per episode: 4 x the weakest motor's max thrust / weight (the audit's feas.py definition)."""
	return 4.0 * float(k_thrust) * min(float(x) for x in motor_asym) / (np.asarray(mass, dtype=float) * float(gravity))


def floor_slots(tw, n, floor):
	"""Slot i < n keeps pool episode i if accepted, else takes the next accepted pool episode >= n (pool order)."""
	ok = np.asarray(tw) >= floor
	tail = iter(int(j) for j in np.flatnonzero(ok[n:]) + n)
	idx = []
	for i in range(n):
		j = i if ok[i] else next(tail, None)
		if j is None:
			raise SystemExit(f"ctrl83 floor: the pool of {len(ok)} episodes holds < {n} with T/W >= {floor}")
		idx.append(j)
	return idx, int(ok[:n].sum())


def floor_args(named, role, floor, n=N_EPISODES):
	"""{arg: value} of ONE scorer call drawn on a pool -> (the same call on exactly n accepted episodes, number of the
	first n pool episodes accepted). role 'wnn' = score_controllers_cpu/_metal, 'rival' = score_classical_baseline."""
	R = _FLOOR_ROLE[role]
	pool = len(named[R["mass"]])
	asym, k, g = named["dist_motor_asym"], named[R["k"]], named[R["g"]]
	tw = tw_equal_thrust(asym, named[R["mass"]], k, g)
	idx, kept = floor_slots(tw, n, floor)
	out = dict(named)
	for key, s in R["ep"].items():
		v = named.get(key)
		if v is None or len(v) != s * pool:
			raise SystemExit(f"ctrl83 floor: {key} has {None if v is None else len(v)} values, want {s} x {pool}")
		sel = [v[j * s + t] for j in idx for t in range(s)]
		out[key] = np.asarray(sel, dtype=v.dtype) if isinstance(v, np.ndarray) else sel
	for key, v in named.items():
		if key in R["ep"] or isinstance(v, (str, bytes)) or not hasattr(v, "__len__"):
			continue
		if len(v) and len(v) % pool == 0:
			raise SystemExit(f"ctrl83 floor: {key} carries {len(v)} values (a multiple of the pool {pool}) but is not selected")
	if R["n"] is not None:
		out[R["n"]] = n
	if not (tw_equal_thrust(asym, out[R["mass"]], k, g) >= floor).all():
		raise SystemExit("ctrl83 floor: a selected episode is below the floor")
	return out, kept


def _plant_jitter(L):
	"""The CTRL-89 (ABI 70) inertia / latency stress a joint cell's LEVELS carry (absent keys = off)."""
	def f(ec):
		ch = {}
		if "inertia" in L:
			ch["inertia_jitter"] = float(L["inertia"])
		if "latency_ms" in L:
			ch["control_latency_ms"] = tuple(float(x) for x in L["latency_ms"])
		return dc.replace(ec, **ch) if ch else ec
	return f


def _zhang_joint(cell, L):
	"""A Zhang joint cell (`all`, `all_a69`, `allz90`): wear range + mass + noise + inertia/latency + per-episode lag."""
	def f(ec):
		_check_joint_plant(ec, cell)
		ec = _plant_jitter(L)(_noise(L["noise"])(_mass(L["mass"])(_wear_range(*L["wear_range"])(ec))))
		return _per_episode_lag(ec, L["lag_range"])
	return f


def _payload(scale, t_s):
	def f(ec):
		return dc.replace(ec, payload_step_s=float(t_s), payload_mass_scale=float(scale))
	return f


def _noise(k):
	def f(ec):
		d = ec.disturbance
		return dc.replace(ec, disturbance=dc.replace(
			d, gyro_sigma=d.gyro_sigma * k, gyro_bias_walk=d.gyro_bias_walk * k, accel_sigma=d.accel_sigma * k))
	return f


# (cell id, axis, level label, primary?, transform). Order = the interleaving order.
# primary? (Amendment 2, 28/11): True ONLY for the reported cells — `all` (THE headline) and `nom`
# (in-range reference + G4). The former primary one-factor cells (wear30 .. noise2) are diagnostic.
CELLS = (
	("nom", "anchor", "training values", True, lambda ec: ec),
	("all", "joint", "Zhang on l2b, loss-only wear U(0.64,1.00) + mass ±38% + lag T_e~U(0.16,0.24) s + noise x1.2"
	                 " + inertia ±20% + latency 8-12 ms, T/W >= 1.44", True, _zhang_joint("all", ALL_LEVELS)),
	# Amendment 4's cell (wear up to x1.44 = stronger than THRUST_MAX, no T/W floor), kept for its caches.
	("all_a70", "joint", "Zhang on l2b, ABI 70, NO floor: wear U(0.64,1.44) + mass ±38% + lag T_e~U(0.16,0.24) s"
	                     " + noise x1.2 + inertia ±20% + latency 8-12 ms", False, _zhang_joint("all_a70", ALL_LEVELS_A70)),
	# Amendment 3's cell as scored on ABI 69 (before inertia / latency joined; kept for its caches).
	("all_a69", "joint", "Zhang on l2b, ABI 69: wear U(0.64,1.44) + mass ±38% + lag T_e~U(0.16,0.24) s + noise x1.2",
	 False, _zhang_joint("all_a69", ALL_LEVELS_A69)),
	# Amendment 2's joint cell, superseded by Amendment 3 (kept scorable; every pre-amendment "all" number).
	("all_v1", "joint", "wear ±30% + mass ±25% + lag T_e~U(0.15,0.30) s + noise x2", False, _all_v1),
	("allz90", "joint", "Zhang on l2bnmwz's own training: wear U(0.512,1.00) + mass ±65.6% + lag U(0.128,0.288) s"
	                    " + noise x1.44 + inertia ±44% + latency 6.4-14.4 ms, T/W >= 1.44 (CTRL-90 secondary)", False,
	 _zhang_joint("allz90", ALLZ90_LEVELS)),
	("wear30", "wear", "motor_asym_mag 0.30", False, _wear(0.30)),
	("mass25", "mass", "mass_jitter 0.25", False, _mass(0.25)),
	("lag30", "lag", "motor_lag_s T 0.30", False, _lag(0.30)),
	("lag10", "lag", "motor_lag_s T 0.10", False, _lag(0.10)),
	("noise2", "noise", "sensor sigma x2", False, _noise(2.0)),
	("wear25", "wear", "motor_asym_mag 0.25", False, _wear(0.25)),
	("wear40", "wear", "motor_asym_mag 0.40", False, _wear(0.40)),
	("mass35", "mass", "mass_jitter 0.35", False, _mass(0.35)),
	("lag40", "lag", "motor_lag_s T 0.40", False, _lag(0.40)),
	("noise3", "noise", "sensor sigma x3", False, _noise(3.0)),
	# D3 (ABI 66), secondary: a payload added / dropped mid-episode (t = 1.0 s of the 2.0 s episode).
	("pay25", "payload", "mass x1.25 at t = 1.0 s", False, _payload(1.25, 1.0)),
	("pay50", "payload", "mass x1.50 at t = 1.0 s", False, _payload(1.50, 1.0)),
	("drop20", "payload", "mass x0.80 at t = 1.0 s", False, _payload(0.80, 1.0)),
)
CELL = {c[0]: c for c in CELLS}
PRIMARY = tuple(c[0] for c in CELLS if c[3])         # ("nom", "all") — the reported cells
DIAGNOSTIC = tuple(c[0] for c in CELLS if not c[3])  # one-factor cells: diagnostic-only, not reported

WNN_TAG = "C-S2-d_wposx2_a63_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2b_full_s{s}"
WNN_SEEDS = (1, 2, 3, 4, 5)
# Rivals (classical_baseline.teacher_metrics): (id, teacher_id, ctbr_outer_hold, est-fed, label).
# hold None = the run's --action-repeat (10). Row B (eq-info MPCOF, THE comparator) is not
# reachable from Python: rowb.sh scores it through the cargo probe on a per-cell fixture.
RIVALS = (
	("mpcofA", 4, None, True, "MPCOF>rate est-fed, no bias comp (row A)"),
	("mpcofC", 4, None, False, "MPCOF>rate oracle-fed (row C, bound / label law)"),
	("pid", 0, 0, True, "PID firmware cascade, est-fed (row F)"),
	("lqi", 3, 0, True, "LQI motor-level, est-fed"),
)
CONTROLLERS = tuple(f"wnn_s{s}" for s in WNN_SEEDS) + tuple(r[0] for r in RIVALS)
# CTRL-107 TRL2 amendment (Luiz 03/12 ~14:20 EST): the C107Q queue flies trl / trpl / trl2 on controller ABI 83 when the
# C107I install succeeded, else trl / trpl on ABI 82 (fallback (a)). The driver writes the flown ABI to
# ctrl107/abi_flown before its first run; absent = 83 (the plan).
def _c107_abi() -> str:
	try:
		with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ctrl107", "abi_flown")) as f:
			v = f.read().strip()
	except OSError:
		return "83"
	if v not in ("82", "83"):
		raise SystemExit(f"ctrl107/abi_flown holds {v!r}, not 82 / 83")
	return v


_C107_ABI = _c107_abi()
# CTRL-87 (28/11): EXTRA WNN controllers re-scored on this grid after each END (report-only readout,
# docs/ctrl87_nominal_mass_wide_spread_prereg.md). id = "<arm>_s<N>". NOT in the default CONTROLLERS (their
# winners land one END at a time): name them with run_grid.py --controllers. The grid itself is unchanged.
EXTRA_WNN = {
	"l2bnm": "C-S2-d_wposx2_a66_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnm_full_s{s}",
	"l2bnmw": "C-S2-d_wposx2_a68_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmw_full_s{s}",
	# CTRL-90 (prereg docs/ctrl90_zhang_trained_prereg.md): l2bnmw trained ON the full Zhang `all` ranges (ABI 70).
	"l2bnmwz": "C-S2-d_wposx2_a70_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmwz_full_s{s}",
	# CTRL-91 (prereg docs/ctrl91_integral_rateerr_prereg.md, STOPPED 28/11: base reverted, s1 voided): l2bnmw +
	# roll/pitch integral leak 0.9995 (i) /
	# + --obs-rate-err (r), ABI 70.
	"l2bnmwi": "C-S2-d_wposx2_a70_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmwi_full_s{s}",
	"l2bnmwr": "C-S2-d_wposx2_a70_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmwr_full_s{s}",
	# CTRL-91b (prereg Amendment 1, Luiz 28/11): the same two levers RE-FLOWN on the reverted base l2bnm (the
	# l2bnmw-based CTRL-91 block above was stopped, its partial s1 voided), ABI 70.
	"l2bnmi": "C-S2-d_wposx2_a70_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmi_full_s{s}",
	"l2bnmr": "C-S2-d_wposx2_a70_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmr_full_s{s}",
	# CTRL-94 (prereg docs/ctrl94_v73_queue_prereg.md, ABI 73): both CTRL-91 levers (ri) / the CTRL-92 privileged
	# allocation teacher + drop-infeasible (p), on l2bnm.
	"l2bnmri": "C-S2-d_wposx2_a73_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmri_full_s{s}",
	"l2bnmp": "C-S2-d_wposx2_a73_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_full_s{s}",
	# CTRL-95 (prereg docs/ctrl95_privileged_on_integrals_prereg.md, ABI 73): l2bnmi (THE base, adopted 29/11) + the
	# privileged allocation teacher + drop-infeasible.
	"l2bnmpi": "C-S2-d_wposx2_a73_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmpi_full_s{s}",
	# CTRL-97 (prereg docs/ctrl97_mlp_fairness_prereg.md, ABI 73): l2bnmi + domain randomisation over the all-in
	# ranges (the six ABI-70 training-only flags, latency included) = the WNN counterpart of the DR-trained MLP.
	"l2bnmiz": "C-S2-d_wposx2_a73_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmiz_full_s{s}",
	# CTRL-97 Amendment 3: l2bnmiz + the privileged allocation teacher (both routes to the position gain stacked).
	"l2bnmpiz": "C-S2-d_wposx2_a73_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmpiz_full_s{s}",
	# CTRL-100 (prereg docs/ctrl100_mocap_retrain_prereg.md, controller ABI 75): the two base candidates RETRAINED with
	# the lab-mocap position sensor (= pos_sensor_config.PRESETS["mocap"]); flown argv = the perfect-sensing a73 sN +
	# the mocap flags. Scored under mocap (allin.py --pos-sensor mocap, cache beside the perfect-sensing one).
	"l2bnmp_mocap": "C-S2-d_wposx2_a75_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_full_s{s}",
	"l2bnmiz_mocap": "C-S2-d_wposx2_a75_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmiz_mocap_full_s{s}",
	# CTRL-102 (prereg docs/ctrl102_training_horizon_ladder_prereg.md, controller ABI 76): l2bnmp_mocap re-flown with
	# the TRAINING episode horizon raised from 2 s (--steps 2000 @ dt 1 ms, the flown base) to H s; read on the same
	# all-in 10 s under mocap, paired by seed with l2bnmp_mocap sN.
	**{f"l2bnmp_mocap_h{h}": f"C-S2-d_wposx2_a76_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_h{h}_full_s{{s}}"
		for h in (2, 10, 30, 60, 120)},
	# CTRL-101 (prereg docs/ctrl101_trajectory_tracking_prereg.md, controller ABI 78): l2bnmp_mocap + the figure-8
	# TRACKING training mix (--track fig8) + ev (v_ref - v) rows; tr = + ar (a_ref(t+0.15)) rows, trna = TR without
	# ar (the observability ablation). Read on the tracking all-in (ctrl101/track.py) AND the 10 s hold all-in here.
	"l2bnmp_mocap_tr": "C-S2-d_wposx2_a78_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_tr_full_s{s}",
	"l2bnmp_mocap_trna": "C-S2-d_wposx2_a78_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_trna_full_s{s}",
	# CTRL-103 (prereg docs/ctrl103_tr_alt_integral_prereg.md, controller ABI 80): TR + --alt-integral pole3 (the L3
	# altitude integrator in the label, the rivals and the student's alt_err), paired by seed with l2bnmp_mocap_tr sN.
	"l2bnmp_mocap_tri": "C-S2-d_wposx2_a80_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_tri_full_s{s}",
	# CTRL-106 (prereg docs/ctrl106_tr_alt_integral_pi_prereg.md, controller ABI 81): TR + --alt-integral pi (PD poles
	# kept, k_i = omega^3/4 only), paired by seed with l2bnmp_mocap_tr sN; TRI (pole3) is the secondary comparison.
	"l2bnmp_mocap_trp": "C-S2-d_wposx2_a82_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_trp_full_s{s}",
	# CTRL-107 lever 1 (prereg docs/ctrl107_t35_track_input_range_prereg.md; Python-only): the tracking rows (ev, ar)
	# take the fixed physical-range ladder (--track-input-range). trl = TR sN + the flag, paired by seed with
	# l2bnmp_mocap_tr sN; trpl = TRP sN + the flag, paired with l2bnmp_mocap_trp sN. TRL2 amendment: trl2 = TRL sN +
	# --track-T-dist fastmix:0.3:3.5:4.5 (lever 2, ABI 83), paired with l2bnmp_mocap_trl sN. ABI = _C107_ABI (above).
	"l2bnmp_mocap_trl": f"C-S2-d_wposx2_a{_C107_ABI}_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_trl_full_s{{s}}",
	"l2bnmp_mocap_trpl": f"C-S2-d_wposx2_a{_C107_ABI}_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_trpl_full_s{{s}}",
	"l2bnmp_mocap_trl2": f"C-S2-d_wposx2_a{_C107_ABI}_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_trl2_full_s{{s}}",
	# CTRL-109 (prereg docs/ctrl109_trl2_levers_prereg.md, controller ABI 83): TRL2R = TRL2 + --track-input-range
	# ar=0.1:17,ev=0.01:2, TRPL2 = TRL2 + --alt-integral pi; both paired by seed with l2bnmp_mocap_trl2 sN.
	"l2bnmp_mocap_trl2r": "C-S2-d_wposx2_a83_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_trl2r_full_s{s}",
	"l2bnmp_mocap_trpl2": "C-S2-d_wposx2_a83_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_trpl2_full_s{s}",
}
# Per-seed tag overrides {arm: {seed: tag pattern}}: CTRL-94 re-flies the CTRL-91b remainder on ABI 73 (v73 is
# flag-off identical to ABI 70; the a70 l2bnmi s1/s2 + l2bnmr s1 stay, l2bnmr s2 a70 was voided).
EXTRA_WNN_SEED = {
	# CTRL-98 (docs/ctrl98_n5_extension_prereg.md): l2bnmi s4/s5 fly on ABI 73 too.
	"l2bnmi": {**{s: "C-S2-d_wposx2_a73_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmi_full_s{s}" for s in (3, 4, 5)},
		**{s: "C-S2-d_wposx2_a74_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmi_full_s{s}" for s in range(6, 11)}},
	# CTRL-99: s6-s10 of l2bnmp / l2bnmiz fly on controller ABI 74 (flag-off identical to 73).
	"l2bnmp": {s: "C-S2-d_wposx2_a74_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_full_s{s}" for s in range(6, 11)},
	"l2bnmiz": {s: "C-S2-d_wposx2_a74_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmiz_full_s{s}" for s in range(6, 11)},
	"l2bnmr": {s: "C-S2-d_wposx2_a73_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmr_full_s{s}" for s in (2, 3)},
	# n=5 extension (Luiz 03/12, docs/ctrl106_tr_alt_integral_pi_prereg.md Amendment 1; driver ctrl106/queue_n5.sh):
	# TR / TRI s4-s5 fly on controller ABI 82 (flag-off identical to 78 / 80 by the C103I / C103H / ABI-82 gates);
	# TRP s4-s5 are a82 like its s1-s3 (the l2bnmp_mocap_trp pattern above already covers them).
	"l2bnmp_mocap_tr": {s: "C-S2-d_wposx2_a82_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_tr_full_s{s}" for s in (4, 5)},
	"l2bnmp_mocap_tri": {s: "C-S2-d_wposx2_a82_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_tri_full_s{s}" for s in (4, 5)},
}
# Each joint cell's LEVELS: the ONE source its transform AND score_cell.py's G3 gate read (a cell and its gate
# cannot disagree; tests/controller_ctrl83_cells.py pins it).
CELL_LEVELS = {"all": ALL_LEVELS, "all_a70": ALL_LEVELS_A70, "all_a69": ALL_LEVELS_A69, "all_v1": ALL_LEVELS_V1, "allz90": ALLZ90_LEVELS}
# The lag range each joint cell draws per episode (score_cell.py G3).
CELL_LAG_RANGE = {c: L["lag_range"] for c, L in CELL_LEVELS.items()}
# CTRL-99 (docs/ctrl99_n10_extension_prereg.md): the extra WNN arms reach seed 10; the l2b reference (wnn_sN) stays 1-5.
EXTRA_SEEDS = tuple(range(1, 11))
EXTRA_CONTROLLERS = tuple(f"{arm}_s{s}" for arm in EXTRA_WNN for s in EXTRA_SEEDS)
ALL_CONTROLLERS = CONTROLLERS + EXTRA_CONTROLLERS


def is_wnn(k):
	return k.startswith("wnn_s") or k in EXTRA_CONTROLLERS


def wnn_tag(k):
	"""Run tag of a WNN controller id (wnn_sN = the l2b reference; <arm>_sN = an EXTRA_WNN arm)."""
	if k.startswith("wnn_s"):
		return WNN_TAG.format(s=int(k[5:]))
	arm, s = k.rsplit("_s", 1)
	return EXTRA_WNN_SEED.get(arm, {}).get(int(s), EXTRA_WNN[arm]).format(s=int(s))


def jitter_levels(cell_id):
	"""{scorer kwarg: level} of the CTRL-89 inertia / latency stress a joint cell carries (empty = none)."""
	L = CELL_LEVELS.get(cell_id, {})
	out = {}
	if "inertia" in L:
		out["inertia_jitter"] = float(L["inertia"])
	if "latency_ms" in L:
		out["control_latency_ms"] = tuple(float(x) for x in L["latency_ms"])
	return out


def apply(cell_id, ec):
	# CTRL-100: the scoring position sensor comes ONLY from ALLIN_POS_SENSOR, never from the run's
	# training argv (a sensor-trained arm is scored like every other controller of the cell).
	return with_pos_sensor(hold_reference(CELL[cell_id][4](ec)))


def hold_reference(ec):
	"""CTRL-101 (ABI 78): every cell here is the position-HOLD experiment. A tracking-trained run's argv carries
	--track fig8 [--track-eval-T T]; rebuilt as is, its report pools would fly the VAL figure at period T. Here it
	flies the ZERO reference table (hold: ev = -v, ar = 0) instead. ctrl101/track.py replaces the reference after
	this for the tracking read. Without --track (every pre-CTRL-101 run) ec is returned unchanged."""
	tr = getattr(ec, "track", None)
	if tr is None or tr.eval_period_s is None:
		return ec
	return dc.replace(ec, track=dc.replace(tr, eval_period_s=None))


def pos_sensor_spec():
	"""CTRL-100 (ABI 75): ALLIN_POS_SENSOR = a preset of wnn.control.pos_sensor_config.PRESETS
	(mocap | flow) or the 11 comma-separated Rust-layout values; unset/empty = no sensor."""
	return os.environ.get("ALLIN_POS_SENSOR", "").strip()


def with_pos_sensor(ec):
	"""The SCORED config's position sensor, from ALLIN_POS_SENSOR ONLY: the requested sensor on EVERY
	controller (WNN, MLP, rivals, row B — all read EpisodeConfig.stress_kwargs()), and the TRUTH
	(pos_sensor=None) when the variable is unset — a run's training sensor (rebuilt from its argv by
	load_run) never leaks into a scoring row."""
	spec = pos_sensor_spec()
	if not spec:
		return dc.replace(ec, pos_sensor=None) if getattr(ec, "pos_sensor", None) is not None else ec
	from wnn.control.pos_sensor_config import parse_pos_sensor
	return dc.replace(ec, pos_sensor=parse_pos_sensor(spec))


def pos_sensor_tag():
	"""Cache-name suffix of a pos-sensor variant ('' without one): '+pos-<spec>-<8 hex>', the hex a
	hash of the RESOLVED kwarg values, so an edited preset never reuses a stale cache."""
	spec = pos_sensor_spec()
	if not spec:
		return ""
	import hashlib, json
	from wnn.control.pos_sensor_config import parse_pos_sensor
	h = hashlib.sha1(json.dumps(parse_pos_sensor(spec).kwarg()).encode()).hexdigest()[:8]
	name = spec if "," not in spec else "custom"
	return f"+pos-{name}-{h}"
