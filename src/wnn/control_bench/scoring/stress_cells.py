"""The stress cells: THE pre-registered CTRL-83 grid (docs/ctrl83_stress_panel_prereg.md §2) + the all-in cell.

WNN-7: moved from logs/controller/ctrl83/cells.py. The cells (pure EpisodeConfig transforms), the T/W floor and the
scoring position sensor live here; WHICH run a controller id names is DATA now (registry/run_registry.py), and the
rival rows are registry/controller_ids.RIVALS.

ONE source for every cell. A cell is a pure function nominal EpisodeConfig -> stressed
EpisodeConfig; it changes ONE plant parameter, never the controller. The controller is
frozen: the published genome AND its thermometer thresholds, which are always fitted on
the NOMINAL config (scoring/cell_score.py), so a stressed cell never re-quantizes the inputs.

The stressed config is handed to BOTH scorers: ControllerEvaluator.score_genomes (WNN)
and classical_baseline.teacher_metrics (rivals). cell_score.py gates that the plant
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
    arguments, applied to the CAPTURED scorer call (scoring/cell_score.py) and to the row-B fixture (rowb.py), so every scorer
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
TILT_CLAMP_DEG = 40.0   # the one tilt clamp of every controller, hold and tracking (CTRL-101 D5, CTRL-176)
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
	f = levels_of(cell_id).get("tw_floor")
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


# The three pieces another condition builds on (CTRL-219, ordinary_day/condition.py).
wear_between, noise_times, require_nominal_lag = _wear_range, _noise, _check_joint_plant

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

# Each joint cell's LEVELS: the ONE source its transform AND cell_score.py's G3 gate read (a cell and its gate
# cannot disagree; tests/controller_ctrl83_cells.py pins it).
CELL_LEVELS = {"all": ALL_LEVELS, "all_a70": ALL_LEVELS_A70, "all_a69": ALL_LEVELS_A69, "all_v1": ALL_LEVELS_V1, "allz90": ALLZ90_LEVELS}
# The lag range each joint cell draws per episode (cell_score.py G3).
CELL_LAG_RANGE = {c: L["lag_range"] for c, L in CELL_LEVELS.items()}

def mismatch_level(cell_id):
	"""CTRL-205: the MismatchLevel an `mm_...` id names (mismatch/level.py), None for every cell of CELLS."""
	from wnn.control_bench.mismatch.level import MismatchLevel
	return MismatchLevel.from_cell(cell_id) if cell_id not in CELL and MismatchLevel.is_cell(cell_id) else None


def ordinary_day(cell_id):
	"""CTRL-219: the OrdinaryDay a `day...` id names (ordinary_day/cells.py), None for every other cell."""
	from wnn.control_bench.ordinary_day.cells import condition
	return condition(cell_id)


def scorer_kwargs(cell_id) -> dict:
	"""What a cell adds to a scorer call beyond its config (CTRL-219); scoring/capture.py puts it on the recorded and the flown call."""
	from wnn.control_bench.ordinary_day.cells import scorer_kwargs as extra
	return extra(cell_id)


def levels_of(cell_id):
	"""The LEVELS dict of a cell ({} for a one-factor cell of CELLS)."""
	day = ordinary_day(cell_id)
	if day is not None:
		return day.levels()
	m = mismatch_level(cell_id)
	return CELL_LEVELS.get(cell_id, {}) if m is None else m.levels()


def episodes_of(cell_id):
	"""Flights per unit a floored cell keeps."""
	m = mismatch_level(cell_id)
	return N_EPISODES if m is None else m.episodes


def transform_of(cell_id):
	day = ordinary_day(cell_id)
	if day is not None:
		return day.scored
	m = mismatch_level(cell_id)
	return CELL[cell_id][4] if m is None else m.transform


def jitter_levels(cell_id):
	"""{scorer kwarg: level} of the CTRL-89 inertia / latency stress a joint cell carries (empty = none)."""
	L = levels_of(cell_id)
	out = {}
	if "inertia" in L:
		out["inertia_jitter"] = float(L["inertia"])
	if "latency_ms" in L:
		out["control_latency_ms"] = tuple(float(x) for x in L["latency_ms"])
	return out


def apply(cell_id, ec):
	# CTRL-100: the scoring position sensor comes ONLY from ALLIN_POS_SENSOR, never from the run's
	# training argv (a sensor-trained arm is scored like every other controller of the cell).
	return read_err_ref(with_pos_sensor(hold_reference(common_tilt_clamp(transform_of(cell_id)(ec)))))


def err_ref_mode():
	"""CTRL-152: the G5 reference a READ scores err° / steady° against. ALLIN_ERR_REF unset / '' = the fixed 1 rad/s
	law (THE read, every row); 'own' = the row's own teacher law (EpisodeConfig.teacher_omega(): the added column
	beside err°, never replacing it). Rust computes the reference either way; this only picks the omega passed."""
	mode = os.environ.get("ALLIN_ERR_REF", "").strip()
	if mode not in ("", "own"):
		raise SystemExit(f"ALLIN_ERR_REF={mode!r}: '' (the fixed law) or 'own'")
	return mode


def read_err_ref(ec):
	"""The READ's G5 reference on a scored config: a run's own --train-err-ref (CTRL-152 option B) never leaks into
	the read; under ALLIN_ERR_REF=own a row with a --teacher-pos-omega teacher reads its own law."""
	own = err_ref_mode() == "own" and getattr(ec, "teacher_pos_omega", None) is not None
	if not hasattr(ec, "train_err_ref"):
		return ec
	return dc.replace(ec, train_err_ref="teacher" if own else "fixed")


def err_ref_tag():
	"""Cache-name suffix of the own-law read ('' for THE read)."""
	return "+ref-own" if err_ref_mode() == "own" else ""


def hold_reference(ec):
	"""CTRL-101 (ABI 78): every cell here is the position-HOLD experiment. A tracking-trained run's argv carries
	--track fig8 [--track-eval-T T]; rebuilt as is, its report pools would fly the VAL figure at period T. Here it
	flies the ZERO reference table (hold: ev = -v, ar = 0) instead. scoring/track.py replaces the reference after
	this for the tracking read. Without --track (every pre-CTRL-101 run) ec is returned unchanged."""
	from wnn.control.hold_select import hold_episode_config   # CTRL-151: the one definition (CTRL-146: a shape too)
	return hold_episode_config(ec)


def pos_sensor_spec():
	"""CTRL-100 (ABI 75): ALLIN_POS_SENSOR = a preset of wnn.control.pos_sensor_config.PRESETS
	(mocap | flow) or the 11 comma-separated Rust-layout values; unset/empty = no sensor."""
	return os.environ.get("ALLIN_POS_SENSOR", "").strip()


def common_tilt_clamp(ec):
	"""CTRL-176 (Luiz 22/12/2026): every controller's position-loop / reference tilt is clamped at TILT_CLAMP_DEG on hold
	too. A tracking-trained run's hold read already carried 40 deg; the rivals and the hold-only runs kept the 0.5236 rad
	default. The clamp is also the rivals' flight-law limit: over 300 hold flights each, PID and both MPCOFs fly the
	same bits at 30 and 40 deg, and LQI differs only on 5 flights that crash either way."""
	return dc.replace(ec, pos_max_tilt_rad=float(np.radians(TILT_CLAMP_DEG)))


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
	from wnn.control.pos_sensor_config import parse_pos_sensor
	from wnn.io.canonical_key import canonical_sha1
	h = canonical_sha1(parse_pos_sensor(spec).kwarg())[:8]   # WNN-12/14: canonical YAML key (new hex; old = sha1 of json.dumps)
	name = spec if "," not in spec else "custom"
	return f"+pos-{name}-{h}"
