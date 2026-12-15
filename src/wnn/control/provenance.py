"""Run provenance for controller markers (multi-axis programme spec, rule R9).

Every banked marker has to say WHICH CODE produced it: the controller wheel
(name-version), its ABI, a hash of the compiled extension actually loaded, the
git HEAD of the Python tree, and the fitness-pool scheme the search ran under.
Without these, "the four anchor markers predate the 08/09 label-fix wheel" is a
sentence in a memory note instead of a field a script can check.

The chain of custody is .out -> grep -> marker JSON (scripts/controller_arm_lib.sh),
so this module prints ONE greppable line, `[provenance] key=value ...`, next to the
existing `fitness_pools=` header. Every accessor is fail-safe: a run must never
die at startup because git is absent or the wheel lacks a metadata record — a
missing value prints as `unknown`, which is itself a finding, not a crash.
"""

import hashlib
import importlib.metadata
import os
import subprocess
from dataclasses import dataclass


PROVENANCE_PREFIX = "[provenance]"
# 17/11/2026 (determinism audit): the process environment that can change a result
# (WNN_* switches, RAYON_* thread pools) and the resolved scoring device, as a SECOND
# header line so the `[provenance]` line's format (parsed by markers) stays unchanged.
PROVENANCE_ENV_PREFIX = "[provenance-env]"
ENV_PREFIXES = ("WNN_", "RAYON_")
UNKNOWN = "unknown"
_SHA_PREFIX_HEX = 16


@dataclass(frozen=True)
class ControllerProvenance:
	"""What produced a run. Frozen so a marker cannot be re-attributed after the fact."""

	wheel: str          # "ram_controller-2026.212.37" (dist name-version) or "unknown"
	abi: int            # ABI_VERSION of the loaded extension; 0 when unavailable
	wheel_sha256: str   # first 16 hex of sha256 over the compiled .so actually imported
	git: str            # short HEAD of the Python tree, "+dirty" when the tree has edits
	fitness_pools: str  # the same label the "Pop=..." header prints
	# ABI 35 item I: the RESOLVED plant motor lag "T s:source" (e.g. "0.2s:airframe:grafe2026").
	# Printed BEFORE fitness_pools, which must stay last (it may contain spaces).
	motor_lag: str = UNKNOWN
	# ABI 36: what the --obs-pwm feature reported — "delivered" (motor lag on: the
	# student's u_a estimate − anchor), "command" (lag off: the accumulator −
	# anchor), "off". Printed BEFORE fitness_pools.
	obs_pwm: str = UNKNOWN
	# ABI 38 (Luiz 06/11/2026): the TRAINING plant's motor asymmetry —
	# "per_episode:<mag>" (±mag drawn every training episode: a lineage break for
	# every run with motor_asym_mag > 0, e.g. L4C), "fixed" or "off".
	# Printed BEFORE fitness_pools.
	train_asym: str = UNKNOWN
	# ABI 38 (CTRL-27): the controller ARCHITECTURE — "cascade:teacher=<t>:inner=
	# pidfw_rate@<Hz>:outer_hz=<Hz>:range=<T,p,q,r>:gamma=<T,p,q,r>" (the WNN outer
	# loop over the firmware rate PID, lineage _ct38) or "motor:teacher=<t>" (the
	# WNN emits motor pwm). Printed BEFORE fitness_pools.
	arch: str = UNKNOWN
	# ABI 42 (CTRL-39): what the reference recorders fed the student's applied-actuator
	# inputs — "flown" (the command the plant received; wheel RECORDER_INPUTS) or
	# "student" (a pre-fix wheel: motor-level obs_dhat / obs_pwm MEMORY universes were
	# recorded on the student's own command). Printed BEFORE fitness_pools.
	recorder: str = UNKNOWN
	# ABI 44 (08/11/2026): how output neurogenesis lays out the output layer —
	# "segment" (every bank / E-I half resizes at its own tail: the bank-growth fix)
	# or "flat" (a pre-44 wheel: the flat-tail resize that remapped banks). Printed
	# BEFORE fitness_pools.
	neuro: str = UNKNOWN
	# CTRL-45: the axis receptive-field setting — "off" or "axis:cross=<c>".
	rf: str = UNKNOWN
	# CTRL-48: the thermometer calibration "eps:N,regime:R,ladder:L" and the excluded
	# features "off" | "constant" | "names:a+b" | "constant+names:a+b".
	calib: str = UNKNOWN
	drop: str = UNKNOWN
	# CTRL-46 (ABI 46): the DAgger write rule ("last" | "vote:<θ>"), the label attitude
	# ("true" | "estimate") and the Mahony-bias predictor block ("off" | "on").
	write: str = UNKNOWN
	label: str = UNKNOWN
	abp: str = UNKNOWN
	# 09/11/2026 (docs/ctrl_dres_failures.md ideas #3/#4): the stage-select tail term
	# ("off" | "near_fail:<deg>") and the DAgger trainer's horizontal starts ("off" |
	# "xy:<m|scorer>,vxy:<m/s>"). Printed BEFORE fitness_pools.
	select: str = UNKNOWN
	train_ic: str = UNKNOWN
	# Block 10 L3 (ABI 51): the altitude integrator ("pi" | "pole3"); "" = off, and the
	# token is then NOT printed, so every pre-block-10 line is unchanged.
	alt: str = ""
	# Block 10 L2y (ABI 51): "trim" when the yaw error inputs are trim-referenced
	# (--obs-yaw-trim-err); "" = off and NOT printed.
	yawref: str = ""
	# CTRL-48 block 10b: "hold" when the fitness pos column ranks pos_hold
	# (--fit-pos-metric hold); "" = the whole-episode pos and NOT printed.
	pos_metric: str = ""
	dmax_yaw: str = ""  # ABI 57 --delta-max-yaw ("" = unset: the line is unchanged)
	dleak_yaw: str = ""  # ABI 63 --delta-leak-yaw ("" = unset: the line is unchanged)
	ylead: str = ""  # ABI 64 --obs-yaw-lead: its tau in s ("" = off: the line is unchanged)
	# CTRL-86 S1/S2 (ABI 65): the extended plant actuator — "down=<T_down>s" and/or
	# "idle=<pwm_min>" ("" = the ABI-64 actuator: the line is unchanged).
	actuator: str = ""
	# CTRL-83 D2 (ABI 66): "nominal" when the collective anchor rides the NOMINAL mass
	# (--anchor-mass nominal, a lineage switch); "" = the true-mass anchor, NOT printed.
	anchor: str = ""
	# CTRL-58: the staged-refinement config (refine_config.refine_token); "" = off and
	# NOT printed, so every line without --refine-fitness/--refine-select is unchanged.
	refine: str = ""
	# CTRL-87 (ABI 68): the TRAINING motor-lag spread "uniform:<lo>,<hi>" (--train-motor-lag-range);
	# "" = the fixed lag and NOT printed. The training wear spread rides train_asym above.
	train_lag: str = ""
	# CTRL-89 (ABI 70): the TRAINING plant jitter "inertia:<j>+latency:<lo>,<hi>ms"
	# (--train-inertia-jitter / --train-latency-range); "" = off and NOT printed.
	train_jitter: str = ""
	# ABI 70: the golden-cell TRAINING ranges "mass:<m>+noise:x<k>+asym:<lo>,<hi>"
	# (--train-mass-jitter / --train-noise-scale / --train-motor-asym-range); "" = off, NOT printed.
	train_plant: str = ""
	# CTRL-92 (ABI 72): the privileged DAgger teacher "privileged[+drop_infeasible]"
	# (--teacher-privileged / --teacher-drop-infeasible); "" = off, NOT printed.
	teacher_priv: str = ""
	# CTRL-101 (ABI 78): the TRAIN tracking task + the student's tracking rows
	# ("track:fig8:..+rows:ev+ar", TrackConfig.provenance); "" = off and NOT printed.
	track: str = ""
	# CTRL-120: "on" under --ga-dedupe-population on; "" = off and NOT printed.
	ga_dedupe: str = ""

	def line(self) -> str:
		"""The single greppable line the ladder copies into the marker."""
		return (f"{PROVENANCE_PREFIX} wheel={self.wheel} abi={self.abi} "
		        f"wheel_sha256={self.wheel_sha256} git={self.git} "
		        f"motor_lag={self.motor_lag} "
		        f"obs_pwm={self.obs_pwm} "
		        f"train_asym={self.train_asym} "
		        f"arch={self.arch} "
		        f"recorder={self.recorder} "
		        f"neuro={self.neuro} "
		        f"rf={self.rf} "
		        f"calib={self.calib} "
		        f"drop={self.drop} "
		        f"write={self.write} "
		        f"label={self.label} "
		        f"abp={self.abp} "
		        f"select={self.select} "
		        f"train_ic={self.train_ic} "
		        + (f"alt={self.alt} " if self.alt else "")
		        + (f"yawref={self.yawref} " if self.yawref else "")
		        + (f"pos_metric={self.pos_metric} " if self.pos_metric else "")
		        + (f"dmax_yaw={self.dmax_yaw} " if self.dmax_yaw else "")
		        + (f"dleak_yaw={self.dleak_yaw} " if self.dleak_yaw else "")
		        + (f"ylead={self.ylead} " if self.ylead else "")
		        + (f"actuator={self.actuator} " if self.actuator else "")
		        + (f"anchor={self.anchor} " if self.anchor else "")
		        + (f"refine={self.refine} " if self.refine else "")
		        + (f"train_lag={self.train_lag} " if self.train_lag else "")
		        + (f"train_jitter={self.train_jitter} " if self.train_jitter else "")
		        + (f"train_plant={self.train_plant} " if self.train_plant else "")
		        + (f"teacher_priv={self.teacher_priv} " if self.teacher_priv else "")
		        + (f"track={self.track} " if self.track else "")
		        + (f"ga_dedupe={self.ga_dedupe} " if self.ga_dedupe else "") +
		        f"fitness_pools={self.fitness_pools}")


def obs_pwm_convention(obs_pwm: bool, motor_lag_s: float) -> str:
	"""ABI 36 rule, mirrored from WnnController::obs_pwm_delivered: under motor lag
	the obs_pwm feature IS the delivered-actuator estimate; lag off it is the command."""
	if not obs_pwm:
		return "off"
	return "delivered" if float(motor_lag_s) > 0.0 else "command"


def _axes_suffix(mask: int) -> str:
	"""ABI 62: an axis subset's token suffix — empty for all three (ABI-61 tokens unchanged)."""
	if int(mask) == 7:
		return ""
	return "(axes=" + "".join("xyz"[a] for a in range(3) if (int(mask) >> a) & 1) + ")"


def arch_token(ctbr: "dict | None", teacher: str, action_repeat: int, dt: float) -> str:
	"""ABI 38: the provenance arch= value (see ControllerProvenance.arch)."""
	if ctbr is None:
		return f"motor:teacher={teacher}"
	fmt = lambda xs: ",".join(f"{float(x):g}" for x in xs)
	outer_hz = 1.0 / (max(int(action_repeat), 1) * float(dt))
	tok = (f"cascade:teacher={teacher}:inner=pidfw_rate@{float(ctbr['attitude_hz']):g}Hz:"
	       f"outer_hz={outer_hz:g}:range={fmt(ctbr['range'])}:gamma={fmt(ctbr['gamma'])}")
	# CTRL-38: the cascade input blocks, named only when on (ABI-40 tokens unchanged).
	if ctbr.get("obs_rate_i"):
		tok += ":obs=rate_i" + _axes_suffix(ctbr.get("obs_rate_i_axes", 7))
	if ctbr.get("obs_rate_err_tau") is not None:   # ABI 62 (CTRL-69)
		tok += f":obs=rate_err(tau={float(ctbr['obs_rate_err_tau']):g})" + _axes_suffix(ctbr.get("obs_rate_err_axes", 7))
	if ctbr.get("obs_dhat_plant") is not None:
		tok += ":obs=dhat"
	if ctbr.get("obs_dhat_residual_plant") is not None:   # CTRL-48
		tok += ":obs=dhat_resid"
	if ctbr.get("absolute_banks"):   # CTRL-155 A1 (ABI 101), named only when on
		tok += f":abs_banks={int(ctbr['absolute_banks'])}"
	if ctbr.get("obs_sp_prev"):   # CTRL-155 A2 (ABI 101), named only when on
		tok += ":obs=sp_prev"
	return tok


def collect_provenance(fitness_pools: str, motor_lag: str = UNKNOWN, obs_pwm: str = UNKNOWN,
                       train_asym: str = UNKNOWN, arch: str = UNKNOWN,
                       rf: str = UNKNOWN, calib: str = UNKNOWN,
                       drop: str = UNKNOWN, write: str = UNKNOWN, label: str = UNKNOWN,
                       abp: str = UNKNOWN, select: str = UNKNOWN,
                       train_ic: str = UNKNOWN, alt: str = "", yawref: str = "", pos_metric: str = "",
                       dmax_yaw: str = "", refine: str = "", dleak_yaw: str = "",
                       ylead: str = "", actuator: str = "", anchor: str = "",
                       train_lag: str = "", train_jitter: str = "",
                       train_plant: str = "", teacher_priv: str = "", track: str = "",
                       ga_dedupe: str = "") -> ControllerProvenance:
	"""Gather every field, never raising: each accessor degrades to UNKNOWN / 0."""
	wheel, abi, sha = _wheel_identity()
	return ControllerProvenance(
		wheel=wheel,
		abi=abi,
		wheel_sha256=sha,
		git=_git_head(os.path.dirname(os.path.abspath(__file__))),
		fitness_pools=fitness_pools,
		motor_lag=motor_lag.replace(" ", "_").replace('"', ""),
		obs_pwm=obs_pwm.replace(" ", "_").replace('"', ""),
		train_asym=train_asym.replace(" ", "_").replace('"', ""),
		arch=arch.replace(" ", "_").replace('"', ""),
		recorder=_recorder_inputs(),
		neuro=_neuro_layout(),
		rf=rf.replace(" ", "_").replace('"', ""),
		calib=calib.replace(" ", "_").replace('"', ""),
		drop=drop.replace(" ", "_").replace('"', ""),
		write=write.replace(" ", "_").replace('"', ""),
		label=label.replace(" ", "_").replace('"', ""),
		abp=abp.replace(" ", "_").replace('"', ""),
		select=select.replace(" ", "_").replace('"', ""),
		train_ic=train_ic.replace(" ", "_").replace('"', ""),
		alt=alt.replace(" ", "_").replace('"', ""),
		yawref=yawref.replace(" ", "_").replace('"', ""),
		pos_metric=pos_metric.replace(" ", "_").replace('"', ""),
		dmax_yaw=dmax_yaw.replace(" ", "_").replace('"', ""),
		dleak_yaw=dleak_yaw.replace(" ", "_").replace('"', ""),
		ylead=ylead.replace(" ", "_").replace('"', ""),
		actuator=actuator.replace(" ", "_").replace('"', ""),
		anchor=anchor.replace(" ", "_").replace('"', ""),
		refine=refine.replace(" ", "_").replace('"', ""),
		train_lag=train_lag.replace(" ", "_").replace('"', ""),
		train_jitter=train_jitter.replace(" ", "_").replace('"', ""),
		train_plant=train_plant.replace(" ", "_").replace('"', ""),
		teacher_priv=teacher_priv.replace(" ", "_").replace('"', ""),
		track=track.replace(" ", "_").replace('"', ""),
		ga_dedupe=ga_dedupe,
	)


def _recorder_inputs() -> str:
	"""CTRL-39: "flown" on a fixed wheel, "student" on a pre-ABI-42 one, never raises."""
	try:
		from wnn.control import _accel
		return str(getattr(_accel.require_accel(), "RECORDER_INPUTS", "student"))
	except Exception:
		return UNKNOWN


def _neuro_layout() -> str:
	"""ABI 44: "segment" on a bank-aware wheel, "flat" on a pre-44 one, never raises."""
	try:
		from wnn.control import _accel
		return str(getattr(_accel.require_accel(), "NEURO_LAYOUT", "flat"))
	except Exception:
		return UNKNOWN


def _wheel_identity() -> tuple[str, int, str]:
	"""(dist name-version, ABI, .so hash) of the controller extension in use.

	Goes through the facade so the transition fallback (combined ram_accelerator
	wheel) is reported as what it is, not as a ram_controller build."""
	try:
		from wnn.control import _accel
		mod = _accel.require_accel()
	except Exception:
		return UNKNOWN, 0, UNKNOWN
	name = getattr(mod, "__name__", UNKNOWN).split(".")[0]
	abi = int(getattr(mod, "ABI_VERSION", 0) or 0)
	return _dist_label(name), abi, _module_sha256(mod)


def _dist_label(dist_name: str) -> str:
	try:
		return f"{dist_name}-{importlib.metadata.version(dist_name)}"
	except Exception:
		return f"{dist_name}-{UNKNOWN}"


def _module_sha256(mod) -> str:
	"""Hash of the compiled extension file. `mod.__file__` may be the package
	__init__.py (maturin layout) — hash the .so beside it in that case."""
	try:
		path = getattr(mod, "__file__", None)
		if path is None:
			return UNKNOWN
		if path.endswith("__init__.py"):
			path = _first_extension_in(os.path.dirname(path))
		if path is None:
			return UNKNOWN
		with open(path, "rb") as fh:
			return hashlib.sha256(fh.read()).hexdigest()[:_SHA_PREFIX_HEX]
	except Exception:
		return UNKNOWN


def _first_extension_in(directory: str) -> str | None:
	for entry in sorted(os.listdir(directory)):
		if entry.endswith(".so") or entry.endswith(".pyd"):
			return os.path.join(directory, entry)
	return None


def _git_head(source_dir: str) -> str:
	"""Short HEAD of the tree the Python was imported from, '+dirty' if edited.
	A 2 s timeout so a hung git (network FS, lock) cannot stall a run."""
	try:
		head = _git(source_dir, "rev-parse", "--short", "HEAD")
		if not head:
			return UNKNOWN
		dirty = _git(source_dir, "status", "--porcelain", "--untracked-files=no")
		return head + ("+dirty" if dirty else "")
	except Exception:
		return UNKNOWN


def _git(cwd: str, *args: str) -> str:
	result = subprocess.run(
		["git", *args], cwd=cwd, capture_output=True, text=True, timeout=2.0, check=False,
	)
	return result.stdout.strip() if result.returncode == 0 else ""


def env_header_line(eval_mode: str) -> str:
	"""`[provenance-env] eval=<gpu|cpu|hybrid> KEY=VALUE ...` — every WNN_* / RAYON_*
	variable set in this process, sorted; `(none)` when none is set (the defaults)."""
	keys = sorted(k for k in os.environ if k.startswith(ENV_PREFIXES))
	env = " ".join(f"{k}={os.environ[k].replace(' ', '_')}" for k in keys) or "(none)"
	return f"{PROVENANCE_ENV_PREFIX} eval={eval_mode} {env}"
