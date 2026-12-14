"""ThresholdCalibration — how the thermometer ladder is fitted (CTRL-48, 08/11/2026).

WHY (docs/ctrl44b_thermometer_encoding_audit.md): every production fit used 10
calibration episodes at the 5 deg scorer tilt. Features dominated by between-episode
variance (d-hat, rate-I, coll_cmd, alt_err, e_x/e_y, yaw_err) then get ~10 independent
values, so their quantile ladders are a fresh random draw per seed; and the ladder
saturates 27-59% of the 8-30 deg states the DAgger trainer actually visits.

One typed config replaces the five hard-coded `num_episodes=10`. The defaults
reproduce the ABI-44 thresholds exactly (episodes 0-9 of the sampler's stream ARE
today's fit); any non-default value is a lineage break and needs a paired A/B.

  episodes  number of calibration episodes in the flown regime (default 10)
  regime    "flown"     — the run's own episode config (calib_episode_config)
            "train_mix" — the flown episodes POOLED with an equal number spread
                          uniformly over the trainer's curriculum tilts, easy -> full
                          (--rg-easy-tilt-deg .. --rg-full-tilt-deg, 8 -> 30 deg)
            "self"      — CTRL-147 (ruling D2, teacher-free): the UNTRAINED student flies the
                          run's own training draws itself (no teacher anywhere; Rust
                          sample_self_flown_features), then the ladder is frozen. The fixed
                          ladders (dense / outer-range / track-range) apply as for "flown"
  ladder    "quantile"  — uniform quantiles of each feature (legacy)
            "centred"   — for ZERO-REFERENCED features (feature_layout.ZERO_REFERENCED)
                          symmetric thresholds at +-Q_|x|(p_j), p_j = (j/h)^1.5 * p_max,
                          finer near 0; every other feature keeps the quantile ladder
  outer_quantile  the outermost quantile positions [q, 1-q] (both ladders); None keeps
            1/(b+1), b/(b+1). Lives HERE, not as a loose fit argument, so every fit site
            gets it with the rest of the calibration (09/11/2026: as a loose argument it
            reached 2 of 5 fit sites from 10/08 to 09/11 — commit 8542f4c1)
  student_samples  --threshold-refit-from-student: per-feature values the trained grid
            winner VISITED (ABI 49 sampler), pooled with the teacher samples at EVERY fit
            site. None = the teacher-only ladder. Same reason as outer_quantile: as a loose
            `extra_samples` argument the refit reached GRID only (10/08 to 09/11) while
            NEURONS, MEMORY, every held-out and stage-select re-fit the teacher ladder, so
            the trained stages never flew the refit ladder and GRID's held-out scored on a
            ladder its search was not run under.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from wnn.control.dense_inner_cuts import DenseInnerCuts
from wnn.control.input_outer_range import InputOuterRange
from wnn.control.track_input_range import TrackInputRange

CALIB_REGIMES = ("flown", "train_mix", "self")
CALIB_LADDERS = ("quantile", "centred")


@dataclass(frozen=True)
class ThresholdCalibration:
	episodes: int = 10
	regime: str = "flown"
	ladder: str = "quantile"
	easy_tilt_deg: float = 8.0
	full_tilt_deg: float = 30.0
	outer_quantile: float | None = None
	# ARM 2 (Luiz 12/11/2026): the yaw-error inputs (feature_layout.YAW_ERROR_FEATURES)
	# take the yaw-centred ladder — 0 a bin edge, symmetric, finest near 0 — whatever
	# `ladder` is; every other feature is untouched. False = byte-identical.
	yaw_centred: bool = False
	# Block 10 L2 (--yaw-centred-ladder dense): the yaw-error inputs take the DENSE
	# ladder (fixed inner cuts, no cut at 0 on an even ladder) instead of the
	# quantile-centred one. Needs yaw_centred. False = byte-identical.
	yaw_dense: bool = False
	# Block 10 L1 (--tilt-err-ladder dense, with --obs-tilt-ref-err): roll_err /
	# pitch_err take the DENSE ladder. False = byte-identical.
	tilt_dense: bool = False
	# Block 10 L2y (--obs-yaw-trim-err): the proportional yaw-error inputs (now the
	# trim-referenced error) take the L2y DENSE ladder. False = byte-identical.
	yaw_trim_dense: bool = False
	# CTRL-71 (--gyro-z-ladder dense): gyro_z takes the DENSE ladder with the fixed
	# rate cuts evaluator.DENSE_GYRO_Z_INNER_RAD_S. False = byte-identical.
	gyro_z_dense: bool = False
	# CTRL-75 (L2, --gyro-xy-ladder dense|dense_hold): gyro_x / gyro_y take the DENSE ladder
	# with the fixed rate cuts evaluator.GYRO_XY_LADDERS[...]. None = byte-identical.
	gyro_xy_ladder: str | None = None
	# CTRL-76 (L3, --yaw-err-outer-cut DEG): the proportional yaw-error inputs' outermost
	# dense-ladder pair becomes a fixed +-DEG. Needs yaw_dense. None = byte-identical.
	yaw_err_outer_deg: float | None = None
	# CTRL-79 (--yaw-integral-ladder dense): yaw_err_i takes the fixed 8-cut ladder
	# evaluator.DENSE_YAW_INTEGRAL_CUTS (feature units). False = byte-identical.
	yaw_integral_dense: bool = False
	# CTRL-107 lever 1 (--track-input-range): the tracking rows (ev_x/ev_y, ar_x/ar_y) take the
	# fixed log-uniform ladder over their physical range (track_input_range.py). None = byte-identical.
	track_range: TrackInputRange | None = None
	# CTRL-128 (--input-outer-range): the named rows keep their K innermost fitted cut pairs and their
	# outer cuts reach the measured physical range (input_outer_range.py). None = byte-identical.
	outer_range: InputOuterRange | None = None
	# CTRL-149 A1 (--dense-inner-cuts): the fixed inner cuts of the named dense ladders (gyro_xy, tilt) take new
	# VALUES, same count (dense_inner_cuts.py). None = byte-identical.
	inner_cuts: DenseInnerCuts | None = None
	student_samples: tuple | None = field(default=None, repr=False)

	def __post_init__(self):
		if int(self.episodes) < 1:
			raise ValueError(f"calibration episodes must be >= 1 (got {self.episodes})")
		if self.regime not in CALIB_REGIMES:
			raise ValueError(f"calibration regime {self.regime!r} — one of {list(CALIB_REGIMES)}")
		if self.ladder not in CALIB_LADDERS:
			raise ValueError(f"calibration ladder {self.ladder!r} — one of {list(CALIB_LADDERS)}")
		if self.yaw_dense and not self.yaw_centred:
			raise ValueError("calibration yaw_dense is an option of the yaw-centred ladder (yaw_centred=True)")
		self._check_yaw_err_outer()
		if self.gyro_xy_ladder not in (None, "dense", "dense_hold"):
			raise ValueError(f"calibration gyro_xy_ladder {self.gyro_xy_ladder!r} — one of None, 'dense', 'dense_hold'")
		if self.outer_quantile is not None and not 0.0 < float(self.outer_quantile) < 0.5:
			raise ValueError(f"calibration outer_quantile must be in (0, 0.5) (got {self.outer_quantile})")
		self._check_inner_cuts()
		if self.student_samples is not None and not self.student_sample_count():
			raise ValueError("calibration student_samples is set but empty — a refit with no samples is not a refit")

	def _check_inner_cuts(self) -> None:
		"""CTRL-149: --dense-inner-cuts re-values a dense ladder the calibration flies, never creates one."""
		if self.inner_cuts is None:
			return
		on = {"gyro_xy": self.gyro_xy_ladder is not None, "tilt": self.tilt_dense}
		off = [g for g in self.inner_cuts.names() if not on[g]]
		if off:
			raise ValueError(f"calibration inner_cuts names {off} whose dense ladder is off")

	def _check_yaw_err_outer(self) -> None:
		"""CTRL-76: the yaw outer cut is an option of the dense yaw ladder only."""
		if self.yaw_err_outer_deg is None:
			return
		if not self.yaw_dense or self.yaw_trim_dense:
			raise ValueError("calibration yaw_err_outer_deg needs the dense yaw ladder (yaw_dense, no yaw_trim_dense)")
		if not float(self.yaw_err_outer_deg) > 0.0:
			raise ValueError(f"calibration yaw_err_outer_deg must be > 0 (got {self.yaw_err_outer_deg})")

	def student_sample_count(self) -> int:
		"""Student samples per feature (0 when there is no refit)."""
		return len(self.student_samples[0]) if self.student_samples else 0

	def mix_tilts_deg(self) -> list[float]:
		"""train_mix: one extra episode per tilt, `episodes` of them, easy -> full."""
		if self.regime != "train_mix":
			return []
		n = int(self.episodes)
		if n == 1:
			return [float(self.full_tilt_deg)]
		step = (float(self.full_tilt_deg) - float(self.easy_tilt_deg)) / (n - 1)
		return [float(self.easy_tilt_deg) + i * step for i in range(n)]

	def token(self) -> str:
		"""Provenance calib= value."""
		base = f"eps:{int(self.episodes)},regime:{self.regime},ladder:{self.ladder}"
		# Appended only when set, so every default-calibration token stays byte-identical.
		if self.outer_quantile is not None:
			base = f"{base},outerq:{float(self.outer_quantile):g}"
		if self.yaw_centred:
			base = f"{base},yaw:{'dense' if self.yaw_dense else 'centred'}"
		if self.tilt_dense:
			base = f"{base},tilt:dense"
		if self.yaw_trim_dense:
			base = f"{base},yawtrim:dense"
		if self.gyro_z_dense:
			base = f"{base},gyroz:dense"
		if self.gyro_xy_ladder is not None:
			base = f"{base},gyroxy:{self.gyro_xy_ladder}"
		if self.yaw_err_outer_deg is not None:
			base = f"{base},yawout:{float(self.yaw_err_outer_deg):g}"
		if self.yaw_integral_dense:
			base = f"{base},yawi:dense"
		if self.track_range is not None:
			base = f"{base},track:{self.track_range.token()}"
		if self.outer_range is not None:
			base = f"{base},outer:{self.outer_range.token()}"
		if self.inner_cuts is not None:
			base = f"{base},inner:{self.inner_cuts.token()}"
		return base if self.student_samples is None else f"{base},student:{self.student_sample_count()}"


@dataclass(frozen=True)
class CalibrationFit:
	"""A fitted ladder (tightly-coupled result of the calibration): the flat
	thresholds and the features whose calibration samples had ZERO spread (the
	measured constant set --drop-constant-features excludes)."""
	thresholds: list
	constant_features: tuple


def calibration_from_args(args) -> ThresholdCalibration:
	"""The run's calibration config from phased_ga's CLI (defaults = ABI 44)."""
	return ThresholdCalibration(
		episodes=int(getattr(args, "calib_episodes", 10)),
		regime=str(getattr(args, "calib_regime", "flown")),
		ladder=str(getattr(args, "calib_ladder", "quantile")),
		easy_tilt_deg=float(getattr(args, "rg_easy_tilt_deg", 8.0)),
		full_tilt_deg=float(getattr(args, "rg_full_tilt_deg", 30.0)),
		outer_quantile=getattr(args, "threshold_outer_quantile", None),
		yaw_centred=bool(getattr(args, "yaw_centred_ladder", False)),
		yaw_dense=getattr(args, "yaw_centred_ladder", None) == "dense",
		tilt_dense=bool(getattr(args, "obs_tilt_ref_err", False))
		and getattr(args, "tilt_err_ladder", "dense") == "dense",
		yaw_trim_dense=bool(getattr(args, "obs_yaw_trim_err", False) or getattr(args, "obs_yaw_trim_err_p", False)),
		gyro_z_dense=getattr(args, "gyro_z_ladder", None) == "dense",
		gyro_xy_ladder=getattr(args, "gyro_xy_ladder", None),
		yaw_err_outer_deg=getattr(args, "yaw_err_outer_cut", None),
		yaw_integral_dense=getattr(args, "yaw_integral_ladder", "quantile") == "dense",
		track_range=track_range_from_args(args),
		outer_range=outer_range_from_args(args),
		inner_cuts=inner_cuts_from_args(args),
		# Set by phased_ga's refit (_refit_thresholds_from_student) once the grid winner
		# has been rolled out; every later fit site reads it from here.
		student_samples=getattr(args, "_threshold_refit_samples", None),
	)


def track_range_from_args(args) -> "TrackInputRange | None":
	"""CTRL-107: --track-input-range parsed (None when unset)."""
	spec = getattr(args, "track_input_range", None)
	return None if spec is None else TrackInputRange.parse(spec)


def outer_range_from_args(args) -> "InputOuterRange | None":
	"""CTRL-128: --input-outer-range parsed (None when unset)."""
	spec = getattr(args, "input_outer_range", None)
	return None if spec is None else InputOuterRange.parse(spec)


def inner_cuts_from_args(args) -> "DenseInnerCuts | None":
	"""CTRL-149: --dense-inner-cuts parsed (None when unset)."""
	spec = getattr(args, "dense_inner_cuts", None)
	return None if spec is None else DenseInnerCuts.parse(spec)


__all__ = ["ThresholdCalibration", "CalibrationFit", "CALIB_REGIMES", "CALIB_LADDERS",
           "calibration_from_args", "track_range_from_args", "outer_range_from_args", "inner_cuts_from_args"]
