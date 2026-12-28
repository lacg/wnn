"""GraftSettings: the IDS focused-graft params resolved once (IDS-86, design §5).

`from_params` returns None when `ids_graft_strata_map` is "off" (the default): no graft
object, no column retention, no RNG draw. Every other `ids_graft_*` key is then refused.
When on, every list is per stratum in map order and every refusal of design §5 is a
ValueError at ingestion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

GRAFT_PREFIX = "ids_graft_"
MAX_GRAFT_WIDTH = 256
SEARCHES = ("grid", "coarse_fine")
SELECTS = ("one_se", "one_sd", "argmax")
POOLS = ("focused", "anchored_random", "random")
# The registered strata maps (src/wnn/ids/graft_strata/<map>/<dataset>.yaml): strata_v1 = IDS-86
# (found on unswr VAL); strata_t1 = IDS-87b (re-derived on unswt TRAIN 5-fold CV only); strata_v2wide = IDS-88
# (strata_v1's strata and anchors, one 7-feature set per stratum; docs/ids88_gwide_prereg.md).
# strata_x1: IDS-95 cicids/ciciot (map files land as data); strata_train_only_v1: IDS-201, UNSW with the train-only top 20
STRATA_MAPS = ("strata_v1", "strata_t1", "strata_v2wide", "strata_x1", "strata_train_only_v1")
COARSE_ONLY = ("ids_graft_coarse_widths", "ids_graft_refine", "ids_graft_fine_step", "ids_graft_fine_radius",
	"ids_graft_fine_step_w")


@dataclass(frozen=True)
class GraftSettings:
	strata_map: str
	strata: tuple[str, ...]
	bit_rule: str
	widths: tuple[tuple[int, ...], ...]
	qs: tuple[tuple[int, ...], ...]
	search: str
	coarse_widths: tuple[tuple[int, ...], ...]
	refine: tuple[bool, ...]
	fine_step: int
	fine_radius: int
	select: str
	anchor_bits: int
	fpr_margin: float
	replace_rule: str
	pool: str
	seed: int
	source_flow: Optional[int]
	# IDS-87 B1-a: the fine pass's WIDTH step when it differs from the q step (a width ladder
	# rescaled to a smaller encoder, q unchanged). None = fine_step for both (IDS-86).
	fine_step_w: Optional[int] = None
	# IDS-89 (b): per stratum (map order), ((feature, n), ...) sorted by feature: every focused
	# neuron of that stratum draws up to n of its non-anchor bits from the feature's bits in its
	# source (the stratum's TRAIN pool for "focused"). None = no quota anywhere (IDS-86..88 draws).
	feature_quota: Optional[tuple[tuple[tuple[str, int], ...], ...]] = None

	@classmethod
	def from_params(cls, params: dict) -> Optional["GraftSettings"]:
		map_name = params.get("ids_graft_strata_map", "off")
		if map_name == "off":
			cls._refuse_keys_without_map(params)
			return None
		if map_name not in STRATA_MAPS:
			raise ValueError(f"ids_graft_strata_map={map_name!r}: expected 'off' or one of {STRATA_MAPS} (e.g. 'strata_v1')")
		strata = cls._strata(params, map_name)
		s = cls._build(params, map_name, strata)
		s._validate(params)
		return s

	@staticmethod
	def _refuse_keys_without_map(params: dict) -> None:
		stray = sorted(k for k in params if k.startswith(GRAFT_PREFIX) and k != "ids_graft_strata_map")
		if stray:
			raise ValueError(f"{stray} need ids_graft_strata_map='strata_v1' or another map of {STRATA_MAPS} (it is 'off')")

	@staticmethod
	def _strata(params: dict, map_name: str) -> tuple[str, ...]:
		from wnn.ids.graft_strata_map import GraftStrataMap
		names = params.get("ids_graft_strata")
		return GraftStrataMap.load(map_name, params.get("ids_dataset", "unsw-nb15"),
			tuple(names) if names is not None else None).names

	@classmethod
	def _build(cls, params: dict, map_name: str, strata: tuple[str, ...]) -> "GraftSettings":
		n = len(strata)
		coarse = params.get("ids_graft_search", "grid") == "coarse_fine"
		return cls(
			strata_map=map_name, strata=strata,
			bit_rule=params.get("ids_graft_bit_rule", "rfgain80_v1"),
			widths=cls._lists(params, "ids_graft_widths", n),
			qs=cls._lists(params, "ids_graft_qs", n),
			search=params.get("ids_graft_search", "grid"),
			coarse_widths=cls._lists(params, "ids_graft_coarse_widths", n, ((80, 120, 160),) * n) if coarse else (),
			refine=tuple(bool(x) for x in params.get("ids_graft_refine", ())) if coarse else (),
			fine_step=int(params.get("ids_graft_fine_step", 8)),
			fine_radius=int(params.get("ids_graft_fine_radius", 3)),
			select=params.get("ids_graft_select", "one_se"),
			anchor_bits=int(params.get("ids_graft_anchor_bits", 2)),
			fpr_margin=cls._required_margin(params),
			replace_rule=params.get("ids_graft_replace_rule", "random_lastcopy_v1"),
			pool=params.get("ids_graft_pool", "focused"),
			seed=int(params.get("ids_graft_seed", params.get("seed", 42))),
			source_flow=cls._source_flow(params),
			fine_step_w=int(params["ids_graft_fine_step_w"]) if coarse and "ids_graft_fine_step_w" in params else None,
			feature_quota=cls._feature_quota(params, n),
		)

	@staticmethod
	def _lists(params: dict, key: str, n: int, default=None) -> tuple[tuple[int, ...], ...]:
		value = params.get(key, default)
		if value is None:
			raise ValueError(f"{key} is REQUIRED with a graft (one list per stratum)")
		if len(value) != n or any(not isinstance(v, (list, tuple)) or not v for v in value):
			raise ValueError(f"{key}={value!r}: expected {n} non-empty lists (one per stratum)")
		return tuple(tuple(int(x) for x in v) for v in value)

	@staticmethod
	def _feature_quota(params: dict, n: int) -> Optional[tuple[tuple[tuple[str, int], ...], ...]]:
		"""ids_graft_feature_quota: one {feature: n >= 1} dict per stratum ({} = no quota there).
		Absent, or every dict empty, is None: the pre-IDS-89 draw, byte for byte."""
		value = params.get("ids_graft_feature_quota")
		if value is None:
			return None
		if not isinstance(value, (list, tuple)) or len(value) != n or any(not isinstance(d, dict) for d in value):
			raise ValueError(f"ids_graft_feature_quota={value!r}: expected {n} dicts {{feature: bits}} (one per stratum)")
		for d in value:
			for f, k in d.items():
				if not isinstance(f, str) or isinstance(k, bool) or not isinstance(k, int) or k < 1:
					raise ValueError(f"ids_graft_feature_quota entry {f!r}: {k!r}: expected a feature name -> an int >= 1")
		out = tuple(tuple(sorted((f, int(k)) for f, k in d.items())) for d in value)
		return out if any(out) else None

	@staticmethod
	def _required_margin(params: dict) -> float:
		value = params.get("ids_graft_fpr_margin")
		if value is None or float(value) < 0:
			raise ValueError(f"ids_graft_fpr_margin={value!r}: REQUIRED, a float >= 0 (a prereg number)")
		return float(value)

	@staticmethod
	def _source_flow(params: dict) -> Optional[int]:
		value = params.get("ids_graft_source_flow")
		if value is None:
			return None
		if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
			raise ValueError(f"ids_graft_source_flow={value!r}: expected a flow id (a positive int)")
		return value

	# ------------------------------------------------------------------ validation

	def _validate(self, params: dict) -> None:
		self._validate_choices()
		self._validate_schedule(params)
		self._validate_limits(params)
		self._validate_flow(params)

	def _validate_choices(self) -> None:
		for label, value, allowed in (("ids_graft_bit_rule", self.bit_rule, ("rfgain80_v1",)),
				("ids_graft_search", self.search, SEARCHES), ("ids_graft_select", self.select, SELECTS),
				("ids_graft_pool", self.pool, POOLS), ("ids_graft_replace_rule", self.replace_rule, ("random_lastcopy_v1",))):
			if value not in allowed:
				raise ValueError(f"{label}={value!r}: expected one of {allowed}")
		if self.anchor_bits < 0 or (self.anchor_bits == 0 and self.pool != "random"):
			raise ValueError(f"ids_graft_anchor_bits={self.anchor_bits}: must be >= 1 (0 only with ids_graft_pool='random')")

	def _validate_schedule(self, params: dict) -> None:
		if self.search == "grid":
			given = [k for k in COARSE_ONLY if k in params]
			if given:
				raise ValueError(f"{given} apply to ids_graft_search='coarse_fine' only")
			return
		if len(self.refine) != len(self.strata):
			raise ValueError(f"ids_graft_refine is REQUIRED with coarse_fine: {len(self.strata)} bools, one per stratum")
		if self.fine_step < 1 or self.fine_radius < 0:
			raise ValueError(f"ids_graft_fine_step={self.fine_step} / _fine_radius={self.fine_radius}: step >= 1, radius >= 0")
		if self.fine_step_w is not None and self.fine_step_w < 1:
			raise ValueError(f"ids_graft_fine_step_w={self.fine_step_w}: step >= 1")

	def _validate_limits(self, params: dict) -> None:
		widths = {w for ws in self.widths + self.coarse_widths for w in ws}
		lo = self.anchor_bits + 1
		if any(w < lo or w > MAX_GRAFT_WIDTH for w in widths):
			raise ValueError(f"graft widths {sorted(widths)}: each must lie in [{lo}, {MAX_GRAFT_WIDTH}]")
		if any(q < 0 for qq in self.qs for q in qq) or not any(q > 0 for qq in self.qs for q in qq):
			raise ValueError(f"ids_graft_qs={self.qs}: q >= 0, and some q > 0 (else only the baseline exists)")
		max_q = sum(max(qq) for qq in self.qs) + (self.fine_step * self.fine_radius * sum(self.refine))
		max_neurons = int(params.get("max_neurons", 0) or 0)
		if max_neurons and max_q >= max_neurons:
			raise ValueError(f"graft: the largest Σq ({max_q}) must stay below max_neurons ({max_neurons})")
		self._validate_quota()

	def _validate_quota(self) -> None:
		"""Every width a quota stratum can carry holds its anchors plus its full quota."""
		for name, quota, ws, cws in zip(self.strata, self.feature_quota or (), self.widths,
				self.coarse_widths or ((),) * len(self.strata)):
			need = self.anchor_bits + sum(k for _, k in quota)
			if quota and min(ws + cws) < need:
				raise ValueError(f"ids_graft_feature_quota {dict(quota)} on stratum {name}: its narrowest width "
					f"{min(ws + cws)} < {need} (anchor_bits {self.anchor_bits} + the quota)")

	@staticmethod
	def _validate_flow(params: dict) -> None:
		refusals = {
			"ids_receptive_fields='family'": params.get("ids_receptive_fields", "off") == "family",
			"ids_streaming": bool(params.get("ids_streaming", False)),
			"a non-binary classification": params.get("ids_classification", "binary") != "binary",
			"ids_k_folds < 2 (the search needs CV)": int(params.get("ids_k_folds", 5)) < 2,
			"ids_fold_rotation=true (the fold partition must stay fixed)": params.get("ids_fold_rotation") is True,
			"ids_offspring_folds='phase' (the search needs every fold)": params.get("ids_offspring_folds", "all") != "all",
			"ids_encoded_storage != 'memory'": params.get("ids_encoded_storage", "memory") != "memory",
			# IDS-86 review F1: train_fold_rows indexes Rust's UNDERSAMPLED matrix, not dataset.X_train -> pools would leak
			"undersample_majority=true (fold rows would not index dataset.X_train)": bool(params.get("undersample_majority", False)),
		}
		bad = [label for label, hit in refusals.items() if hit]
		if bad:
			raise ValueError(f"the focused graft is refused with {bad}")

	# ------------------------------------------------------------------ derived

	@property
	def w_step(self) -> int:
		"""The fine pass's width step (fine_step unless ids_graft_fine_step_w is given)."""
		return self.fine_step if self.fine_step_w is None else self.fine_step_w

	@property
	def all_widths(self) -> tuple[int, ...]:
		"""Every width a candidate can carry (the ABI guard's input)."""
		fine = {min(max(w + self.w_step * j, min(ws)), max(ws)) for ws in self.coarse_widths for w in ws
			for j in range(-self.fine_radius, self.fine_radius + 1)} if self.search == "coarse_fine" else set()
		return tuple(sorted({w for ws in self.widths + self.coarse_widths for w in ws} | fine))

	def to_dict(self) -> dict:
		"""asdict, without fine_step_w / feature_quota when unset: an IDS-86..88 flow's dict (and so
		its resume partials, which compare it) stays exactly what it was before the keys existed."""
		from dataclasses import asdict
		d = asdict(self)
		for key in ("fine_step_w", "feature_quota"):
			if d[key] is None:
				del d[key]
		return d
