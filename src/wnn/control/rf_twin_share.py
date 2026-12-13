"""RfTwinShare — CTRL-150 (--rf-twin-share, controller ABI 96; docs/ctrl150_twin_share_prereg.md, 13/12/2026).

WHY (docs/ctrl_hold_attitude_gap_twtm.md, cause 2): the CTRL-132 outer twins grew each attitude bank's family from 9 to
13 allowed rows, so an output neuron's ~20 in-family address bits spread over 130 bits instead of 90: on the flown TWTM
winners a roll / pitch neuron holds ~7 of its 24 bits on twin rows and ~3.1 on the inner damping rows (gyro, att err),
against ~4.4 before OT — while in hover the roll / pitch twins are CONSTANT on 100 % of samples (pure dilution).

THE SHARE: per axis bank b, only the first ceil(F_b x n_bank) output neurons (by rank) may wire an outer-twin row; for the
rest every twin row is an excluded feature (receptive_fields.rs TwinShare: never in family, never as a cross bit). Same
rows, bits, neurons and widths as the parent: cells and the FPGA/MCU size are unchanged. A permission, not a quota.

SPEC: 'F' (every bank) or 'BANK=F[,BANK=F ...]' over T, R, P, Y (an unnamed bank keeps F = 1). Banks are the CTBR order
of feature_layout.BANK_FAMILIES (T, roll, pitch, yaw). 'R=0.5,P=0.5' = the attitude banks at one half, T and Y untouched.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

BANKS: tuple[str, ...] = ("T", "R", "P", "Y")   # = feature_layout.BANK_FAMILIES order (CTBR [T, p, q, r])


@dataclass(frozen=True)
class RfTwinShare:
	"""F_b per bank, in BANKS order; every F_b in [0, 1]."""
	share: tuple[float, ...]

	def __post_init__(self):
		if len(self.share) != len(BANKS):
			raise ValueError(f"--rf-twin-share: {len(self.share)} bank shares for {len(BANKS)} banks {BANKS}")
		bad = [f for f in self.share if not (math.isfinite(f) and 0.0 <= f <= 1.0)]
		if bad:
			raise ValueError(f"--rf-twin-share: F must be in [0, 1] (got {bad[0]:g})")

	@classmethod
	def parse(cls, spec: str) -> "RfTwinShare":
		"""'0.5' -> every bank 0.5; 'R=0.5,P=0.5' -> (1, 0.5, 0.5, 1)."""
		text = str(spec).strip()
		if "=" not in text:
			return cls(share=(cls._number(text, text),) * len(BANKS))
		share = dict.fromkeys(BANKS, 1.0)
		for part in text.split(","):
			bank, _, value = part.strip().partition("=")
			bank = bank.strip().upper()
			if bank not in share:
				raise ValueError(f"--rf-twin-share: unknown bank {bank!r} in {spec!r} — one of {BANKS}")
			share[bank] = cls._number(value, spec)
		return cls(share=tuple(share[b] for b in BANKS))

	@staticmethod
	def _number(text: str, spec: str) -> float:
		try:
			return float(text)
		except ValueError:
			raise ValueError(f"--rf-twin-share: bad number in {spec!r} (expected F or BANK=F,...)") from None

	@property
	def active(self) -> bool:
		return any(f < 1.0 for f in self.share)

	def token(self) -> str:
		"""Provenance: 'T1R0.5P0.5Y1'."""
		return "".join(f"{b}{f:g}" for b, f in zip(BANKS, self.share))

	def open_neurons(self, bank_size: int) -> tuple[int, ...]:
		"""Twin-open neurons per bank at this bank size (= receptive_fields.rs twin_open_neurons)."""
		return tuple(min(bank_size, max(0, math.ceil(f * bank_size - 1e-9))) for f in self.share)


def rf_twin_share_from_args(args) -> "RfTwinShare | None":
	"""The run's share, or None when the flag is off (unset, or every bank at 1)."""
	spec = getattr(args, "rf_twin_share", None)
	if spec is None:
		return None
	share = RfTwinShare.parse(spec)
	return share if share.active else None


def rf_twin_share_tuple(args) -> tuple:
	"""ControllerSpec.rf_twin_share: F_b per bank, or () when off."""
	share = rf_twin_share_from_args(args)
	return share.share if share is not None else ()


__all__ = ["BANKS", "RfTwinShare", "rf_twin_share_from_args", "rf_twin_share_tuple"]
