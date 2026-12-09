"""FsnSettings — the typed WNN-11 feature-specialisation knobs of a controller run.

docs/wnn11_feature_specialised_neurons_design.md (sections 3, 5, 8). One frozen dataclass
carried on ControllerSpec (so every spec copy, stage and checkpoint has all of it or none of
it, like `ctbr`); the domain tables it names (quanta file, correlation table) are resolved per
run by feature_quanta.py and turned into the Rust per-bank handles by fsn_runtime.py.

None (the default) = off: no Rust FSN call, no RNG draw, no pad — bit-identical to ABI 86.

CLI (phased_ga / controller_grid_search, shared by `add_fsn_args`):
  --feature-specialisation off|on  master switch
  --fs-min-bits N                  width FLOOR of an output suffix (default: the run's --grid-bits)
  --fs-max-bits 32                 width CAP (the MCU ships uint32 keys: <= 32)
  --fs-specialist-fraction 0.7     P(specialist) of a FRESH neuron (sampled, reported, never enforced)
  --fs-corr-floor 0.3              a specialist grows only by units with C >= floor (else best available)
  --fs-level-spread stratified|random
  --fs-spill best_available        what a specialist does when no unit clears the floor
  --fs-quanta <json>               per-bank units / quanta / level rules (feature_quanta.py)
  --fs-corr <json>                 the unit correlation table (absent = all zero: weight prior only)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

LEVEL_SPREADS = ("stratified", "random")
# The spill policy of P1 (a specialist with no unit above the floor takes the best-correlated
# available unit, ties by weight). The wnn11-p1b branch adds further policies; the merge extends
# this tuple and the Rust spec together.
SPILL_POLICIES = ("best_available",)
# The MCU exporter ships uint32 keys and builds the address in a uint32.
MCU_MAX_BITS = 32


@dataclass(frozen=True)
class FsnSettings:
	"""The flown FSN knobs (all typed; file paths are resolved by feature_quanta.py)."""
	min_bits: int
	max_bits: int = MCU_MAX_BITS
	specialist_fraction: float = 0.7
	corr_floor: float = 0.3
	level_spread: str = "stratified"
	spill: str = "best_available"
	quanta_file: str = ""
	corr_file: str = ""

	def __post_init__(self):
		if not 1 <= self.min_bits <= self.max_bits <= MCU_MAX_BITS:
			raise ValueError(f"feature specialisation: need 1 <= --fs-min-bits {self.min_bits} <= "
			                 f"--fs-max-bits {self.max_bits} <= {MCU_MAX_BITS} (uint32 MCU keys)")
		for name, v in (("specialist fraction", self.specialist_fraction), ("corr floor", self.corr_floor)):
			if not 0.0 <= v <= 1.0:
				raise ValueError(f"feature specialisation: {name} {v} outside [0, 1]")
		if self.level_spread not in LEVEL_SPREADS:
			raise ValueError(f"feature specialisation: level spread {self.level_spread!r} not in {LEVEL_SPREADS}")
		if self.spill not in SPILL_POLICIES:
			raise ValueError(f"feature specialisation: spill {self.spill!r} not in {SPILL_POLICIES}")
		if not self.quanta_file:
			raise ValueError("feature specialisation: --fs-quanta <json> is required (the per-bank unit table)")

	def summary(self) -> str:
		"""The one greppable startup line naming what an FSN run flies."""
		return (f"[fsn] on: width {self.min_bits}..{self.max_bits}, specialists {self.specialist_fraction}, "
		        f"floor {self.corr_floor}, {self.level_spread}, spill {self.spill}, "
		        f"quanta {self.quanta_file}, corr {self.corr_file or 'none (weight prior)'}")


def add_fsn_args(ap: argparse.ArgumentParser) -> None:
	"""The --feature-specialisation / --fs-* flags (one definition for every entry point)."""
	ap.add_argument("--feature-specialisation", choices=["off", "on"], default="off",
	                help="WNN-11 feature-specialised output neurons: whole per-feature quanta, "
	                     "correlation-grown specialists, variable per-neuron width in "
	                     "[--fs-min-bits, --fs-max-bits]. off = bit-identical (no draw, no pad).")
	ap.add_argument("--fs-min-bits", type=int, default=None,
	                help="WNN-11: output suffix width FLOOR (default: the run's --grid-bits).")
	ap.add_argument("--fs-max-bits", type=int, default=MCU_MAX_BITS,
	                help=f"WNN-11: output suffix width CAP (<= {MCU_MAX_BITS}: uint32 MCU keys).")
	ap.add_argument("--fs-specialist-fraction", type=float, default=0.7,
	                help="WNN-11: probability a FRESH neuron is a specialist (sampled, reported).")
	ap.add_argument("--fs-corr-floor", type=float, default=0.3,
	                help="WNN-11: a specialist grows only by units with correlation >= floor.")
	ap.add_argument("--fs-level-spread", choices=list(LEVEL_SPREADS), default="stratified",
	                help="WNN-11: which thermometer levels a quantum takes.")
	ap.add_argument("--fs-spill", choices=list(SPILL_POLICIES), default="best_available",
	                help="WNN-11: a specialist with no unit above the floor takes the best available.")
	ap.add_argument("--fs-quanta", default="",
	                help="WNN-11: per-bank unit/quanta JSON (wnn/control/feature_quanta.py format).")
	ap.add_argument("--fs-corr", default="",
	                help="WNN-11: unit correlation JSON {units: [...], C: [[...]]} (absent = zeros).")


def fsn_settings_from_args(args: argparse.Namespace, grid_bits: int) -> "FsnSettings | None":
	"""None when off; refuses --fs-* flags given without --feature-specialisation on."""
	if getattr(args, "feature_specialisation", "off") != "on":
		if getattr(args, "fs_quanta", "") or getattr(args, "fs_corr", "") or getattr(args, "fs_min_bits", None) is not None:
			raise SystemExit("--fs-* flags have no effect without --feature-specialisation on")
		return None
	min_bits = args.fs_min_bits if args.fs_min_bits is not None else int(grid_bits)
	try:
		return FsnSettings(
			min_bits=int(min_bits), max_bits=int(args.fs_max_bits),
			specialist_fraction=float(args.fs_specialist_fraction), corr_floor=float(args.fs_corr_floor),
			level_spread=args.fs_level_spread, spill=args.fs_spill,
			quanta_file=args.fs_quanta, corr_file=args.fs_corr)
	except ValueError as e:
		raise SystemExit(str(e)) from None


__all__ = ["FsnSettings", "add_fsn_args", "fsn_settings_from_args", "LEVEL_SPREADS", "SPILL_POLICIES", "MCU_MAX_BITS"]
