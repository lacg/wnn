"""FsnRuntime — one run's WNN-11 feature specialisation, ready for the GA operators.

Built once per stage config from FsnSettings + the run's geometry (feature_quanta.py), it owns
one Rust `FsnBank` per output bank (ram_controller, ABI 87) and applies the operators to the
OUTPUT suffixes of a RecurrentArchGenome, bank by bank (bank b = neurons [b*L, (b+1)*L), the
receptive-field partition). With RF on, a bank's home units are its axis family and the cross
budget is floor(rf_cross x min_bits) bits; the standalone RF projection is then NOT run on the
output layer (FSN enforces both constraints in one pass). Every call draws its seed from the
caller's numpy stream once (the RF pattern); the draws themselves are Rust counter draws at
(seed, 0, 0, 0, base + neuron), so a neuron's draws are order-free.

Pickling rebuilds from the inputs (the Rust handles are not picklable).
"""

from __future__ import annotations

import numpy as np

from wnn.control import _accel as ra
from wnn.control.feature_quanta import BankTable, Geometry, build_tables, cross_budget_bits
from wnn.control.fsn_settings import FsnSettings


class FsnRuntime:
	"""Per-bank FSN handles + the bank layout of the output layer."""

	def __init__(self, settings: FsnSettings, geo: Geometry, excluded: frozenset,
	             bank_masks: "tuple | None", rf_cross: float, num_banks: int):
		self.settings = settings
		self._inputs = (settings, geo, excluded, bank_masks, rf_cross, num_banks)
		tables = build_tables(settings.quanta_file, settings.correlation, geo, set(excluded), bank_masks, num_banks)
		self.banks = [self._bank(t, geo.input_bits) for t in tables]
		self.home = [t.home_units for t in tables]
		self.cross_budget = cross_budget_bits(rf_cross, settings.min_bits) if bank_masks is not None else 0
		self.num_banks = num_banks

	def __reduce__(self):
		return (FsnRuntime, self._inputs)

	def _bank(self, t: BankTable, input_bits: int):
		s = self.settings
		return ra.FsnBank(
			t.unit_bits, input_bits, t.quantum, t.weight, t.corr, s.min_bits, s.max_bits, s.specialist_fraction,
			s.corr_floor, s.level_spread, s.spill, t.level_masks, t.mirror_centres, t.co_groups)

	@property
	def stride(self) -> int:
		"""The output SUFFIX stride: every row is padded to this many suffix slots."""
		return self.settings.max_bits

	def _per_bank(self, sampled: list[list[int]]) -> int:
		if len(sampled) % self.num_banks:
			raise ValueError(f"fsn: {len(sampled)} output neurons are not {self.num_banks} equal banks")
		return len(sampled) // self.num_banks

	def _apply(self, sampled: list[list[int]], call) -> list[int]:
		"""Run `call(bank, flat, offsets, base, home)` per bank; write back; changed neurons."""
		per = self._per_bank(sampled)
		changed: list[int] = []
		for b, bank in enumerate(self.banks):
			chunk = sampled[b * per:(b + 1) * per]
			flat, offsets = _flatten(chunk)
			out, out_off, ch = call(bank, flat, offsets, b * per, self.home[b])
			for n in ch:
				j = int(n) - b * per
				sampled[int(n)] = [int(x) for x in out[out_off[j]:out_off[j + 1]]]
			changed.extend(int(n) for n in ch)
		return changed

	def project(self, sampled: list[list[int]], rng: np.random.Generator) -> list[int]:
		"""THE repair (init: empty suffixes become fresh neurons), in place; changed neurons."""
		if not sampled:
			return []
		seed = int(rng.integers(0, 1 << 63))
		return self._apply(sampled, lambda bank, flat, off, base, home: ra.arch_fsn_project(
			bank, flat, off, base, home, self.cross_budget, seed, 0, 0, 0))

	def mutate(self, sampled: list[list[int]], kind: str, rate: float, rng: np.random.Generator) -> list[int]:
		"""Quanta-aware mutation ("connections" | "bits"), in place, NOT re-projected (the caller
		ends the operator in `project`); changed neurons."""
		if not sampled:
			return []
		seed = int(rng.integers(0, 1 << 63))
		return self._apply(sampled, lambda bank, flat, off, base, home: ra.arch_fsn_mutate(
			bank, flat, off, base, home, self.cross_budget, kind, float(rate), seed, 0, 0, 0))

	def stats(self, sampled: list[list[int]]) -> dict:
		"""Telemetry: realised specialist share (bank mean), width mean/min/max, log2-reachable mean/max."""
		per = self._per_bank(sampled)
		shares, reach = [], []
		for b, bank in enumerate(self.banks):
			flat, offsets = _flatten(sampled[b * per:(b + 1) * per])
			share, r = ra.arch_fsn_stats(bank, flat, offsets)
			shares.append(share)
			reach.extend(r)
		widths = [len(s) for s in sampled]
		return dict(specialist_share=float(np.mean(shares)) if shares else 0.0,
		            width_mean=float(np.mean(widths)) if widths else 0.0, width_min=min(widths, default=0),
		            width_max=max(widths, default=0),
		            reach_mean=float(np.mean(reach)) if reach else 0.0, reach_max=float(max(reach, default=0.0)))

	def stats_line(self, label: str, sampled: list[list[int]]) -> str:
		"""The one greppable per-stage telemetry line ([fsn] <label>: ...)."""
		s = self.stats(sampled)
		return (f"[fsn] {label}: specialists {s['specialist_share']:.3f}  width mean {s['width_mean']:.2f} "
		        f"min {s['width_min']} max {s['width_max']}  reachable bits mean {s['reach_mean']:.2f} "
		        f"max {s['reach_max']:.2f}  (spill {self.settings.spill})")


def _flatten(sampled: list[list[int]]) -> tuple[list[int], list[int]]:
	flat: list[int] = []
	offsets = [0]
	for s in sampled:
		flat.extend(int(b) for b in s)
		offsets.append(len(flat))
	return flat, offsets


__all__ = ["FsnRuntime"]
