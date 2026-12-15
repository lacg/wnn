"""CtbrAbsoluteBanks — CTRL-155 A1 (--ctbr-absolute-banks, controller ABI 101): the CTBR banks that decode ABSOLUTELY
while the others keep the delta law (docs/ctrl155_label_decode_gain_prereg.md).

WHY (Plane CTRL-154 P2/P3/P5, 14/12/2026): the trainer labels every CTBR bank with the teacher's ABSOLUTE setpoint
(output_target_at -> output_decode_target, dagger_label_delta off), but under --ctbr-delta-law the student EXECUTES that
label as a per-step increment on delta_max * range with leak 0.7: sp_k = 0.7 sp_(k-1) + 0.6 L, a DC gain
delta_max / (1 - leak) = 2 on the label. In the hold the students command 1.4-2.3x the label (thrust 2.9-3.7x) on a
teacher loop with a gain margin of about 1.2 at 2.5 Hz: the limit cycle. Absolute decode on the named banks removes
the gain (and the 28 ms accumulator pole) there; the yaw bank keeps its own adopted delta law (CTRL-48 Y, 0.5 / 0.7).

SPEC: comma list of bank letters, T (collective), R (roll rate p), P (pitch rate q), Y (yaw rate r); e.g. 'T,R,P'.
Rust: CtbrSpec.absolute_banks = the bitmask (bit 0 T, 1 p, 2 q, 3 r); the dict key is present only when non-empty, so
every ABI-100 spec dict, provenance token and checkpoint is unchanged with the flag off. Needs --ctbr-delta-law (on the
absolute law every bank already decodes absolutely; Rust refuses the no-op too).
"""

from __future__ import annotations

from dataclasses import dataclass

# bank letter -> CtbrSpec bank index (T, p, q, r)
BANK_BITS: dict[str, int] = {"T": 0, "R": 1, "P": 2, "Y": 3}


@dataclass(frozen=True)
class CtbrAbsoluteBanks:
	"""The absolute-decode bank set as a CtbrSpec bitmask (0 = none)."""
	mask: int

	def __post_init__(self):
		if not 0 <= int(self.mask) <= 0b1111:
			raise ValueError(f"ctbr absolute banks: mask {self.mask} is not a subset of T|R|P|Y")

	@classmethod
	def parse(cls, spec: str) -> "CtbrAbsoluteBanks":
		"""'T,R,P' -> CtbrAbsoluteBanks(0b0111)."""
		letters = [p.strip().upper() for p in str(spec).split(",") if p.strip()]
		if not letters:
			raise ValueError("--ctbr-absolute-banks: no bank given (e.g. 'T,R,P')")
		bad = [b for b in letters if b not in BANK_BITS]
		if bad:
			raise ValueError(f"--ctbr-absolute-banks: unknown bank(s) {bad} — one of {list(BANK_BITS)}")
		if len(set(letters)) != len(letters):
			raise ValueError(f"--ctbr-absolute-banks: a bank is given twice ({letters})")
		mask = 0
		for b in letters:
			mask |= 1 << BANK_BITS[b]
		return cls(mask=mask)

	def letters(self) -> str:
		"""The canonical spelling, bank order: 0b0111 -> 'T,R,P'."""
		return ",".join(b for b, i in BANK_BITS.items() if self.mask >> i & 1)

	@classmethod
	def from_args(cls, args) -> "CtbrAbsoluteBanks":
		"""The run's set (mask 0 when the flag is unset); refuses the flag without the CTBR delta law."""
		spec = getattr(args, "ctbr_absolute_banks", None)
		if spec is None:
			return cls(mask=0)
		if getattr(args, "output_mode", "pwm") != "ctbr" or not getattr(args, "ctbr_delta_law", False):
			raise SystemExit("--ctbr-absolute-banks needs --output-mode ctbr with --ctbr-delta-law (on the absolute "
			                 "law every bank already decodes absolutely).")
		return cls.parse(spec)
