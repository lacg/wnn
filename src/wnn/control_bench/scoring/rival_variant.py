"""A rival re-score's variant (CTRL-148 altitude integral, CTRL-152 stiff-teacher loop and retuned knobs): what the
row flies differently from the published row, its cache / fixture suffix and its `rowb long` / long_score options. The
row-B probe flies all three; the classical rivals (mpcofA / pid / lqi, long_score / track) fly ai + tpo (CTRL-153). The default
variant is the published row: no suffix, no fixture line, the fixture of before.
"""
import dataclasses as dc


@dc.dataclass(frozen=True)
class RivalVariant:
	ai: str = "off"            # CTRL-148: the L3 altitude-integrator mode every row flies (off | pi | pole3)
	tpo: float | None = None   # CTRL-152: the position-loop omega_n the rows FLY (their G5 reference stays the read's)
	knobs: tuple | None = None  # CTRL-152 F2: row B88's (T_d, q_att, q_rate, l); None = the CTRL-88 TUNED constants

	def tag(self) -> str:
		"""'+ai-<mode>' '+tpo-<w>' '+k-<td>-<qa>-<qr>-<l>' in that order; '' for the published row."""
		out = "" if self.ai == "off" else f"+ai-{self.ai}"
		out += "" if self.tpo is None else f"+tpo-{float(self.tpo):g}"
		return out + ("" if self.knobs is None else "+k-" + "-".join(f"{float(x):g}" for x in self.knobs))

	def is_published(self) -> bool:
		return self == RivalVariant()

	def classical_ok(self) -> bool:
		"""The classical scorer (score_classical_baseline, long_score / track) binds the CTRL-148 altitude integral
		(EpisodeConfig.alt_integral) and the CTRL-152 flown omega (teacher_pos_omega, ABI >= 97) for every rival (mpcofA /
		pid / lqi); the F2 knobs are row B88's MPC knobs and have NO binding there (CTRL-153)."""
		return self.knobs is None

	def require_classical(self, k: str) -> None:
		"""Exit (never silently drop the knobs) when rival k would fly this variant through the classical scorer."""
		if not self.classical_ok():
			raise SystemExit(f"{k} {self.tag()}: --rival-knobs is row B88's MPC retune (mpcofBt / the mpcofB probe); the "
			                 f"classical scorer has no knob binding for mpcofA / pid / lqi")

	def long_score_argv(self) -> list:
		"""The long_score options that rebuild a classical_ok variant ([] for the published row)."""
		assert self.classical_ok(), f"long_score has no --rival-knobs binding ({self.tag()})"
		out = [] if self.ai == "off" else ["--alt-integral", self.ai]
		return out + ([] if self.tpo is None else ["--rival-teacher-omega", f"{float(self.tpo):g}"])

	def edit(self, ec):
		"""The scored config this variant flies (after stress_cells.apply)."""
		from wnn.control_bench.scoring import stress_cells as C
		if self.ai != "off":
			ec = dc.replace(ec, alt_integral=self.ai)
		if self.tpo is not None:
			ec = C.read_err_ref(dc.replace(ec, teacher_pos_omega=float(self.tpo)))   # the own-law read follows the loop
		return ec

	def fixture_lines(self) -> list:
		"""Extra fixture lines (the probe's `tuned_knobs` key); the ec-carried keys ride unit_fields."""
		from wnn.control_bench.scoring import indi_fixture as F
		return [] if self.knobs is None else [F.line("tuned_knobs", [float(x) for x in self.knobs])]

	def argv(self) -> list:
		"""The `rowb long` options that rebuild this variant."""
		out = [] if self.ai == "off" else ["--alt-integral", self.ai]
		out += [] if self.tpo is None else ["--rival-teacher-omega", f"{float(self.tpo):g}"]
		return out + ([] if self.knobs is None else ["--rival-knobs", ":".join(f"{float(x):g}" for x in self.knobs)])

	@staticmethod
	def add_options(ap) -> None:
		ap.add_argument("--alt-integral", choices=("off", "pi", "pole3"), default="off",
		                help="CTRL-148: the rival flies the L3 altitude integrator ('+ai-<mode>'; every row-B row, and "
		                     "mpcofA / pid / lqi via long_score / track)")
		ap.add_argument("--rival-teacher-omega", type=float, default=None, metavar="W",
		                help="CTRL-152: the rows fly the position loop at omega_n = W; the G5 reference stays the read's "
		                     "('+tpo-<W>'; every row-B row, and mpcofA / pid / lqi via long_score / track (CTRL-153); "
		                     "controller ABI >= 97)")
		ap.add_argument("--rival-knobs", default=None, metavar="TD:QA:QR:L",
		                help="CTRL-152 F2: row B88 flies these knobs (a VAL retune) instead of the CTRL-88 TUNED ones "
		                     "('+k-...'; mpcofBt only: mpcofB / mpcofA / pid / lqi have no knob binding and refuse; "
		                     "controller ABI >= 97)")

	@staticmethod
	def from_options(o) -> "RivalVariant":
		k = None if o.rival_knobs is None else tuple(float(x) for x in o.rival_knobs.split(":"))
		if k is not None and len(k) != 4:
			raise SystemExit(f"--rival-knobs {o.rival_knobs!r}: expected TD:QA:QR:L")
		return RivalVariant(ai=o.alt_integral, tpo=o.rival_teacher_omega, knobs=k)
