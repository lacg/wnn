"""CTRL-168: one trained DWC, frozen for deployment — the value object between the torch trainer, disk and (once the
Rust head exists) the controller. Pure lookup: per input d, z_d = clamp((x_d - mean_d) / sqrt(var_d + 1e-8), -clip, clip),
B thermometer bits [z_d > t_b]; per layer and LUT j, addr = sum_l bit(wiring[j, l]) << l, out = (table[j] >> addr) & 1;
per output a, pop_a = popcount of its contiguous group of g = sizes[-1] / out_dim bits, action_a = action_table[a, pop_a]
(the head's affine y = alpha (clamp(pop / g, 1e-6, 1 - 1e-6) - 1/2) + beta and the squash clamp01 | tanh01, tabulated
over pop = 0..g at export: no float arithmetic after the thresholds). The reference forward is dwc_lookup.lookup_forward.

Disk: one .npz (arrays) whose `meta` entry is a one-line YAML string (the MlpPayload convention; no JSON).
attach(): installs it on a Rust WnnController (controller ABI 108: set_dwc_head, the DWC network in the MLP head slot,
controller/dwc_head.rs), so the CPU scorers, dagger_train_mlp and the PPO env fly it exactly as an MLP head. The wire
tuple (rust_tuple / from_rust) is controller/dwc_pyapi.rs's: ("dwc", bits, n, sizes, mean, var, clip, thresholds,
wiring, tables, action_table)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from wnn.io import research_yaml as ry


@dataclass
class DwcPayload:
	in_dim: int
	out_dim: int
	bits: int
	n: int
	sizes: tuple
	obs_mean: np.ndarray
	obs_var: np.ndarray
	clip: float
	thresholds: np.ndarray
	wiring: list
	tables: list
	action_table: np.ndarray
	squash: str
	obs: str = "feat"
	meta: dict = field(default_factory=dict)

	def __post_init__(self):
		self.sizes = tuple(int(s) for s in self.sizes)
		self.obs_mean = np.ascontiguousarray(self.obs_mean, dtype=np.float32)
		self.obs_var = np.ascontiguousarray(self.obs_var, dtype=np.float32)
		self.thresholds = np.ascontiguousarray(self.thresholds, dtype=np.float32)
		self.wiring = [np.ascontiguousarray(w, dtype=np.int32) for w in self.wiring]
		self.tables = [np.ascontiguousarray(t, dtype=np.uint64) for t in self.tables]
		self.action_table = np.ascontiguousarray(self.action_table, dtype=np.float32)
		self._check()

	def _check(self) -> None:
		widths = (self.in_dim * self.bits,) + self.sizes
		bad = [self.obs_mean.size != self.in_dim, self.obs_var.size != self.in_dim, self.thresholds.size != self.bits,
		       len(self.wiring) != len(self.sizes), len(self.tables) != len(self.sizes), self.sizes[-1] % self.out_dim != 0,
		       self.action_table.shape != (self.out_dim, self.sizes[-1] // self.out_dim + 1)]
		for i, (w, t) in enumerate(zip(self.wiring, self.tables)):
			bad += [w.shape != (self.sizes[i], self.n), t.size != self.sizes[i], int(w.min()) < 0, int(w.max()) >= widths[i]]
		if any(bad):
			raise ValueError(f"DwcPayload: inconsistent arrays for in_dim {self.in_dim} bits {self.bits} sizes {self.sizes} n {self.n}")

	def shape_key(self) -> tuple:
		return ("dwc", self.in_dim, self.bits, self.sizes, self.n, self.out_dim, self.squash, self.obs)

	def preview_tail_s(self) -> float:
		return 0.0   # obs "feat" only (equal information to the WNN): no reference preview

	def rust_tuple(self) -> tuple:
		"""The wire tuple (WnnController.set_dwc_head; the dagger_train_mlp fit-callback return form)."""
		return ("dwc", int(self.bits), int(self.n), list(self.sizes), self.obs_mean.tolist(), self.obs_var.tolist(), float(self.clip),
		        self.thresholds.tolist(), [w.ravel().tolist() for w in self.wiring], [t.tolist() for t in self.tables],
		        self.action_table.ravel().tolist())

	def attach(self, controller) -> None:
		"""Install this head on a Rust WnnController (replaces its output-layer lookup; CPU scorer only)."""
		controller.set_dwc_head(self.rust_tuple(), obs=self.obs)

	@classmethod
	def from_rust(cls, out_dim: int, exported: tuple, obs: str, meta: dict | None = None) -> "DwcPayload":
		"""From WnnController.dwc_head_export() (the kept-head check of the DAgger trainer)."""
		tag, bits, n, sizes, mean, var, clip, thr, wiring, tables, table = exported
		if tag != "dwc":
			raise ValueError(f"DwcPayload.from_rust: tag {tag!r}")
		g = sizes[-1] // out_dim
		return cls(in_dim=len(mean), out_dim=out_dim, bits=bits, n=n, sizes=tuple(sizes), obs_mean=mean, obs_var=var, clip=clip,
		           thresholds=thr, wiring=[np.asarray(w, dtype=np.int32).reshape(s, n) for w, s in zip(wiring, sizes)],
		           tables=[np.asarray(t, dtype=np.uint64) for t in tables],
		           action_table=np.asarray(table, dtype=np.float32).reshape(out_dim, g + 1), squash="clamp01", obs=obs, meta=dict(meta or {}))

	def same_head(self, o: "DwcPayload") -> bool:
		"""Bit-identical deployed circuit (the squash is baked into the action table)."""
		arrays = lambda p: [p.obs_mean, p.obs_var, p.thresholds, p.action_table, *p.wiring, *p.tables]
		return (self.shape_key()[:6] == o.shape_key()[:6] and self.clip == o.clip
		        and all(a.shape == b.shape and a.tobytes() == b.tobytes() for a, b in zip(arrays(self), arrays(o))))

	def cost(self) -> dict:
		"""Per-decision work and footprint of the deployed circuit."""
		widths = (self.in_dim * self.bits,) + self.sizes
		idx_bits = sum(s * self.n * int(np.ceil(np.log2(w))) for s, w in zip(self.sizes, widths[:-1]))
		return dict(compares=self.in_dim * self.bits, luts=int(sum(self.sizes)), popcounts=self.out_dim,
		            table_bytes=int(sum(self.sizes)) * (1 << self.n) // 8, wiring_bytes=idx_bits // 8,
		            threshold_bytes=4 * self.in_dim * (self.bits + 2), action_table_bytes=4 * int(self.action_table.size))

	def save(self, path: str) -> None:
		arrays = {f"wiring{i}": w for i, w in enumerate(self.wiring)} | {f"tables{i}": t for i, t in enumerate(self.tables)}
		np.savez(path, in_dim=self.in_dim, out_dim=self.out_dim, bits=self.bits, n=self.n, sizes=np.array(self.sizes),
		         obs_mean=self.obs_mean, obs_var=self.obs_var, clip=self.clip, thresholds=self.thresholds,
		         action_table=self.action_table, squash=self.squash, obs=self.obs, meta=ry.dumps_line(self.meta), **arrays)

	@classmethod
	def load(cls, path: str) -> "DwcPayload":
		z = np.load(path, allow_pickle=False)
		L = len(z["sizes"])
		return cls(in_dim=int(z["in_dim"]), out_dim=int(z["out_dim"]), bits=int(z["bits"]), n=int(z["n"]),
		           sizes=tuple(int(s) for s in z["sizes"]), obs_mean=z["obs_mean"], obs_var=z["obs_var"], clip=float(z["clip"]),
		           thresholds=z["thresholds"], wiring=[z[f"wiring{i}"] for i in range(L)], tables=[z[f"tables{i}"] for i in range(L)],
		           action_table=z["action_table"], squash=str(z["squash"]), obs=str(z["obs"]), meta=ry.loads(str(z["meta"])))
