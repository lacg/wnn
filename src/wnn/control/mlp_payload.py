"""CTRL-84 (ABI 71): one trained MLP baseline head — the value object that moves between the
PyTorch fitter (mlp_fitter.py), the Rust controller (WnnController.set_mlp_head) and disk.

The head replaces ONLY the WNN's output-layer lookup: it maps the controller's pre-thermometer
feature vector to the per-bank raw decode in [0, 1]; the Rust controller does the rest (CTBR
alphabet, delta law, inner rate loop). Layout of `params` (mlp_head.rs): per layer, the row-major
weights W[out][in] then the biases, input -> hidden... -> output — exactly torch.nn.Linear's
(weight.flatten(), bias) order, so export is a concatenation.

CTRL-110 (controller ABI 84): `activation` is the head's KIND — "relu" | "elu", optionally "+ln" (a
LayerNorm after each hidden activation; its gamma then beta follow that layer's biases in `params`) —
and `obs` the head's observation spec (controller/mlp_obs.rs: "feat" = the WNN feature vector, the
CTRL-84 head; "sf" = SimpleFlight's preview / velocity / rotation + our CTBR interface state; ...).
A payload saved before CTRL-110 loads as obs "feat". Only the ABI-83 kind (relu, <= 2 hidden layers,
obs "feat") has a Metal twin; every other head scores on the CPU (WNN_CONTROLLER_GPU_EVAL=0).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from wnn.io import research_yaml as ry


@dataclass
class MlpPayload:
	in_dim: int
	hidden: tuple
	activation: str
	shift: np.ndarray
	scale: np.ndarray
	params: np.ndarray
	out_dim: int = 4
	meta: dict = field(default_factory=dict)
	obs: str = "feat"

	def __post_init__(self):
		self.hidden = tuple(int(h) for h in self.hidden)
		self.shift = np.ascontiguousarray(self.shift, dtype=np.float32)
		self.scale = np.ascontiguousarray(self.scale, dtype=np.float32)
		self.params = np.ascontiguousarray(self.params, dtype=np.float32).ravel()
		need = param_count(self.in_dim, self.hidden, self.out_dim, layer_norm(self.activation))
		if self.params.size != need or self.shift.size != self.in_dim or self.scale.size != self.in_dim:
			raise ValueError(f"MlpPayload: {self.params.size} params / {self.shift.size} shift / {self.scale.size} scale "
			                 f"do not fit in_dim {self.in_dim} hidden {self.hidden} out_dim {self.out_dim} (need {need} params)")

	def attach(self, controller) -> None:
		"""Install this head on a Rust WnnController (replaces its output-layer lookup)."""
		if self.obs == "feat":
			controller.set_mlp_head(self.in_dim, list(self.hidden), self.activation,
			                        self.shift.tolist(), self.scale.tolist(), self.params.tolist())
		else:
			controller.set_mlp_head(self.in_dim, list(self.hidden), self.activation,
			                        self.shift.tolist(), self.scale.tolist(), self.params.tolist(), obs=self.obs)

	def preview_tail_s(self) -> float:
		"""CTRL-110: the reference-table tail (s) a scorer must build for this head (0 = no preview) —
		asked of Rust (WnnController.mlp_obs_preview_horizon_s), never re-derived here."""
		if self.obs == "feat":
			return 0.0
		from wnn.control._accel import WnnController
		return float(WnnController.mlp_obs_preview_horizon_s(self.obs))

	def rust_tuple(self) -> tuple:
		"""The dagger_train_mlp fit-callback return form."""
		return (list(self.hidden), self.activation, self.shift, self.scale, self.params)

	@classmethod
	def from_rust(cls, in_dim: int, out_dim: int, exported: tuple, meta: dict | None = None, obs: str = "feat") -> "MlpPayload":
		"""From WnnController.mlp_head_export() (+ CTRL-110: the head's obs, WnnController.mlp_head_obs())."""
		hidden, act, shift, scale, params = exported
		return cls(in_dim=in_dim, hidden=tuple(hidden), activation=act, out_dim=out_dim,
		           shift=np.asarray(shift, dtype=np.float32), scale=np.asarray(scale, dtype=np.float32),
		           params=np.asarray(params, dtype=np.float32), meta=dict(meta or {}), obs=obs)

	def shape_key(self) -> tuple:
		return (self.in_dim, self.hidden, self.out_dim, self.activation) + (() if self.obs == "feat" else (self.obs,))

	def cost(self) -> dict:
		"""Per-decision arithmetic and footprint (matches mlp_head.rs MlpHead::cost)."""
		widths = (self.in_dim, *self.hidden, self.out_dim)
		macs = sum(a * b for a, b in zip(widths[:-1], widths[1:]))
		ln = 3 * sum(self.hidden) if layer_norm(self.activation) else 0
		n = int(self.params.size)
		return dict(params=n, macs=macs + self.in_dim + ln, adds=macs + sum(widths[1:]), activations=sum(self.hidden),
		            bytes_fp32=4 * (n + 2 * self.in_dim), bytes_int8=n + 4 * 2 * self.in_dim)

	def save(self, path: str) -> None:
		np.savez(path, in_dim=self.in_dim, hidden=np.array(self.hidden), activation=self.activation,
		         out_dim=self.out_dim, shift=self.shift, scale=self.scale, params=self.params,
		         meta=ry.dumps_line(self.meta), obs=self.obs)

	@classmethod
	def load(cls, path: str) -> "MlpPayload":
		z = np.load(path, allow_pickle=False)
		return cls(in_dim=int(z["in_dim"]), hidden=tuple(int(h) for h in z["hidden"]), activation=str(z["activation"]),
		           out_dim=int(z["out_dim"]), shift=z["shift"], scale=z["scale"], params=z["params"],
		           meta=ry.loads(str(z["meta"])), obs=str(z["obs"]) if "obs" in z.files else "feat")


def with_preview_tail(ec, payload: "MlpPayload"):
	"""CTRL-110: the EpisodeConfig `ec` with its tracking tables carrying `payload`'s preview tail
	(TrackConfig.preview_tail_s). Unchanged when the head reads no preview or `ec` tracks nothing
	(a hold score: no table, the preview is the origin's)."""
	import dataclasses as dc
	tail = payload.preview_tail_s()
	if tail <= 0.0 or getattr(ec, "track", None) is None:
		return ec
	return dc.replace(ec, track=dc.replace(ec.track, preview_tail_s=max(tail, float(ec.track.preview_tail_s))))


def layer_norm(kind: str) -> bool:
	"""CTRL-110: does the head kind carry a LayerNorm after each hidden activation ("<act>+ln")?"""
	return str(kind).endswith("+ln")


def param_count(in_dim: int, hidden, out_dim: int, ln: bool = False) -> int:
	"""Weights + biases (+ CTRL-110: gamma and beta per hidden unit with LayerNorm) — mlp_head.rs param_count_ln."""
	widths = (in_dim, *hidden, out_dim)
	return sum(a * b + b for a, b in zip(widths[:-1], widths[1:])) + (2 * sum(hidden) if ln else 0)
