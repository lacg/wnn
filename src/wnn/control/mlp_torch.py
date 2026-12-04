"""CTRL-110: the torch twin of the Rust MLP head's LAYOUT (controller/mlp_head.rs) — ONE definition shared by the
DAgger fitter (mlp_fitter.py) and the PPO actor (ppo_policy.py), so a trained network always exports in the order
the Rust forward reads.

Network: per hidden width h, Linear -> activation (ReLU | ELU) [-> LayerNorm(h, eps 1e-5) when the kind ends in
"+ln"]; then a Linear output layer (zero weights, bias = the decode NEUTRAL: the untrained head is the empty WNN's
hold policy). Export order (head_param_tensors): per Linear (weight row-major, bias), and after a hidden Linear its
LayerNorm (weight = gamma, bias = beta) — nn.Sequential order IS the Rust layout.
"""

from __future__ import annotations

LN_EPS = 1e-5   # mlp_head.rs LN_EPS


def split_kind(kind: str) -> tuple:
	"""("relu" | "elu", layer_norm: bool) of a head kind string ("elu+ln", ...)."""
	k = str(kind)
	return (k[:-3], True) if k.endswith("+ln") else (k, False)


def build_head_mlp(torch, in_dim: int, hidden, out_dim: int, kind: str, neutral: float):
	"""The head network (see the module doc)."""
	nn = torch.nn
	act_name, ln = split_kind(kind)
	act = {"relu": nn.ReLU, "elu": nn.ELU}[act_name]
	layers, w = [], int(in_dim)
	for h in hidden:
		layers += [nn.Linear(w, int(h)), act()]
		if ln:
			layers.append(nn.LayerNorm(int(h), eps=LN_EPS))
		w = int(h)
	out = nn.Linear(w, int(out_dim))
	with torch.no_grad():
		out.weight.zero_()
		out.bias.fill_(float(neutral))
	layers.append(out)
	return nn.Sequential(*layers)


def head_param_tensors(torch, model):
	"""The parameters in the Rust head's flat order."""
	nn = torch.nn
	for m in model:
		if isinstance(m, (nn.Linear, nn.LayerNorm)):
			yield m.weight
			yield m.bias
