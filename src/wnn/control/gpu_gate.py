"""CTRL-110 Step 2: the OPPORTUNISTIC GPU gate (Luiz 04/12: "no request for a minimum number of gpu processors";
the IDS worker has absolute priority).

macOS exposes the GPU's live utilisation on the IOAccelerator registry entry ("Device Utilization %"). A light runner
asks before each unit of GPU work: at or below `max_util` percent the GPU is idle enough to borrow (MPS); above it —
the IDS worker's kernels are running — the work runs on the CPU. No reservation, no blocking: a busy GPU only ever
means "use the CPU this time". Any failure to read the registry counts as BUSY (never borrow blind).
"""

from __future__ import annotations

import re
import subprocess

_UTIL = re.compile(r'"Device Utilization %"=(\d+)')


def gpu_utilization() -> float | None:
	"""The GPU's current utilisation (percent), or None when it cannot be read."""
	try:
		out = subprocess.run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], capture_output=True,
		                     text=True, timeout=5).stdout
	except (OSError, subprocess.SubprocessError):
		return None
	vals = [float(m) for m in _UTIL.findall(out)]
	return max(vals) if vals else None


def pick_device(torch, want: str, max_util: float) -> tuple:
	"""(device, reason). want = "cpu" | "mps" (forced) | "auto" (MPS only while the GPU is at <= max_util %)."""
	if want == "cpu":
		return torch.device("cpu"), "forced cpu"
	mps_ok = bool(torch.backends.mps.is_available())
	if want == "mps":
		if not mps_ok:
			raise RuntimeError("pick_device: --device mps but MPS is not available")
		return torch.device("mps"), "forced mps"
	if want != "auto":
		raise ValueError(f"pick_device: device {want!r}: need cpu | mps | auto")
	if not mps_ok:
		return torch.device("cpu"), "auto: no MPS"
	u = gpu_utilization()
	if u is None:
		return torch.device("cpu"), "auto: GPU utilisation unreadable -> cpu"
	if u <= max_util:
		return torch.device("mps"), f"auto: GPU {u:.0f}% <= {max_util:g}% -> mps"
	return torch.device("cpu"), f"auto: GPU {u:.0f}% > {max_util:g}% (IDS busy) -> cpu"
