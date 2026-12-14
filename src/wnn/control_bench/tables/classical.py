"""CTRL-148 (Luiz 13/12 07:00 EST, "we just need one, the new one"): which cache a classical row (MPCOF TUNED / B88,
est-fed, PID, LQI) shows — its pi altitude-integral re-score ('<k>+ai-pi') under the plain label when it exists, else the
no-integral cache marked NO_ALTI (never silently)."""
from wnn.control_bench.tables.constants import ALTI, NO_ALTI


def classical(by_k: dict, k: str) -> tuple:
	"""(cache or None, label suffix) of one classical row."""
	if by_k.get(k + ALTI) is not None:
		return by_k[k + ALTI], ""
	return by_k.get(k), ("" if by_k.get(k) is None else NO_ALTI)
