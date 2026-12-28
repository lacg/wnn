"""CTRL-204: a fair rival on the standard scorers. Its row is the PID row's call (teacher 0, motor level, estimator-fed) plus the recipe's options, added
to the call before the scorers' captures record it, so a re-issued call flies the same controller."""
import contextlib

from wnn.control_bench.fair.frozen import FROZEN


def fair_kwargs(controller: str) -> dict:
	"""score_classical_baseline's extra options of a fair rival; {} for every other controller."""
	return FROZEN[controller].scorer_kwargs() if controller in FROZEN else {}


@contextlib.contextmanager
def armed(controller: str):
	"""Every classical scorer call inside carries the controller's options (enter it AFTER a capture is installed)."""
	import wnn.control._accel as A
	extra, inner = fair_kwargs(controller), A.score_classical_baseline
	if extra:
		A.score_classical_baseline = lambda *aa, **kk: inner(*aa, **{**kk, **extra})
	try:
		yield
	finally:
		A.score_classical_baseline = inner
