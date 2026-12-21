"""CTRL-172 P1 (prereg §5.1): the one-sided 95 % Student t quantile t(0.95, df) for LB_t = mean − t·SD/√n.

scipy's t.ppf when scipy is importable; otherwise the table below (scipy 1.17.1 t.ppf(0.95, df), 6 decimals, df 1-40:
the pilot is n = 5 → df 4, the confirmatory set n = 30 → df 29). A df past the table without scipy is refused, never
approximated. tests/test_ctrl172_table.py checks the table against scipy.
"""

T95 = {1: 6.313752, 2: 2.919986, 3: 2.353363, 4: 2.131847, 5: 2.015048, 6: 1.94318, 7: 1.894579, 8: 1.859548,
	9: 1.833113, 10: 1.812461, 11: 1.795885, 12: 1.782288, 13: 1.770933, 14: 1.76131, 15: 1.75305, 16: 1.745884,
	17: 1.739607, 18: 1.734064, 19: 1.729133, 20: 1.724718, 21: 1.720743, 22: 1.717144, 23: 1.713872, 24: 1.710882,
	25: 1.708141, 26: 1.705618, 27: 1.703288, 28: 1.701131, 29: 1.699127, 30: 1.697261, 31: 1.695519, 32: 1.693889,
	33: 1.69236, 34: 1.690924, 35: 1.689572, 36: 1.688298, 37: 1.687094, 38: 1.685954, 39: 1.684875, 40: 1.683851}


def t95_table(df: int) -> float:
	"""The hard-coded quantile (the no-scipy path)."""
	if int(df) not in T95:
		raise ValueError(f"t(0.95, {df}): df outside the table (1-40) and scipy is not importable")
	return T95[int(df)]


def t95(df: int) -> float:
	"""t(0.95, df), df >= 1."""
	if int(df) < 1:
		raise ValueError(f"t(0.95, {df}): df must be >= 1 (n >= 2 seeds)")
	try:
		from scipy.stats import t
	except ImportError:
		return t95_table(df)
	return float(t.ppf(0.95, int(df)))
