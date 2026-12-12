"""CTRL-147 R2 prereg §2.4: sequential z >= 3 boundary — crossing rate and sign accuracy vs per-iteration SNR d and the min-iterations floor n0 (Gaussian increments, 4000 cells x 20000 iterations). Run: python scripts/ctrl147_r2_boundary_sim.py"""
import numpy as np
rng = np.random.default_rng(1)
N = 4000
T = 20000
for n0 in (1, 100, 500, 1000):
	out = []
	for d in (0.0, 0.012, 0.024, 0.05):
		S = np.zeros(N)
		done = np.zeros(N, bool)
		sign = np.zeros(N)
		tcross = np.full(N, -1)
		for t in range(1, T + 1):
			S += rng.standard_normal(N) + d
			if t >= n0:
				hit = (~done) & (S * S >= 9 * t)
				sign[hit] = np.sign(S[hit])
				tcross[hit] = t
				done |= hit
		frac = done.mean()
		corr = (sign[done] > 0).mean() if done.any() else float("nan")
		med = np.median(tcross[done]) if done.any() else -1
		out.append(f"d={d}: cross {frac:.3f} correct {corr:.3f} med_t {med:.0f}")
	print("n0", n0, " | ".join(out), flush=True)
