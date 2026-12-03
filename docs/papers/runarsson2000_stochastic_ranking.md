# Runarsson & Yao 2000 — Stochastic Ranking for Constrained Evolutionary Optimization

Runarsson, T. P., Yao, X. *Stochastic ranking for constrained evolutionary optimization.* IEEE Trans.
Evolutionary Computation 4(3):284-294, Sept 2000. DOI 10.1109/4235.873238. Local PDF:
`papers/runarsson2000_stochastic_ranking.pdf` (third-party host copy of the IEEE version). Read 03/12/2026.

**Relevance.** Defines the spectrum between "feasible-first" (P_f = 0, = over-penalization, equivalent in
spirit to a hard feasibility gate) and pure objective ranking (P_f = 1), and measures it. Direct evidence on
whether our Deb-style stable/err gate is the right extreme. **Regime:** an evolution strategy on 13 numerical
benchmarks g01-g13; not control.

## Verbatim
- Abstract: "it is very difficult to strike the right balance between objective and penalty functions.
  This paper introduces a novel approach to balance objective and penalty functions stochastically".
- §II: "The traditional constraint-handling technique used in evolution strategies falls roughly into the
  category of overpenalization since all infeasible individuals are regarded worse than feasible ones".
  "It has been widely recognized that neither under- nor over-penalization is a good constraint-handling
  technique, and there should be a balance between preserving feasible individuals and rejecting
  infeasible ones [7]."
- Fig. 1 caption: "When P_f = 0, the ranking is an overpenalization, and for P_f = 1, the ranking is an
  underpenalization." Rule: if both feasible OR u < P_f compare by objective, else by penalty φ.
- §IV: runs with "P_f = 0, 0.025, ..., 0.525 ... The best results were obtained when 0.4 < P_f < 0.5.
  This indicates that a minor bias toward the dominance of the penalty function encourages the evolution
  of feasible solutions while still maintaining infeasible regions as potential 'bridges' to move among
  feasible regions". Main results use P_f = 0.45.
- "P_f = 0 is an extreme case where all infeasible individuals were ranked lower than feasible
  individuals ... Although this algorithm did not perform as well as when P_f = 0.45 for problems g03,
  g04, g05, g11, g12, and g13, it performed roughly the same as when P_f = 0.45 for other problems."
- Table IV (P_f = 0) vs Table III RY column (P_f = 0.45), mean over 30 runs:

  | fcn | optimal | P_f=0 mean | P_f=0.45 mean |
  |---|---|---|---|
  | g03 | −1.000 | −0.105 | −1.000 |
  | g11 | 0.750 | 0.937 | 0.750 |
  | g13 | 0.053950 | 0.993372 | 0.057006 |
  | g05 | 5126.498 | 5348.683 | 5128.881 |
- P_f = 0.475: "could only find a feasible solution 6 times out of 30 runs for problem g10" (too weak).

## Absent
- No control / robotics problems. No statement about stochastic/noisy fitness (our episodes are noisy).
