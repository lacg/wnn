# Coello Coello 2002 — Constraint-handling techniques used with EAs: survey

Coello Coello, C. A. *Theoretical and numerical constraint-handling techniques used with evolutionary
algorithms: a survey of the state of the art.* Comput. Methods Appl. Mech. Engrg. 191:1245-1287, 2002.
DOI 10.1016/S0045-7825(01)00323-1. Local PDF: `papers/coellocoello2002_constraint_handling_survey.pdf`
(third-party host copy). Read 03/12/2026.

**Relevance.** Canonical survey; quotes Deb 2000's rules verbatim and states their diversity weakness;
explains why too-high penalties (incl. death penalty) hurt when the optimum sits on the feasibility
boundary. **Regime:** numerical/engineering optimization.

## Verbatim
- Deb [44] fitness: f(x) if feasible; "f_worst + Σ g_i(x) otherwise ... If there are no feasible solutions
  in the population, then f_worst is set to zero." Rules: "1. A feasible solution is always preferred
  over an infeasible one. 2. Between two feasible solutions, the one having a better objective function
  value is preferred. 3. Between two infeasible solutions, the one having smaller constraint violation is
  preferred. No penalty factor is required". "Deb normalized them [constraints] to avoid any sort of bias".
- §5.2.1: "The key concept of this approach is the assumption of the superiority of feasible solutions
  over infeasible ones ... in cases where the ratio between the feasible region and the whole search space
  is too small ... this technique will fail unless a feasible point is introduced in the initial
  population". "The results of Deb [44] are very encouraging, but his technique seems to have problems to
  maintain diversity in the population, and the use of niching methods [45] combined with higher than
  usual mutation rates is apparently necessary to avoid stagnation." Tournament feasibility-first "might
  introduce a high selection pressure (e.g., if there is only one feasible individual in the population,
  it will drive the others to a possible local optimum)".
- §2 penalties: "If the penalty is too high and the optimum lies at the boundary of the feasible region,
  the EA will be pushed inside the feasible region very quickly, and will not be able to move back
  towards the boundary with the infeasible region." "many of the problems in which they are used have
  their optimum lying on the boundary of the feasible region". Minimum penalty rule: keep penalty "just
  above the limit below which infeasible solutions are optimal".
- §2.7 Death penalty: "very popular within the evolution strategies community ... limited to problems in
  which the feasible search space is convex and constitutes a reasonably large portion of the whole search
  space"; if no feasible initial solutions "the evolutionary process will 'stagnate'". Comparative study:
  "the death penalty ... had a poorer performance than the other GA-based approaches".

## Absent
- No control-system applications with stability constraints in the passages read.
