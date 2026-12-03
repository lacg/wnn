# Mezura-Montes & Coello Coello 2011 — Constraint-handling in nature-inspired optimization

Mezura-Montes, E., Coello Coello, C. A. *Constraint-handling in nature-inspired numerical optimization:
Past, present and future.* Swarm and Evolutionary Computation 1:173-194, 2011.
DOI 10.1016/j.swevo.2011.10.001. Local PDF: `papers/mezuramontes2011_constraint_handling_survey.pdf`
(third-party host copy). Read 03/12/2026.

**Relevance.** States that feasibility rules are among the most popular techniques AND their main
drawback (premature convergence); lists the alternatives (stochastic ranking, ε-constrained) with their
tuning burdens. **Regime:** numerical benchmarks.

## Verbatim
- §2: "One of the most popular and effective constraint-handling techniques in current use ... was
  originally proposed by Deb [45]" (three binary-tournament rules). "The lack of user-defined parameters
  is one of its main advantages. However, it may also lead to premature convergence [46]."
- §3 lists "1. Feasibility rules 2. Stochastic ranking 3. ε-constrained method 4. Novel penalty functions
  5. Novel special operators 6. Multi-objective concepts 7. Ensemble".
- §3.1 Discussion: "the feasibility rules have been very popular ... due to their simplicity and
  flexibility ... Their main drawback is that they are prone to cause premature convergence. This is due
  to the fact that this sort of scheme strongly favors feasible solutions. Thus, if no further mechanisms
  are adopted to preserve diversity (particularly paying attention to the need to keep infeasible
  solutions in the population), this approach will significantly increase the selection pressure [62]."
  Mezura-Montes & Coello [62] "emphasized the importance of combining these feasibility rules with other
  mechanisms (e.g., retaining infeasible solutions which are close to the feasible region)". Several PSO/DE
  users needed extra mutation / random re-injection (e.g., jDE-2 replaces "k worst vectors at every l
  generations with new randomly-generated vectors").
- §3.2 SR: "designed to deal with the inherent shortcomings of a penalty function (over and under
  penalization ...)"; dynamic P_f variants "favor diversity during the initial generations ... whereas only
  feasible solutions are kept during the final part of the search."
- §3.3 ε-constrained (Takahama & Sakai): "(1) a relaxation of the limit to consider a solution as feasible,
  based on its sum of constraint violation ... and (2) a lexicographical ordering mechanism in which the
  minimization of the sum of constraint violation precedes the minimization of the objective". "the
  careful fine-tuning of α and ε remains as the main shortcoming"; competitive results rely on
  gradient-based mutation; the ε-constrained DE [136] "obtained the best overall results in a competition on constrained real-parameter optimization in 2006, in which a set of 24 test problems were solved [139]".
- Multi-objective separation of constraints "has been found to generate an important diversity loss".

## Absent
- No robotics/controller cases. Takahama primaries not read.
