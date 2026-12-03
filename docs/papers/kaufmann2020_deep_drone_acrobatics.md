# Kaufmann et al. 2020 — Deep Drone Acrobatics

Kaufmann, E., Loquercio, A., Ranftl, R., Müller, M., Koltun, V., Scaramuzza, D. *Deep Drone Acrobatics.*
RSS 2020. arXiv:2006.05768. Local PDF: `papers/kaufmann2020_deep_drone_acrobatics.pdf`. Read 03/12/2026.

**Relevance.** Shows the imitation-learning convention: no crash term in the training objective at all;
crash avoided procedurally, and success rate reported separately from tracking error.
**Regime:** sim-trained sensorimotor policy (DAgger from privileged MPC), real acrobatic flight.

## Verbatim
- Expert: MPC minimizing x[N]ᵀQx[N] + Σ x[k]ᵀQx[k] + u[k]ᵀRu[k] (Eq. 7); "Q, R are positive-semidefinite
  cost matrices" (values not given in the text read).
- Student loss Eq. (9): min E‖u*(s) − π̂(o)‖ (DAgger).
- "We execute a student action only if the difference to the expert action is smaller than a threshold
  t = 1.0 to avoid crashes in the early stages of training. We double the threshold t every 30 rollouts."
  "random action with a probability p = 30%".
- Metrics: tracking error AND "the average success rate for completing a maneuver. In simulation, we
  define success as not crashing the platform into any obstacles during the maneuver." Table I e.g.
  VIO-MPC "43 ± 14 / 100%" (error cm / success).

## Absent
- No reward, no crash penalty, no weight values for Q/R.
