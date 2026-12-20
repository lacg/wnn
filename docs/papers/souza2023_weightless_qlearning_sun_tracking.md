# Souza, França & Lima 2023 — Sun Tracking using a Weightless Q-Learning Neural Network (ESANN 2023)

Guilherme Santos Souza, Felipe M. G. França, Priscila M. V. Lima. *Sun Tracking using a Weightless Q-Learning
Neural Network.* ESANN 2023 proceedings, Bruges (Belgium) and online, 4-6 October 2023, i6doc.com publ.,
ISBN 978-2-87587-088-9, pp. 327-332. PDF: https://www.esann.org/sites/default/files/proceedings/2023/ES2023-100.pdf
Local PDF: `papers/souza2023_weightless_qlearning_sun_tracking.pdf`. Read 20/12/2026 (page images, all 6 pages).

**Relevance.** The only WiSARD-family (RAM / n-tuple) closed-loop CONTROLLER paper found at an NN venue in the
CTRL-167 venue sweep. It shows ESANN accepts a sim-only WNN controller with a single classical baseline and no
seed statistics. Regime: SIMULATION ONLY (single-axis PV tracker simulated with PVLib); not a robot, not a drone.

## Verbatim extraction
- Abstract: "This article proposes a closed-loop control algorithm for tracking based on reinforcement learning and
  weightless neural networks, compared to an astrological model. The method was applied in a single PV array on a
  single-axis tracking system, simulated with PVLib."
- Model (§3): "The regressor model to predict Q is the Regression Wisard, applying one predictor per action";
  thermometer encoding, "resulting in 1320 bins in total"; "5 available actions".
- Protocol (§4): "The algorithm applies the model in 2500 episodes and picks the last 25% the evaluate the results."
  Hyperparameters: five values each (0.25, 0.50, 0.7, 0.9, 0.98); tuple size 10, 20, 40, 80, 160, 320, 640.
- Table 1 (clear sky, best row): ε 0.98, β 0.90, γ 0.25, α 0.25, z 320; TG-Astro 1.3468, TG-WQNN 1.3321, ratio 0.9891.
- Table 2 (real conditions, 25 randomly sampled days, best row): ε 0.98, β 0.5, γ 0.25, α 0.5, z 80.0;
  TG-Astro 1.1181, TG-WQNN 1.1084, ratio 0.9913.
- §5.2: "achieves 99.13% of the energy of the astro model and 111% compared to the static array."
- Length: 6 pages (ESANN limit).

## Absent
- No hardware. No random-seed repeats, no error bars, no statistical test (best-hyperparameter rows only).
- Only one baseline (astronomical model) plus a static array; no learned (MLP/RL) baseline.
- No latency, memory or hardware-cost figures for the WNN.
