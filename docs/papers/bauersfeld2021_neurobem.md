# Bauersfeld, Kaufmann, Foehn, Sun, Scaramuzza 2021 — NeuroBEM: Hybrid Aerodynamic Quadrotor Model

RSS 2021. arXiv:2106.08015. PDF: `papers/bauersfeld2021_neurobem.pdf`.

**Relevance.** This is the model-learning reference (BEM + NN residual). Its closed-loop evaluation is trajectory tracking
over a family of named shapes (Lemniscate, Slanted Circle, Random Points, Race Track, Melon, Ellipse) at increasing
speed, scored by positional RMSE. Regime: agile racing-class quadrotor, high speed (to 18 m/s / 46.8 m/s² in the
data). NOT Crazyflie scale.

## Verbatim extraction
- Abstract: "reproduces the flown trajectories in simulation with a positional RMSE error reduction of over 50% compared to state-of-the-art."
- Dataset: "speeds of 18 m s−1 and accelerations up to 46.8 m s−2".
- Table III ("Comparison of closed-loop simulation performance on an unseen test set of different trajectories ...
  positional RMSE"), rows include (vmean / vmax m/s): Lemniscate 1.67/3.51; Random Points 2.38/8.25; Lemniscate
  3.21/7.04; Slanted Circle 6.92/10.75; Slanted Circle 8.57/13.32; Lemniscate 12.01/19.83 (per-model RMSE columns:
  see PDF, e.g. Lemniscate 1.67 row 0.061 / 0.059 / 0.043 ...).

## Absent
- No goal/waypoint task, no success-rate metric (only "crash" entries), no Crazyflie.
