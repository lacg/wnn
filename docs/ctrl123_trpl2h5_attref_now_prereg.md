# CTRL-123 prereg: TRPL2H5A (unled G5 attitude reference in search + selection, on the TRPL2H5 tracking base)

**Status: FROZEN (Luiz 05/12/2026 approved: "fly next (CTRL-117 lever) on the adopted base TRPL2H5, after the controller wheel is rebuilt with WNN-10 (determinism gate)"; arm TRPL2H5A = TRPL2H5 + `--track-att-ref now`, n = 3, paired by seed vs TRPL2H5).**

Plane CTRL-123 holds the story and rulings; this file is the driver's prereg pointer. The lever is CTRL-117 (ABI 85).

- Approved: Luiz, 05/12/2026 (Plane CTRL-123; the controller sequence of 05/12).
- Base: TRPL2H5 (`l2bnmp_mocap_trpl2h5` = TRPL2 + `--steps 5000`, adopted 05/12 on CTRL-116 n=3).
- Arm: TRPL2H5A (`l2bnmp_mocap_trpl2h5a`) = TRPL2H5 + `--track-att-ref now`. Nothing else changes.
- Mechanism (CTRL-117, controller ABI 85): the G5 tracking attitude error (err / steady / stable, hence the GA
  fitness, the stage-select VAL fitness and the `--select-tail p99` term, plus the DAgger reward gate, best-round
  checkpoint and L4 write priority) is measured against the law's tilt on a_ref(t) instead of a_ref(t + 0.15 s).
  Unchanged: the controller's observations (ar = a(t + tau)), the teacher law and the DAgger labels, the crash rule.
- Hypothesis: the led reference charges a perfect tracker with the physical ~150 ms tilt-chain delay ~12 deg mean
  attitude error at T=3.5 (3.6 at 5.5, 0.2 at 15), a structural penalty that grows with figure speed and rewards
  tilting early. Removing it lets search + selection reward correct fast tracking. Expected direction: track succ at
  T=3.5 up (all + nom); T=15 / 5.5 and hold no worse.
- Yardstick (the change is a change of metric): every row's tracking err / steady is reported under `now` — the arm
  on its own reference, the TRPL2H5 parent re-scored under `now` (track.py `--track-att-ref now` on a WNN row = a
  test-time yardstick override, same flight), the rivals (mpcofA / pid / lqi) under `now` (`+att-now` caches). The
  led numbers are shown beside them (the parent's own rows, the arm re-scored under `led`) so the change of yardstick
  is explicit. Position metrics (succ, RMSExy, MEDxy, fails) do not depend on the reference. Hold (all-in 10 s) is a
  hover read with no figure, so its err / steady are reference-free.
- Design: s1-s3, seed-major, ABI 85 (with the WNN-10 objc2-metal controller wheel), lineage mode determinism (parent
  ABI 84, ref_site site84 + ref_src src_trpl2, base TRPL2H5 s1): flag-off ABI 85 must reproduce the ABI-84 TRPL2H5
  tree. Paired vs TRPL2H5 sN (same seed).
- Read: the standard track table (all + nom, T=15/5.5/3.5) and the hold all-in + mocap table, judged by Luiz on the
  whole vector (no magnitude bar). n=3 first; n=5 only if ambiguous.
- Cost: ~3.5 h per run (TRPL2H5 walls 2.7-3.8 h at 5000 steps), ~10.5 h total; peak RSS 8-10 GB (TRPL2H5 7.8-10.1).
