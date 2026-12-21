"""CTRL-168: the Differentiable Weightless Controller (DWC; Kresse & Lampert, ICML 2026, arXiv:2512.01467) as a RIVAL on
our drone task. A pure-PyTorch port (CPU and Apple MPS) of the parts of the public code the policy needs:

  github.com/FKresse/differentiable_weightless_controllers @ d1110bf7843af58468057863ac1f5044955251c4 (MIT, (c) 2026
  Fabian Kresse) — the WNN actor (wnn_models.py), the Gaussian thermometer (thermometer.py), the SAC recipe (sac.py);
  github.com/alanbacellar/DWN @ 2b456acfc7f679a8c8f6ea18835f47803aa5b0da (MIT, (c) 2024 Alan T. L. Bacellar) — the LUT
  layer, the learnable mapping and the EFD surrogate gradient (torch_dwn). Upstream EFD is CUDA-only (efd_cuda; the CPU
  branch raises), so efd_function.py re-derives forward and backward in plain tensor ops, pinned to a loop port of the
  CUDA kernel in tests/control_bench_ctrl168_dwc_test.py.

Design, protocol and the Rust scoring dependency: docs/ctrl168_dwc_baseline_design.md.
"""
