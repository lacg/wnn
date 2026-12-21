"""CTRL-172 cross-simulator check: our flight stack flown on a FOREIGN plant (Crazyflow cf21B_500).

The flight stack is the Rust FlightStackBatch (controller ABI 110). It is built only by a production scorer call
re-issued with `flight_stack_out=[]`, so every controller flies exactly the configuration of its TEST-unit call:
the plant draws, episodes, sensors, reference, anchor, latency and decision code. This package only orchestrates:
  stack_call.py       one TEST unit's captured scorer call → stacks (and the scorer's own trace, for the gate)
  home_loop.py        drive a stack against any stepping plant (OUR HomePlantBatch, or a foreign one)
  crazyflow_plant.py  Crazyflow first-principles cf21B_500 as a stepping plant (frames, X remix, D4-D6)
  smoke.py            the plumbing smoke (a few episodes per controller and task)
  score.py            the prereg runner: home cells first (G-H1b per batch), sealed foreign cells, determinism, unseal
  gh1.py              gate G-H1a: the frozen-commit production re-score == the standard caches
  tw_census.py        the controller-independent foreign T/W census (prereg §6.2)
  crash_classes.py    the fixed P3 crash taxonomy (measurement only, from the terminal truth)
No control, sensing or scoring logic lives here (CLAUDE.md: no Python shortcuts). Runs ONLY in the isolated
Crazyflow venv (docs/ctrl172_cross_sim_check.md §7): the live venvs never import crazyflow.
"""
