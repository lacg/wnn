"""wnn.control_bench: the controller experiment bench (WNN-7) — scoring, the run registry, probes, rival trainers and
THE generic experiment driver. It reads wnn.control (the training code); wnn.control never imports it, so a bench
change never moves the training-lineage tree (HEAD:src/wnn/control) a queue pins.
docs/wnn7_controller_tooling_architecture.md."""
