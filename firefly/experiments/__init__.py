"""Experiments, one module per part of the paper. Each module defines:

  NAME                      folder name under runs/ and results/
  add_run_args(parser)      options for `python -m firefly run <NAME> ...`
  run(args)                 does the calls and writes runs/<NAME>/<run_id>/
  add_analyze_args(parser)  options for `python -m firefly analyze <NAME> ...`
  analyze(args)             writes results/<NAME>/<run_id>.{json,png}
"""
from . import crowd, detect, flash, mechanism, moltbook, phase, population, reason_labels, reasons, solo

EXPERIMENTS = {m.NAME: m for m in (solo, crowd, population, phase, flash, reasons, reason_labels, mechanism, moltbook, detect)}
