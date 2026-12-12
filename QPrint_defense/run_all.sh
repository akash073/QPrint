#!/bin/sh
# Re-runs every analysis, then redraws the figures. Run from this folder.
set -e
for s in repro ablate l1 calib calib_robust final_l2 figdata defenses; do
  echo "== analysis/$s.py"; python analysis/$s.py
done
cd figures && python make_analysis_figures.py && python make_defense_figure.py && python make_figures.py
