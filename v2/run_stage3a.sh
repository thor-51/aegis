#!/usr/bin/env bash
# Stage 3a (about 20-30 min): do-nothing baseline, stress ladder, uncertainty analysis, LaTeX tables.
# Needs models/ and results_v2/main/ from Stage 2.   Usage: WORKERS=6 ./run_stage3a.sh
set -euo pipefail
export PYTHONPATH=. OMP_NUM_THREADS=1
W=${WORKERS:-4}
python scripts/add_noop.py --dir results_v2/main
python scripts/aggregate.py --dir results_v2/main --out results_v2/main_summary.json | tee results_v2/main_summary.txt
python scripts/find_moderate_regime.py --seeds 0 1 2 3 4 5 6 7 8 9 --models models --workers $W --out results_v2/ladder.json | tee results_v2/ladder.txt
python scripts/uncertainty_analysis.py --seeds $(seq 0 29) --models models --workers $W --out results_v2/uncertainty_analysis.json | tee results_v2/uncertainty_analysis.txt
python scripts/make_tables.py --summary results_v2/main_summary.json --out paper/tables --tag main
echo; echo "Stage 3a done. Send me: results_v2/ladder.txt, results_v2/uncertainty_analysis.txt, results_v2/main_summary.txt (and zip results_v2)."
