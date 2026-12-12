#!/usr/bin/env bash
# Persistent-fault study ("v3"): faults stay until a RESTART / MIGRATE removes them, so remediation has real value.
# Trains all learners on the persistent training distribution (30 seeds, 500k steps: 150k is too short once faults persist), evaluates every agent on
# 7 persistent regimes (incl. always-NOOP), aggregates, then runs the uncertainty analysis and builds LaTeX tables.
# Models go to models_p/ (separate from the legacy models/).   Usage: WORKERS=6 ./run_persistent.sh   (about 3-4 h on 6 workers).
#   Pilot first:  SEEDS="0 1 2 3 4 5" WORKERS=6 ./run_persistent.sh   (about 1 h)
set -euo pipefail
export PYTHONPATH=. OMP_NUM_THREADS=1
W=${WORKERS:-4}; STEPS=${STEPS:-500000}; SEEDS=${SEEDS:-$(seq 0 29)}; M=models_p; O=results_v3
python -m pytest tests -q
python -m aegis_v2.train --algos bootstrap dqn dqn_penalty ppo ppo_lag --seeds $SEEDS --steps $STEPS --workers $W --models $M --suite persistent
python scripts/eval_main.py --seeds $SEEDS --models $M --out $O/main --workers $W --suite persistent
python scripts/add_noop.py --dir $O/main
python scripts/aggregate.py --dir $O/main --out $O/main_summary.json | tee $O/main_summary.txt
python scripts/uncertainty_analysis.py --suite persistent --seeds $SEEDS --models $M --workers $W --out $O/uncertainty_analysis.json | tee $O/uncertainty_analysis.txt
pip install -q matplotlib
python scripts/make_tables.py --summary $O/main_summary.json --out paper/tables --tag persist
echo "Done. Zip results_v3 and send it to me."
