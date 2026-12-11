#!/usr/bin/env bash
# Stage 1-2 pipeline: train all learners (30 seeds, 150k steps), evaluate every agent on every regime, aggregate statistics.
# Usage: WORKERS=6 ./run_stage2.sh        (set WORKERS to your number of performance cores)
set -euo pipefail
export PYTHONPATH=. OMP_NUM_THREADS=1
W=${WORKERS:-4}
python -m pytest tests -q
python -m aegis_v2.train --algos bootstrap dqn dqn_penalty ppo ppo_lag --seeds $(seq 0 29) --steps 150000 --workers $W --models models
python scripts/eval_main.py --seeds $(seq 0 29) --models models --out results_v2/main --workers $W
python scripts/aggregate.py --dir results_v2/main --out results_v2/main_summary.json | tee results_v2/main_summary.txt
