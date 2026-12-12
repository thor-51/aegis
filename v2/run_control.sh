#!/usr/bin/env bash
# RM-only random controls for the detector gate (about 25-40 min).  Usage: WORKERS=6 ./run_control.sh
set -euo pipefail
export PYTHONPATH=. OMP_NUM_THREADS=1
python scripts/control_rm_gate.py --suite persistent --seeds $(seq 0 29) --models models_p --workers ${WORKERS:-4} --out results_v3/control_rm_gate.json | tee results_v3/control_rm_gate.txt
echo "Done. Zip results_v3 (or just send results_v3/control_rm_gate.txt and .json)."
