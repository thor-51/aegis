#!/usr/bin/env bash
# Review round: fair uncertainty-gate test, restart/migrate-only controls for the rate-tuned gates, equivalence tests,
# and the tuned PPO-Lagrangian on 30 seeds.  Needs models_p/ and results_v3/ from the persistent run.
# Usage: WORKERS=6 ./run_review.sh        (about 3-4 h in total; parts A and B take seconds)
# Re-running is safe: finished models are skipped and result files are overwritten with the same content.
set -euo pipefail
export PYTHONPATH=. OMP_NUM_THREADS=1
W=${WORKERS:-4}; O=results_v3; M=models_p; TAG=_c16.0_e0.02; R=$O/review
mkdir -p $R
[ -f $O/main_summary_before_review.json ] || cp $O/main_summary.json $O/main_summary_before_review.json

echo "== A. CIs and equivalence tests for detector minus matched random (existing results, seconds)"
python scripts/equivalence.py --file $O/control_rm_gate.json --pair detector_nobr rm_random_fallback --pair detector_noop rm_random_noop \
  --pair detector_noop ungated --out $R/equivalence_control.json | tee $R/equivalence_control.txt

echo "== B. re-aggregate the main results so the uncertainty gate without BR is included (seconds)"
python scripts/aggregate.py --dir $O/main --out $O/main_summary.json | tee $O/main_summary.txt

echo "== C. fair uncertainty gate and restart/migrate-only controls for the tuned gates (about 1-1.5 h)"
python scripts/review_gates.py --models $M --matched $O/matched_rate.json --workers $W --out $O/review_gates.json | tee $R/review_gates.txt
PAIRS=""
for g in unc_br unc_nobr unc_nobr_rm unc_tuned unc_tuned_rm det_tuned; do PAIRS="$PAIRS --pair $g rr_$g --pair $g ungated"; done
python scripts/equivalence.py --file $O/review_gates.json $PAIRS --out $R/equivalence_review.json | tee $R/equivalence_review.txt

echo "== D. tuned PPO-Lagrangian (cost limit 16, step 0.02) on all 30 seeds (about 1.5-2.5 h; seeds 0-9 already exist)"
python -m aegis_v2.train --suite persistent --algos ppo_lag --seeds $(seq 0 29) --steps ${STEPS:-500000} --workers $W --models $M --cost-limit 16.0 --eta 0.02 --tag $TAG
python scripts/swap_ppolag.py --src $O/main --out $O/main_tuned --models $M --tag $TAG --workers $W
python scripts/aggregate.py --dir $O/main_tuned --out $O/main_summary_tuned.json | tee $O/main_summary_tuned.txt
echo "Done. Zip results_v3 (at least: main_summary.json, main_summary_tuned.json, review_gates.json, review/) and send it to me."
