#!/usr/bin/env bash
# Stage 3b on the persistent-fault suite: matched-rate + validation-tuned gates, PPO-Lagrangian tuning, sensitivity studies.
# Run AFTER ./run_persistent.sh (30 seeds).  Usage: WORKERS=6 ./run_persistent_3b.sh      (about 3-4 h)
# Sensitivity uses 5 seeds and only the learners that matter (ensemble + PPO-Lagrangian) to keep the run feasible.
set -euo pipefail
export PYTHONPATH=. OMP_NUM_THREADS=1
W=${WORKERS:-4}; STEPS=${STEPS:-500000}; M=models_p; O=results_v3
SS=${SENS_SEEDS:-"0 1 2 3 4"}; S10="0 1 2 3 4 5 6 7 8 9"
REG="persist_in_distribution persist_high_rate persist_hub_targeted persist_combined"
SR="persist_in_distribution persist_high_rate persist_combined"
# ---- 1. matched-rate study, rates tuned on validation seeds only
python scripts/matched_rate.py --suite persistent --seeds $(seq 0 29) --models $M --workers $W --regimes $REG --out $O/matched_rate.json | tee $O/matched_rate.txt
# ---- 2. PPO-Lagrangian tuning (cost limit x multiplier step), chosen on validation seeds only
CONF=""
for c in 4.0 16.0 64.0; do for e in 0.02 0.2; do
  python -m aegis_v2.train --suite persistent --algos ppo_lag --seeds $S10 --steps $STEPS --workers $W --models $M --cost-limit $c --eta $e --tag _c${c}_e${e}
  CONF="$CONF _c${c}_e${e}"
done; done
python scripts/tune_ppo_lag.py --configs "" $CONF --seeds $S10 --models $M --workers $W --regimes $REG --out $O/ppo_lag_tuning.json | tee $O/ppo_lag_tuning.txt
# ---- 3. sensitivity
mkdir -p $O/sens
ev () {  # name tag extra-eval-args...
  name=$1; tag=$2; shift 2
  python scripts/eval_main.py --suite persistent --seeds $SS --models $M --out $O/sens/$name --regimes $SR --tag "$tag" --workers $W "$@"
  python scripts/aggregate.py --dir $O/sens/$name --out $O/sens/${name}_summary.json > $O/sens/${name}.txt
}
for K in 2 4 16; do
  python -m aegis_v2.train --suite persistent --algos bootstrap --seeds $SS --steps $STEPS --workers $W --models $M --heads $K --tag _k$K; ev k$K _k$K
done
python -m aegis_v2.train --suite persistent --algos bootstrap --seeds $SS --steps $STEPS --workers $W --models $M --independent-trunk --tag _indep; ev indep_trunk _indep
python -m aegis_v2.train --suite persistent --algos bootstrap --seeds $SS --steps 250000 --workers $W --models $M --tag _s250k; ev steps250k _s250k
for N in 20 50; do
  python -m aegis_v2.train --suite persistent --algos bootstrap ppo_lag --seeds $SS --steps $STEPS --workers $W --models $M --n $N --tag _n$N; ev n$N _n$N --n $N
done
for C in traffic_weighted pagerank; do ev crit_$C "" --criticality $C; done
for G in online_boutique sock_shop; do
  python -m aegis_v2.train --suite persistent --algos bootstrap ppo_lag --seeds $SS --steps $STEPS --workers $W --models $M --graph $G --tag _$G; ev $G _$G --graph $G
done
python scripts/summarize_sensitivity.py $O/sens/*_summary.json | tee $O/sens/sensitivity.txt
echo "Done. Zip results_v3 and send it to me."
