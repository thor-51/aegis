#!/usr/bin/env bash
# Stage 3b (about 1.5-3 h): matched-rate + validation-tuned gates, PPO-Lagrangian tuning, sensitivity studies.
# Run AFTER 3a and after we have looked at the ladder.  Usage: WORKERS=6 ./run_stage3b.sh [moderate_regime e.g. cm2]
set -euo pipefail
export PYTHONPATH=. OMP_NUM_THREADS=1
W=${WORKERS:-4}; MOD=${1:-}
REG="high_rate hub_targeted $MOD"
S10="0 1 2 3 4 5 6 7 8 9"
# ---- 1. matched-rate study with validation-tuned gates
python scripts/matched_rate.py --seeds $(seq 0 29) --models models --workers $W --regimes $REG --out results_v2/matched_rate.json | tee results_v2/matched_rate.txt
# ---- 2. PPO-Lagrangian tuning (cost limit x multiplier step), chosen on validation seeds only
CONF=""
for c in 0.25 1.0 4.0; do for e in 0.02 0.2; do
  python -m aegis_v2.train --algos ppo_lag --seeds $S10 --steps 150000 --workers $W --models models --cost-limit $c --eta $e --tag _c${c}_e${e}
  CONF="$CONF _c${c}_e${e}"
done; done
python scripts/tune_ppo_lag.py --configs "" $CONF --seeds $S10 --models models --workers $W --regimes in_distribution high_rate simultaneous hub_targeted | tee results_v2/ppo_lag_tuning.txt
# ---- 3. sensitivity (10 seeds each, 3 regimes): ensemble size, trunk, training length, graph size, criticality, benchmark graphs
SR="in_distribution high_rate hub_targeted $MOD"
mkdir -p results_v2/sens
run_variant () {  # name  tag  train-args...   (eval args via EXTRA)
  name=$1; tag=$2; shift 2
  python -m aegis_v2.train --algos bootstrap --seeds $S10 --steps ${STEPS:-150000} --workers $W --models models --tag $tag "$@"
  python scripts/eval_main.py --seeds $S10 --models models --out results_v2/sens/$name --regimes $SR --tag $tag --workers $W ${EVAL_EXTRA:-}
  python scripts/aggregate.py --dir results_v2/sens/$name --out results_v2/sens/${name}_summary.json > results_v2/sens/${name}.txt
}
for K in 2 4 16; do run_variant k$K _k$K --heads $K; done
run_variant indep_trunk _indep --independent-trunk
STEPS=50000 run_variant steps50k _s50k
# larger random graphs: all learners are retrained (the observation size changes)
for N in 20 50; do
  python -m aegis_v2.train --algos bootstrap ppo ppo_lag dqn --seeds $S10 --steps 150000 --workers $W --models models --n $N --tag _n$N
  python scripts/eval_main.py --seeds $S10 --models models --out results_v2/sens/n$N --regimes $SR --n $N --tag _n$N --workers $W
  python scripts/aggregate.py --dir results_v2/sens/n$N --out results_v2/sens/n${N}_summary.json > results_v2/sens/n$N.txt
done
# criticality definition used by the gate AND the metric (policies are re-used, nothing is retrained)
for C in traffic_weighted pagerank; do
  python scripts/eval_main.py --seeds $S10 --models models --out results_v2/sens/crit_$C --regimes $SR --criticality $C --workers $W
  python scripts/aggregate.py --dir results_v2/sens/crit_$C --out results_v2/sens/crit_${C}_summary.json > results_v2/sens/crit_$C.txt
done
# fixed benchmark call graphs (everything retrained on that graph)
for G in online_boutique sock_shop; do
  python -m aegis_v2.train --algos bootstrap ppo ppo_lag dqn --seeds $S10 --steps 150000 --workers $W --models models --graph $G --tag _$G
  python scripts/eval_main.py --seeds $S10 --models models --out results_v2/sens/$G --regimes $SR --graph $G --tag _$G --workers $W
  python scripts/aggregate.py --dir results_v2/sens/$G --out results_v2/sens/${G}_summary.json > results_v2/sens/$G.txt
done
python scripts/summarize_sensitivity.py results_v2/sens/*_summary.json | tee results_v2/sens/sensitivity.txt
echo "Stage 3b done. Zip results_v2 and send it to me."
