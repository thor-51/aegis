# AEGIS: do runtime gates make RL remediation safer?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25079862.svg)](https://doi.org/10.5281/zenodo.25079862)

Code and results behind the manuscript **"Do Runtime Gates Make Reinforcement-Learning Remediation Safer? Negative Results for Uncertainty Triggers"** (J. Joseph, A. Vatsal, S. Sikder; submitted to the *Journal of Network and Systems Management*). The Zenodo DOI above covers all versions and resolves to the latest.

The study asks whether a runtime gate that overrides risky restart/migrate actions of an RL self-healing controller makes it safer, and whether the usual evidence for such gates survives two controls: a do-nothing agent, and random gates restricted to the actions the gate can override.

## Main findings

- With self-expiring faults, a do-nothing agent beats every learned agent on reward in all 7 regimes.
- With persistent faults, the ensemble beats do-nothing on availability in 6 of 7 regimes (by 0.023 to 0.061) but on reward in only 3.
- Ensemble uncertainty does not predict bad actions (AUROC 0.43 to 0.57, all intervals contain 0.5), and its gate lowers reward.
- A supervised detector gate cuts harm by 19 to 48% in four regimes, but a random gate restricted to restart/migrate proposals at the same rate performs the same; 52 to 82% of the ensemble's restart/migrate proposals are bad.
- A small live-cluster pilot (kind, Online Boutique, Chaos Mesh; 6 episodes per agent, one trained policy) finds no measurable difference between agents, and no bad actions for a gate to remove. Its noise is as large as the differences it measures.

## Layout

```
v2/aegis_v2/        simulator, agents, ensemble, detector, gates, statistics
v2/scripts/         evaluation, aggregation, controls, sensitivity, live harness
v2/live/            live-cluster runbook, probes, Chaos Mesh templates
v2/results_v2/      legacy-suite results (30 seeds)
v2/results_v3/      persistent-suite results, controls, sensitivity
v2/results_live/    live-cluster pilot results
paper/              manuscript sources, generated tables and figure (paper/jnsm_submission/ is the submitted version)
docs/               original Phase 1-9 write-up (superseded, kept for history)
aegis/              code of the original Phase 1-9 project (superseded)
```

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt matplotlib
cd v2
pytest -q                      # 15 tests
bash run_persistent.sh         # main persistent suite (long: 30 seeds x 500k steps)
bash run_persistent_3b.sh      # uncertainty analysis, matched-rate, PPO-Lagrangian, sensitivity
bash run_control.sh            # matched restart/migrate-only random controls
```

Tables for the paper: `python3 paper/build_tables.py results_v3 <legacy_summary.json> <ladder.txt> paper/tables`. For the live-cluster pilot see `v2/live/README.md`.

## Caveats

- Harm is an author-defined proxy; the cascade shield and the oracle gate mirror its definition.
- The Online Boutique and Sock Shop call graphs were transcribed from public diagrams.
- Sensitivity runs use 5 seeds.
- The live pilot has one trained policy, 6 episodes per agent and health-probe availability that omits caller cascades; it is descriptive only.
- Earlier `rand_match_*` / `random_matched_*` rows used a flawed random control and are not reported.

## Citation

Please cite the Zenodo record (all versions: 10.5281/zenodo.25079862) and the manuscript above.
