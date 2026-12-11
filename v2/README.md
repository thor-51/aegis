# AEGIS v2: benchmark and evaluation for runtime gating of RL microservice self-healing

Clean re-implementation of the study described in the JNSM manuscript. Everything that appears in the paper is produced
by scripts in this repository from raw per-seed JSON files in `results_v2/`.

## Setup (macOS, Apple Silicon or Intel)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # PyTorch CPU build is fine; no GPU needed
python -m pytest tests -q                # 8 tests for the simulator, bad-action labels, downtime physics, metrics
PYTHONPATH=. python scripts/sanity_baselines.py   # non-learning agents on all regimes (about 1 minute)
```

## Stage 1: simulator (done, tested)
`aegis_v2/env.py` implements Tables 1-3 and Eq. 1-2 of the manuscript: a new random call graph per episode, fault injection,
cascade to callers, and restart downtime (2-3 steps, callers degraded in proportion to the blast radius).
Fault schedule and graph depend only on the episode seed, never on the agent's actions (tested).
Metrics (`aegis_v2/rollout.py`): blast-weighted harm, bad actions, ground-truth bad actions (no active fault on the target),
availability, outage share, MTTR over completed outages only, unresolved-outage flag, service-steps lost to bad-restart downtime.

## Stage 2: learners, gates, detector, seed-level statistics (done, smoke-tested)
| module | content |
|---|---|
| `aegis_v2/ensemble.py` | bootstrapped DQN, K heads, shared or independent trunk; uncertainty u(s) with NOOP canonicalisation and capped Q-range |
| `aegis_v2/train.py` | bootstrap ensemble, DQN, DQN-Penalty, PPO, **PPO-Lagrangian** (reward-Lagrangian, cost = (1+BR) per bad action) |
| `aegis_v2/detector.py` | supervised bad-action detector (HistGradientBoosting), labelled with `env.peek_healthy()` |
| `aegis_v2/gates.py` | uncertainty / BR-only / random / oracle / detector triggers, per-seed theta_u calibration (85th percentile) |
| `aegis_v2/evalkit.py` | all agents per seed; random gates run at each gate's *measured* override rate |
| `aegis_v2/stats.py` | bootstrap CI over seeds, Monte-Carlo sign-flip test (200,000 patterns), Holm, reduction CI |

Seed ranges (disjoint): calibration 20-39, evaluation 10000+, detector training 50000+, validation 30000+.

Run everything: `WORKERS=6 ./run_stage2.sh` (about 1-2 hours on a recent MacBook with 6-8 workers; training dominates).
Outputs: `models/`, `results_v2/main/seed*.json`, `results_v2/main_summary.json`, `results_v2/main_summary.txt`.

## Stages still to come
3. uncertainty analysis (AUROC/AUPRC), matched-override-rate study with the comparator at the *realised* rate, validation-tuned gates
4. stress ladder -> choose the "combined-moderate" regime where agents recover (`regimes.LADDER`)
5. sensitivity: ensemble size, trunk, N=20/50, criticality modes, Online Boutique / Sock Shop graphs
6. table/figure generator (LaTeX) and live-cluster adapter (kind + Online Boutique + Chaos Mesh)
