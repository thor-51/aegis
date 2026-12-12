"""Builds the full agent set for one training seed and evaluates it on every regime."""
from __future__ import annotations
import pickle
from pathlib import Path
import numpy as np
from .agents import NoopAgent, RandomAgent, RuleBasedAgent, ConservativeFallback, LocalShield, CascadeShield
from .detector import Detector, collect_data
from .ensemble import BootstrappedDQN, EnsembleAgent
from .env import MicroserviceEnvV2
from .gates import GatedAgent, UncertaintyTrigger, BRTrigger, RandomTrigger, OracleTrigger, DetectorTrigger, calibrate_theta_u
from .regimes import ALL_REGIMES, TRAINING, SUITES
from .rollout import run_agent

EVAL_SEEDS = [10_000 + i for i in range(20)]      # disjoint from calibration (20-39), validation (30000+), detector (50000+)
CAL_SEEDS = list(range(20, 40))


class SB3Agent:
    def __init__(self, model): self.m = model
    def act(self, obs): return int(self.m.predict(obs, deterministic=True)[0])


def load_sb3(algo, seed, models):
    from stable_baselines3 import DQN, PPO
    p = Path(models) / f"{algo}_seed{seed}.zip"
    return (PPO if algo.startswith("ppo") else DQN).load(p, device="cpu") if p.exists() else None


def get_detector(seed, n, models, policy, episodes=150, tag="", graph=None, train_regime=TRAINING):
    p = Path(models) / f"detector{tag}_seed{seed}.pkl"
    if p.exists(): return pickle.load(open(p, "rb"))
    X, y = collect_data(n, seed, episodes, policy, n_regime=train_regime, graph=graph)
    d = Detector(n, seed).fit(X, y); pickle.dump(d, open(p, "wb")); return d


def evaluate_seed(seed, n=8, models="models", regimes=None, criticality="ancestors", tag="", graph_name=None,
                  det_episodes=150, eval_seeds=EVAL_SEEDS, with_detector=True, suite="legacy"):
    su = SUITES[suite]; calib = su["calib"]
    regimes = regimes or su["regimes"]
    graph = None
    if graph_name:
        from .graphs import get_graph
        n, graph = get_graph(graph_name)
    pol = BootstrappedDQN.load(Path(models) / f"bootstrap{tag}_seed{seed}.pt")
    pol.norm_mode = "range" if suite == "persistent" else "capped"
    mk = lambda r=calib: MicroserviceEnvV2(n, 200, ALL_REGIMES[r], criticality_mode=criticality, fixed_graph=graph)
    theta_u = calibrate_theta_u(pol, mk, CAL_SEEDS, 85.0)
    det = get_detector(seed, n, models, pol, det_episodes, tag, graph, su["train"]) if with_detector else None
    learned = {k: load_sb3(k + tag, seed, models) for k in ("dqn", "dqn_penalty", "ppo", "ppo_lag")}
    out = {"seed": seed, "theta_u": theta_u, "regimes": {}}
    for reg in regimes:
        env = mk(reg)
        fb = lambda e: ConservativeFallback(n, e.topology)
        F = {
            "random": lambda e: RandomAgent(e.action_space.n, 0),
            "always_noop": lambda e: NoopAgent(),
            "rule_based": lambda e: RuleBasedAgent(n),
            "always_fallback": fb,
            "bootstrap": lambda e: EnsembleAgent(pol),
            "local_shield": lambda e: LocalShield(EnsembleAgent(pol), n, fb(e)),
            "cascade_shield": lambda e: CascadeShield(EnsembleAgent(pol), n, e.topology, fb(e)),
            "aegis_full": lambda e: GatedAgent(pol, e.topology, UncertaintyTrigger(theta_u, 0.5)),
            "aegis_no_graph": lambda e: GatedAgent(pol, e.topology, UncertaintyTrigger(theta_u, None)),
            "br_only": lambda e: GatedAgent(pol, e.topology, BRTrigger(0.5)),
            "oracle_gate": lambda e: GatedAgent(pol, e.topology, OracleTrigger(e)),
        }
        for k, m in learned.items():
            if m is not None: F[k] = (lambda e, m=m: SB3Agent(m))
        if det is not None:
            F["detector_gate"] = lambda e: GatedAgent(pol, e.topology, DetectorTrigger(det, 0.5, 0.5))
            F["detector_nobr"] = lambda e: GatedAgent(pol, e.topology, DetectorTrigger(det, 0.5, None))
        res = {k: run_agent(env, f, eval_seeds) for k, f in F.items()}
        # random gates at each gate's *measured* override rate in this regime and seed
        for gate, key in (("aegis_full", "rand_match_aegis"), ("detector_gate", "rand_match_detector"), ("detector_nobr", "rand_match_detnobr")):
            if gate in res:
                p = res[gate]["override_rate"]
                res[key] = run_agent(env, lambda e, p=p: GatedAgent(pol, e.topology, RandomTrigger(p, 0)), eval_seeds)
        out["regimes"][reg] = res
    return out
