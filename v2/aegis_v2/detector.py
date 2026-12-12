"""Supervised bad-action detector: p_bad(s, a) for RESTART / MIGRATE candidates.

Trained on labelled simulator outcomes logged under a mixture of random, rule-based and epsilon-greedy ensemble
behaviour on the training fault distribution. Features use the observation only (no graph, no BR, no fault labels).
"""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from .env import ActionType, N_ACTION_TYPES, N_FEAT, MicroserviceEnvV2
from .agents import RandomAgent, RuleBasedAgent
from .regimes import TRAINING

CAND_TYPES = (ActionType.RESTART, ActionType.MIGRATE)


def features(obs, n, v, t) -> np.ndarray:
    p = obs[: n * N_FEAT].reshape(n, N_FEAT)
    lat, err = p[:, 2], p[:, 3]
    others = np.arange(n) != v
    sym = ((lat >= 0.15) | (err >= 0.10)).mean()
    return np.concatenate([p[v], [1.0 if t == ActionType.RESTART else 0.0], [lat.max(), lat.mean(), err.max(), err.mean(), sym],
                           [lat[v] - lat[others].mean(), err[v] - err[others].mean()], [obs[-1]]]).astype(np.float32)


def collect_data(n, seed, episodes=150, policy=None, n_regime=TRAINING, graph=None):
    X, y = [], []
    for ep in range(episodes):
        env = MicroserviceEnvV2(n, 200, n_regime, fixed_graph=graph)
        obs, _ = env.reset(seed=50_000 + seed * 1000 + ep)
        mode = ep % 3
        rnd = RandomAgent(env.action_space.n, seed=ep); rule = RuleBasedAgent(n); rng = np.random.default_rng(ep)
        for _ in range(env.T):
            healthy = env.peek_healthy()                # label: a restart/migrate of v is bad iff v would be healthy
            for v in range(n):
                for t in CAND_TYPES:
                    X.append(features(obs, n, v, t)); y.append(int(healthy[v]))
            if mode == 0: a = rnd.act(obs)
            elif mode == 1: a = rule.act(obs)
            else: a = int(rng.integers(env.action_space.n)) if (policy is None or rng.random() < 0.2) else policy.act(obs)
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc: break
    return np.array(X), np.array(y)


class Detector:
    def __init__(self, n, seed=0):
        self.n = n
        self.clf = HistGradientBoostingClassifier(max_iter=200, random_state=seed)

    def fit(self, X, y): self.clf.fit(X, y); return self

    def proba(self, obs, v, t) -> float:
        return float(self.clf.predict_proba(features(obs, self.n, v, t).reshape(1, -1))[0, 1])
