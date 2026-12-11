"""Runtime gates: a trigger decides whether the proposed action is replaced by the conservative fallback."""
from __future__ import annotations
import numpy as np
from .agents import ConservativeFallback
from .env import ActionType, N_ACTION_TYPES

RM = (ActionType.RESTART, ActionType.MIGRATE)


class UncertaintyTrigger:
    """u(s) > theta_u, and BR(v) > theta_b when theta_b is not None (conjunctive gate); theta_b=None is uncertainty-only."""
    def __init__(self, theta_u, theta_b=0.5): self.tu, self.tb = theta_u, theta_b
    def __call__(self, c): return c["u"] > self.tu and (self.tb is None or c["br"] > self.tb)

class BRTrigger:
    def __init__(self, theta_b=0.5): self.tb = theta_b
    def __call__(self, c): return c["br"] > self.tb

class RandomTrigger:
    def __init__(self, p, seed=0): self.p, self.rng = p, np.random.default_rng(seed)
    def __call__(self, c): return bool(self.rng.random() < self.p)

class OracleTrigger:
    """Overrides exactly when the proposed RESTART/MIGRATE is bad (privileged reference)."""
    def __init__(self, env): self.env = env
    def __call__(self, c): return c["t"] in RM and bool(self.env.peek_healthy()[c["v"]])

class DetectorTrigger:
    def __init__(self, detector, theta_p=0.5, theta_b=0.5): self.det, self.tp, self.tb = detector, theta_p, theta_b
    def score(self, c): return self.det.proba(c["obs"], c["v"], c["t"]) if c["t"] in RM else 0.0
    def __call__(self, c):
        return c["t"] in RM and self.score(c) > self.tp and (self.tb is None or c["br"] > self.tb)

class ScoreTrigger:
    """Generic score > threshold (used by the matched-override-rate study); optional BR condition."""
    def __init__(self, score_fn, thr, theta_b=None): self.fn, self.thr, self.tb = score_fn, thr, theta_b
    def __call__(self, c): return self.fn(c) > self.thr and (self.tb is None or c["br"] > self.tb)


class GatedAgent:
    def __init__(self, policy, topology, trigger, fallback=None):
        self.policy, self.top, self.trigger = policy, topology, trigger
        self.fallback = fallback or ConservativeFallback(topology.n, topology)
        self.n_calls = self.n_overrides = 0

    def act(self, obs):
        a, u, _, _ = self.policy.uncertainty(obs)
        v, t = divmod(a, N_ACTION_TYPES)
        ctx = {"obs": obs, "a": a, "u": u, "v": v, "t": t, "br": self.top.blast_radius(v)}
        self.n_calls += 1
        if self.trigger(ctx):
            self.n_overrides += 1
            return int(self.fallback.act(obs))
        return a

    @property
    def override_rate(self): return self.n_overrides / self.n_calls if self.n_calls else 0.0


def calibrate_theta_u(policy, make_env, seeds, percentile=85.0):
    """theta_u = percentile of u over held-out calibration episodes (seeds disjoint from evaluation)."""
    us = []
    for s in seeds:
        env = make_env(); obs, _ = env.reset(seed=s)
        for _ in range(env.T):
            a, u, _, _ = policy.uncertainty(obs); us.append(u)
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc: break
    return float(np.percentile(us, percentile))
