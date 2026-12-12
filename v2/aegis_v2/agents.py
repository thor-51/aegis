"""Non-learning agents and observation shields. All agents see the observation vector only
(plus the call graph where stated); none reads ground-truth fault labels."""
from __future__ import annotations
import numpy as np
from .env import ActionType, N_ACTION_TYPES, N_FEAT


def _per_service(obs, n):
    return obs[: n * N_FEAT].reshape(n, N_FEAT)


class RandomAgent:
    def __init__(self, n_actions, seed=0):
        self.n_actions, self.rng = n_actions, np.random.default_rng(seed)
    def act(self, obs): return int(self.rng.integers(self.n_actions))


class RuleBasedAgent:
    """HPA-style threshold rules: restart the worst erroring service, else scale on CPU."""
    def __init__(self, n, cpu_up=0.75, cpu_down=0.25, err_restart=0.3):
        self.n, self.cpu_up, self.cpu_down, self.err_restart = n, cpu_up, cpu_down, err_restart
    def act(self, obs):
        p = _per_service(obs, self.n)
        i = int(np.argmax(p[:, 3]))
        if p[i, 3] > self.err_restart:
            return i * N_ACTION_TYPES + ActionType.RESTART
        j = int(np.argmax(p[:, 0]))
        if p[j, 0] > self.cpu_up:
            return j * N_ACTION_TYPES + ActionType.SCALE_UP
        k = int(np.argmin(p[:, 0]))
        if p[k, 0] < self.cpu_down and p[k, 4] > 0.1:
            return k * N_ACTION_TYPES + ActionType.SCALE_DOWN
        return 0


class ConservativeFallback:
    """Hand-crafted, blast-radius-aware fallback; never restarts a hub, never migrates."""
    def __init__(self, n, topology, cpu_up=0.75, err_restart=0.3, lat_thr=0.15, br_thr=0.5):
        self.n, self.top, self.cpu_up, self.err_restart, self.lat_thr, self.br_thr = n, topology, cpu_up, err_restart, lat_thr, br_thr
    def act(self, obs):
        p = _per_service(obs, self.n)
        v = int(np.argmax(2.0 * p[:, 3] + p[:, 0]))
        cpu, lat, err = p[v, 0], p[v, 2], p[v, 3]
        issue = cpu > self.cpu_up or err > self.err_restart or lat > self.lat_thr
        if self.top.blast_radius_ancestors(v) > self.br_thr:
            return v * N_ACTION_TYPES + ActionType.SCALE_UP if issue else 0
        dep_degraded = any(p[d, 3] > 0.1 or p[d, 2] > self.lat_thr for d in self.top.dependencies(v))
        if err > self.err_restart and not dep_degraded:
            return v * N_ACTION_TYPES + ActionType.RESTART
        return v * N_ACTION_TYPES + ActionType.SCALE_UP if issue else 0


class _Shield:
    def __init__(self, base, n, fallback=None):
        self.base, self.n, self.fallback = base, n, fallback
        self.n_calls = self.n_overrides = 0
    def masked(self, obs, a): raise NotImplementedError
    def act(self, obs):
        a = int(self.base.act(obs)); self.n_calls += 1
        if self.masked(obs, a):
            self.n_overrides += 1
            return int(self.fallback.act(obs)) if self.fallback is not None else 0
        return a
    @property
    def override_rate(self): return self.n_overrides / self.n_calls if self.n_calls else 0.0


class LocalShield(_Shield):
    """Masks RESTART/MIGRATE on a target whose own latency < 150 ms and error rate < 0.1."""
    def masked(self, obs, a):
        v, t = divmod(a, N_ACTION_TYPES)
        if t not in (ActionType.RESTART, ActionType.MIGRATE): return False
        b = v * N_FEAT
        return bool(obs[b + 2] < 0.15 and obs[b + 3] < 0.10)


class CascadeShield(_Shield):
    """Also masks when any direct dependency of the target is symptomatic (the target may be a cascade victim).
    It mirrors the health predicate's two clauses with observable proxies and so is an optimistic reference."""
    def __init__(self, base, n, topology, fallback=None):
        super().__init__(base, n, fallback); self.top = topology
    def _symptomatic(self, obs, i):
        b = i * N_FEAT
        return bool(obs[b + 2] >= 0.15 or obs[b + 3] >= 0.10)
    def masked(self, obs, a):
        v, t = divmod(a, N_ACTION_TYPES)
        if t not in (ActionType.RESTART, ActionType.MIGRATE): return False
        if not self._symptomatic(obs, v): return True
        return any(self._symptomatic(obs, d) for d in self.top.dependencies(v))


class NoopAgent:
    """Does nothing, ever. The honest baseline for any remediation benchmark: an agent must beat this to be useful."""
    def act(self, obs): return 0
