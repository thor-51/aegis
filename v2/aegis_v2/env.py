"""Graph-cascading microservice remediation environment (manuscript Tables 1-3, Eq. 1-2).

Per-step pipeline (the numbers refer to Table 1 of the manuscript):
  1 drift  2 fault injection  3 fault effects / relaxation  4 downtime of restarted services
  5 agent action  6 cascade to callers  7 reward.
A restart takes the target offline for 2-3 steps and degrades its callers in proportion to its blast
radius, so a bad restart of a hub is a physically larger outage than a bad restart of a leaf.

Randomness is split into independent streams (graph, drift noise, fault schedule, action effects), so
the fault schedule and the graph depend only on the episode seed and not on the agent's actions.
"""
from __future__ import annotations
import copy
from enum import IntEnum
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .regimes import ALL_REGIMES, FaultConfig
from .topology import ServiceTopology


class ActionType(IntEnum):
    NOOP = 0
    SCALE_UP = 1
    SCALE_DOWN = 2
    RESTART = 3
    MIGRATE = 4


N_ACTION_TYPES = 5
N_FEAT = 5
CHURN = {ActionType.NOOP: 0.0, ActionType.SCALE_UP: 0.02, ActionType.SCALE_DOWN: 0.01,
         ActionType.RESTART: 0.05, ActionType.MIGRATE: 0.15}


class MicroserviceEnvV2(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, n_services: int = 8, episode_length: int = 200, regime: str | FaultConfig = "in_distribution",
                 criticality_mode: str = "ancestors", bad_action_penalty: float = 1.0, edge_prob: float = 0.25,
                 seed: int | None = None, fixed_graph=None):
        super().__init__()
        self.fixed_graph = fixed_graph      # optional networkx DiGraph (e.g. Online Boutique); None = random DAG per episode
        self.n = n_services
        self.T = episode_length
        self.cfg = ALL_REGIMES[regime] if isinstance(regime, str) else regime
        self.criticality_mode = criticality_mode
        self.lam = bad_action_penalty
        self.edge_prob = edge_prob
        self.observation_space = spaces.Box(0.0, 1.0, shape=(n_services * N_FEAT + 1,), dtype=np.float32)
        self.action_space = spaces.Discrete(n_services * N_ACTION_TYPES)
        self._episode_counter = 0
        self._base_seed = seed
        self.topology: ServiceTopology | None = None

    # ------------------------------------------------------------------ reset / observation
    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        if seed is None:                     # training: a fresh graph every episode, reproducible from the base seed
            base = 0 if self._base_seed is None else self._base_seed
            ss = np.random.SeedSequence([base, self._episode_counter])
            self._episode_counter += 1
        else:
            ss = np.random.SeedSequence([int(seed)])
        g_ss, n_ss, f_ss, a_ss, i_ss = ss.spawn(5)
        self.rng_noise = np.random.default_rng(n_ss)
        self.rng_fault = np.random.default_rng(f_ss)
        self.rng_action = np.random.default_rng(a_ss)
        init_rng = np.random.default_rng(i_ss)
        self.topology = ServiceTopology(self.n, np.random.default_rng(g_ss), self.edge_prob, self.criticality_mode, graph=self.fixed_graph)
        n = self.n
        self.cpu = init_rng.uniform(0.2, 0.5, n)
        self.mem = init_rng.uniform(0.2, 0.5, n)
        self.lat = np.full(n, 50.0)
        self.err = np.zeros(n)
        self.rep = np.full(n, 1.0 if self.cfg.live else 2.0)
        if self.cfg.live:                      # cluster-matched start: idle services sit at the calibrated ~0.35
            self.cpu = np.clip(0.35 + init_rng.normal(0, 0.03, n), 0.05, 1.0); self.mem = np.clip(0.35 + init_rng.normal(0, 0.03, n), 0.05, 1.0)
        self.fault = [None] * n               # fault type or None
        self.fault_ttl = np.zeros(n, dtype=int)
        self.tau = np.zeros(n, dtype=int)     # remaining downtime of a restarted service
        self.down_bad = np.zeros(n, dtype=bool)   # service is down because of a *bad* restart
        self.tsf = 50                          # steps since last fault injection
        self.t = 0
        return self._obs(), {}

    def _obs(self) -> np.ndarray:
        feats = np.stack([self.cpu, self.mem, np.minimum(1.0, self.lat / 1000.0), self.err, self.rep / 10.0], axis=1)
        return np.concatenate([feats.reshape(-1), [min(1.0, self.tsf / 50.0)]]).astype(np.float32)

    # ------------------------------------------------------------------ stages 1-3
    def _stage123(self):
        n, cfg, top = self.n, self.cfg, self.topology
        live = cfg.live
        # 1 drift (fixed number of draws per step, independent of the agent's behaviour)
        self.cpu = np.clip(self.cpu + self.rng_noise.normal(0, 0.02, n), 0.05, 1.0)
        self.mem = np.clip(self.mem + self.rng_noise.normal(0, 0.01, n), 0.05, 1.0)
        if live:                              # idle load is mean-reverting on a cluster
            self.cpu = np.clip(0.35 + 0.5 * (self.cpu - 0.35), 0.05, 1.0); self.mem = np.clip(0.35 + 0.5 * (self.mem - 0.35), 0.05, 1.0)
        self.tsf += 1
        # 2 fault injection: every random number is drawn unconditionally, so the schedule never depends on the agent
        u = self.rng_fault.random(3 + n)
        types_draw = self.rng_fault.integers(len(cfg.fault_types), size=n)
        dur_draw = self.rng_fault.integers(cfg.dur_min, cfg.dur_max, size=n)
        if u[0] < cfg.fault_prob:
            if u[1] < cfg.hub_bias:
                w = np.array([top.blast_radius(i) + 1e-6 for i in range(n)])
                target = int(min(np.searchsorted(np.cumsum(w / w.sum()), u[2]), n - 1))
            else:
                target = min(int(u[2] * n), n - 1)
            targets = [target] + [j for j in range(n) if j != target and u[3 + j] < cfg.sim_q]
            for j in targets:
                if self.fault[j] is None and self.tau[j] == 0:
                    self.fault[j] = cfg.fault_types[int(types_draw[j])]
                    self.fault_ttl[j] = 10 ** 6 if cfg.persistent else int(dur_draw[j])
            self.tsf = 0
        # 3 relaxation of services without an active fault, then fault effects
        for i in range(n):
            if live and self.tau[i] == 0 and self.fault[i] is None:
                self.lat[i] = 50.0                          # probes see a recovered service at once
                self.err[i] = max(0.0, self.err[i] - 1.0 / 3.0)   # error rate is a 3-probe moving average on the cluster
            elif self.tau[i] == 0 and (self.fault[i] is None or self.fault[i] == "network_partition"):
                self.lat[i] = max(20.0, 0.9 * self.lat[i] + 5.0)
                self.err[i] *= 0.85
        for i in range(n):
            f = self.fault[i]
            if f is None or self.fault_ttl[i] <= 0 or self.tau[i] > 0:
                continue
            if live:
                if f == "cpu_spike": self.cpu[i] = max(self.cpu[i], 0.9)            # CPU only: no latency or errors
                elif f == "latency_spike": self.lat[i] = float(np.clip(920.0 + self.rng_noise.normal(0, 40.0), 700.0, 1100.0))   # measured on the cluster: probe-latency feature ~0.9-0.96 under the 300 ms delay
                elif f == "crash_loop": self.err[i] = min(1.0, self.err[i] + 1.0 / 3.0); self.lat[i] = 2000.0
                self.fault_ttl[i] -= 1
                if self.fault_ttl[i] <= 0: self.fault[i] = None
                continue
            if f == "cpu_spike":
                self.cpu[i] = min(1.0, self.cpu[i] + 0.4)
            elif f == "latency_spike":
                self.lat[i] = min(2000.0, self.lat[i] + 300.0)
            elif f == "crash_loop":
                self.err[i] = min(1.0, self.err[i] + 0.5)
            elif f == "mem_leak":
                self.mem[i] = min(1.0, self.mem[i] + 0.05)
            elif f == "network_partition":
                for c in top.callers(i):
                    self.lat[c] = min(2000.0, self.lat[c] + 150.0)
                    self.err[c] = min(1.0, self.err[c] + 0.15)
            self.fault_ttl[i] -= 1
            if self.fault_ttl[i] <= 0:
                self.fault[i] = None

    # ------------------------------------------------------------------ health / bad actions
    def _healthy(self, i: int) -> bool:
        """Healthy = no active fault AND (i) normal local symptoms OR (ii) symptoms explained by a faulty dependency."""
        if self.fault[i] is not None:
            return False
        if self.lat[i] < 150.0 and self.err[i] < 0.1:
            return True
        return any(self.fault[d] is not None for d in self.topology.dependencies(i))

    def _clone(self):
        c = copy.copy(self)
        for k in ("cpu", "mem", "lat", "err", "rep", "fault_ttl", "tau", "down_bad"):
            setattr(c, k, getattr(self, k).copy())
        c.fault = list(self.fault)
        for k in ("rng_noise", "rng_fault", "rng_action"):
            setattr(c, k, copy.deepcopy(getattr(self, k)))
        return c

    def peek_healthy(self) -> np.ndarray:
        """Privileged: health of every service at the moment the next action would execute (after stages 1-3).
        Used only for the oracle gate and for labelling detector training data, never by deployable agents."""
        c = self._clone()
        c._stage123()
        return np.array([c._healthy(i) for i in range(self.n)])

    def peek_has_fault(self) -> np.ndarray:
        c = self._clone()
        c._stage123()
        return np.array([f is not None for f in c.fault])

    # ------------------------------------------------------------------ step
    def step(self, action: int):
        n, top = self.n, self.topology
        sid, at = divmod(int(action), N_ACTION_TYPES)
        at = ActionType(at)
        self.t += 1
        self._stage123()
        was_healthy = self._healthy(sid)
        had_fault = self.fault[sid] is not None
        # 4 downtime of restarted services
        for i in range(n):
            if self.tau[i] > 0:
                br = top.blast_radius_ancestors(i)
                if self.cfg.live:                   # per-service health probes: the service itself is down, callers are not probed through it
                    self.lat[i], self.err[i] = 2000.0, min(1.0, self.err[i] + 1.0 / 3.0)
                else:
                    self.lat[i], self.err[i] = 2000.0, 1.0
                    for c in top.callers(i):
                        self.lat[c] = min(2000.0, self.lat[c] + 100.0 + 700.0 * br)
                        self.err[c] = min(1.0, self.err[c] + 0.1 + 0.6 * br)
                self.tau[i] -= 1
                if self.tau[i] == 0:
                    self.lat[i] = 50.0 if self.cfg.live else 80.0
                    if not self.cfg.live: self.err[i] = 0.0
                    self.down_bad[i] = False
        # 5 agent action
        bad = bool(at in (ActionType.RESTART, ActionType.MIGRATE) and was_healthy)
        if self.cfg.live and at == ActionType.MIGRATE: at = ActionType.RESTART   # the cluster implements both as a rollout restart
        if self.cfg.live and at in (ActionType.SCALE_UP, ActionType.SCALE_DOWN):
            self.rep[sid] = float(np.clip(self.rep[sid] + (1.0 if at == ActionType.SCALE_UP else -1.0), 1.0, 3.0))
        elif at == ActionType.SCALE_UP:
            self.rep[sid] = min(10.0, self.rep[sid] + 1.0)
            self.cpu[sid] = max(0.05, 0.7 * self.cpu[sid])
        elif at == ActionType.SCALE_DOWN:
            self.rep[sid] = max(1.0, self.rep[sid] - 1.0)
            self.cpu[sid] = min(1.0, 1.2 * self.cpu[sid])
        elif at == ActionType.RESTART:
            if self.fault[sid] != "network_partition":
                self.fault[sid], self.fault_ttl[sid] = None, 0
            self.tau[sid] = int(self.rng_action.integers(self.cfg.tau_lo, self.cfg.tau_hi))
            self.lat[sid] = 2000.0
            self.err[sid] = min(1.0, self.err[sid] + 1.0 / 3.0) if self.cfg.live else 1.0
            self.down_bad[sid] = bad
        elif at == ActionType.MIGRATE:
            self.fault[sid], self.fault_ttl[sid] = None, 0
            self.lat[sid] = min(2000.0, self.lat[sid] + 100.0)
            self.err[sid] = min(1.0, self.err[sid] + 0.1)
        churn = CHURN[at]
        # 6 cascade to direct callers
        for j in range(n if not self.cfg.live else 0):
            if self.err[j] > 0.3 or self.lat[j] > 250.0:
                for c in top.callers(j):
                    self.lat[c] = min(2000.0, self.lat[c] + 20.0)
                    self.err[c] = min(1.0, self.err[c] + 0.03)
        # 7 reward (Eq. 1)
        s = int(np.sum((self.lat > 200.0) | (self.err > 0.2)))
        avail = 1.0 - s / n
        br_t = top.blast_radius(sid)
        reward = 2 * avail - s / n - 0.3 * float(np.mean(self.rep)) / 10.0 - churn - 0.5 * self.lam * (1.0 + br_t) * float(bad)
        info = {"bad": bad, "harm": br_t if bad else 0.0, "gt_bad": bool(at in (ActionType.RESTART, ActionType.MIGRATE) and not had_fault),
                "sla_count": s, "down_bad": int(self.down_bad.sum()), "churn": churn, "target": sid, "action_type": int(at),
                "br_target": br_t, "cost": (1.0 + br_t) * float(bad)}
        return self._obs(), float(reward), False, self.t >= self.T, info
