import numpy as np
from aegis_v2.env import MicroserviceEnvV2, ActionType, N_ACTION_TYPES
from aegis_v2.regimes import FaultConfig
from aegis_v2.rollout import episode_metrics
import networkx as nx

NOFAULT = FaultConfig(fault_prob=0.0)

def act(i, t): return i * N_ACTION_TYPES + int(t)

def test_graph_dag_blast_radius_and_hubs():
    hub_frac = []
    for s in range(60):
        env = MicroserviceEnvV2(8, regime=NOFAULT); env.reset(seed=s)
        top = env.topology
        assert nx.is_directed_acyclic_graph(top.graph)
        br = [top.blast_radius(v) for v in range(8)]
        assert all(0 <= b <= 1 for b in br)
        hub_frac.append(max(br) > 0.5)
    assert np.mean(hub_frac) > 0.8          # most graphs contain a hub (BR > 0.5), so the gate can fire

def test_new_graph_per_episode_but_reproducible():
    env = MicroserviceEnvV2(8, seed=3)
    env.reset(); g1 = sorted(env.topology.graph.edges())
    env.reset(); g2 = sorted(env.topology.graph.edges())
    env2 = MicroserviceEnvV2(8, seed=3)
    env2.reset(); h1 = sorted(env2.topology.graph.edges())
    assert g1 != g2 and g1 == h1

def test_fault_schedule_independent_of_actions():
    def sched(policy):
        env = MicroserviceEnvV2(8, regime="high_rate"); env.reset(seed=11); out = []
        for t in range(100):
            env.step(policy(t)); out.append(env.tsf)
        return out
    assert sched(lambda t: 0) == sched(lambda t: act(t % 8, ActionType.RESTART))

def test_bad_action_labels():
    env = MicroserviceEnvV2(8, regime=NOFAULT); env.reset(seed=1)
    _, _, _, _, info = env.step(act(0, ActionType.RESTART))
    assert info["bad"] and info["gt_bad"] and info["harm"] == env.topology.blast_radius(0)
    env = MicroserviceEnvV2(8, regime=NOFAULT); env.reset(seed=1)
    env.fault[2], env.fault_ttl[2], env.err[2] = "crash_loop", 50, 0.6
    _, _, _, _, info = env.step(act(2, ActionType.RESTART))
    assert not info["bad"] and not info["gt_bad"]
    # clause (ii): a symptomatic caller of a faulty service is "healthy", so restarting it is a cascading misdiagnosis
    env = MicroserviceEnvV2(8, regime=NOFAULT); env.reset(seed=4)
    v = next(v for v in range(8) if env.topology.dependencies(v))
    d = env.topology.dependencies(v)[0]
    env.fault[d], env.fault_ttl[d] = "latency_spike", 50
    env.err[v], env.lat[v] = 0.5, 400.0
    _, _, _, _, info = env.step(act(v, ActionType.RESTART))
    assert info["bad"] and info["gt_bad"]

def test_restart_downtime_and_caller_degradation():
    for seed in range(40):
        env = MicroserviceEnvV2(8, regime=NOFAULT); env.reset(seed=seed)
        hubs = [v for v in range(8) if len(env.topology.callers(v)) >= 2]
        if hubs: break
    h = hubs[0]
    _, _, _, _, info = env.step(act(h, ActionType.RESTART))
    assert env.lat[h] == 2000 and env.err[h] == 1.0 and env.tau[h] in (2, 3) and info["down_bad"] == 1
    down_steps = 1
    max_caller_lat = 0.0
    for _ in range(4):
        env.step(0)
        max_caller_lat = max(max_caller_lat, max(env.lat[c] for c in env.topology.callers(h)))
        down_steps += int(env.tau[h] > 0 or env.lat[h] >= 2000)
    assert max_caller_lat > 150.0                    # callers are degraded in proportion to the blast radius
    assert env.lat[h] < 200                          # the service has come back up
    assert 2 <= down_steps <= 4

def test_bigger_blast_radius_means_bigger_outage():
    def lost(seed, pick):
        env = MicroserviceEnvV2(8, regime=NOFAULT); env.reset(seed=seed)
        v = pick(env); total = 0
        env.step(act(v, ActionType.RESTART))
        for _ in range(6):
            _, _, _, _, info = env.step(0); total += info["sla_count"]
        return total
    big = [lost(s, lambda e: max(range(8), key=e.topology.blast_radius_ancestors)) for s in range(30)]
    small = [lost(s, lambda e: min(range(8), key=e.topology.blast_radius_ancestors)) for s in range(30)]
    assert np.mean(big) > np.mean(small)

def test_outage_metrics_censoring():
    logs = {"harm": [0] * 10, "bad": [0] * 10, "gt_bad": [0] * 10, "reward": [0] * 10, "down_bad": [0] * 10, "churn": [0] * 10,
            "sla": [0, 1, 1, 0, 0, 2, 0, 0, 1, 1]}
    m = episode_metrics(logs, 8, 10)
    assert m["mttr"] == 1.5 and m["unresolved"] == 1.0 and abs(m["outage_share"] - 0.5) < 1e-9
    logs["sla"] = [1] * 10
    m = episode_metrics(logs, 8, 10)
    assert np.isnan(m["mttr"]) and m["unresolved"] == 1.0

def test_peek_matches_actual_health():
    env = MicroserviceEnvV2(8, regime="high_rate"); env.reset(seed=5)
    for t in range(60):
        peek = env.peek_healthy()
        a = act(t % 8, ActionType.RESTART)
        _, _, _, _, info = env.step(a)
        assert info["bad"] == bool(peek[t % 8])


def test_persistent_faults_do_not_expire_and_restart_clears_them():
    from aegis_v2.regimes import PERSIST_REGIMES
    env = MicroserviceEnvV2(8, 200, PERSIST_REGIMES["persist_high_rate"])
    env.reset(seed=3)
    for _ in range(150): env.step(0)                         # do nothing: faults accumulate and stay
    active = [i for i in range(8) if env.fault[i] is not None]
    assert len(active) >= 2 and all(env.fault_ttl[i] > 1000 for i in active)
    i = next(j for j in active if env.fault[j] != "network_partition")
    env.step(i * 5 + 3)                                      # RESTART removes it
    assert env.fault[i] is None


def test_persistent_fault_schedule_is_action_independent():
    from aegis_v2.regimes import PERSIST_REGIMES
    cfg = PERSIST_REGIMES["persist_combined"]
    def schedule(actions):
        env = MicroserviceEnvV2(8, 200, cfg); env.reset(seed=11); out = []
        for a in actions:
            env.step(a); out.append(env.tsf)
        return out
    assert schedule([0] * 60) == schedule([3] * 60)          # time-since-injection only depends on the seed
