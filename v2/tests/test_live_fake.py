import sys, numpy as np
sys.path.insert(0, "scripts")
import live_run as L
from aegis_v2.agents import RandomAgent, ConservativeFallback
from aegis_v2.graphs import get_graph
from aegis_v2.topology import ServiceTopology

def _top():
    n, g = get_graph("online_boutique"); return n, ServiceTopology(n, np.random.default_rng(0), graph=g)

def test_schedule_is_shared_and_deterministic():
    assert L.schedule(3, 100, 0.05) == L.schedule(3, 100, 0.05)

def test_harness_counts_bad_actions_and_fallback_never_bad():
    n, top = _top()
    r = L.run_episode(RandomAgent(n * 5, 0), top, L.FakeBackend(0), L.schedule(0, 80, 0.08), 80, 0.0)
    assert r["rm_actions"] > 0 and r["bad_actions"] >= 0
    f = L.run_episode(ConservativeFallback(n, top), top, L.FakeBackend(0), L.schedule(0, 80, 0.08), 80, 0.0)
    assert f["bad_actions"] == 0
