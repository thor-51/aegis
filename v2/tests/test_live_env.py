import numpy as np
from aegis_v2.env import MicroserviceEnvV2, ActionType
from aegis_v2.graphs import get_graph
from aegis_v2.regimes import LIVE_TRAIN, ALL_REGIMES, REGIMES, PERSIST_REGIMES

def mk(): n, g = get_graph("online_boutique"); return n, MicroserviceEnvV2(n, 200, LIVE_TRAIN, fixed_graph=g)

def test_default_regimes_not_live():
    assert not any(c.live for k, c in ALL_REGIMES.items() if k != "live_train")

def test_live_faults_and_restart():
    n, env = mk(); env.reset(seed=1); env.fault[3] = "latency_spike"; env.fault_ttl[3] = 10 ** 6
    o, *_ = env.step(0); assert env.lat[3] > 1000 and env.rep.max() == 1.0
    assert env.lat[np.arange(n) != 3].max() < 150            # no cascade to other services
    env.step(3 * 5 + int(ActionType.RESTART))
    assert env.fault[3] is None and env.tau[3] >= 2
    for _ in range(8): env.step(0)
    assert env.lat[3] == 50.0 and env.err[3] < 0.1

def test_crash_error_ramps_like_moving_average():
    n, env = mk(); env.reset(seed=2); env.fault[1] = "crash_loop"; env.fault_ttl[1] = 10 ** 6
    errs = [env.step(0) and env.err[1] for _ in range(4)]
    assert errs[0] > 0.3 and errs[2] >= 0.99
