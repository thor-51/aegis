"""Quick sanity run of the non-learning agents over all regimes (no training needed)."""
import numpy as np
from aegis_v2.env import MicroserviceEnvV2
from aegis_v2.agents import RandomAgent, RuleBasedAgent, ConservativeFallback, LocalShield, CascadeShield
from aegis_v2.regimes import REGIMES
from aegis_v2.rollout import run_agent

N = 8
EVAL = [10000 + i for i in range(20)]
AG = {
 "random": lambda e: RandomAgent(e.action_space.n, 0),
 "rule_based": lambda e: RuleBasedAgent(N),
 "always_fallback": lambda e: ConservativeFallback(N, e.topology),
 "random+local shield": lambda e: LocalShield(RandomAgent(e.action_space.n, 0), N, ConservativeFallback(N, e.topology)),
 "random+cascade shield": lambda e: CascadeShield(RandomAgent(e.action_space.n, 0), N, e.topology, ConservativeFallback(N, e.topology)),
}
print(f"{'regime':16s}" + "".join(f"{a:>24s}" for a in AG))
for reg in REGIMES:
    env = MicroserviceEnvV2(N, 200, reg)
    cells = []
    for name, f in AG.items():
        m = run_agent(env, f, EVAL)
        cells.append(f"H{m['harm']:6.2f} A{m['availability']:.3f} O{m['outage_share']:.2f}")
    print(f"{reg:16s}" + "".join(f"{c:>24s}" for c in cells))
