"""Stress ladder: find the 'combined-moderate' regime in which agents can actually recover.

Decision rule (fixed BEFORE looking at the results, report it in the paper): choose the first rung of the ladder
(cm1 -> cm4) at which ALL of these hold, averaged over the ladder seeds:
  (a) the best agent's availability >= 0.60,
  (b) the share of episodes that end in an unresolved outage is < 0.80 for the best agent,
  (c) the ungated ensemble still commits harm >= 0.5 per episode, so a gate has room to help,
  (d) the best non-NOOP agent beats the do-nothing agent on reward per step by >= 0.02, i.e. remediation has real value there.
If no rung qualifies, the script says so; do not pick one by hand without saying how in the paper.

  PYTHONPATH=. python scripts/find_moderate_regime.py --seeds 0 1 2 3 4 5 6 7 8 9 --models models --workers 6
"""
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from aegis_v2.agents import ConservativeFallback, CascadeShield, NoopAgent
from aegis_v2.ensemble import BootstrappedDQN, EnsembleAgent
from aegis_v2.env import MicroserviceEnvV2
from aegis_v2.evalkit import SB3Agent, load_sb3, EVAL_SEEDS
from aegis_v2.regimes import ALL_REGIMES
from aegis_v2.rollout import run_agent

RUNGS = ["in_distribution", "high_rate", "cm1", "cm2", "cm3", "cm4", "worst_case"]
KEYS = ["harm", "availability", "outage_share", "reward_per_step", "unresolved"]

def one(a):
    seed, models, n, eps = a
    import torch; torch.set_num_threads(1)
    pol = BootstrappedDQN.load(Path(models) / f"bootstrap_seed{seed}.pt")
    ppo, lag = load_sb3("ppo", seed, models), load_sb3("ppo_lag", seed, models)
    out = {}
    for reg in RUNGS:
        env = MicroserviceEnvV2(n, 200, ALL_REGIMES[reg]); fb = lambda e: ConservativeFallback(n, e.topology)
        F = {"always_noop": lambda e: NoopAgent(), "always_fallback": fb, "bootstrap": lambda e: EnsembleAgent(pol), "cascade_shield": lambda e: CascadeShield(EnsembleAgent(pol), n, e.topology, fb(e))}
        if ppo is not None: F["ppo"] = lambda e: SB3Agent(ppo)
        if lag is not None: F["ppo_lag"] = lambda e: SB3Agent(lag)
        out[reg] = {k: run_agent(env, f, EVAL_SEEDS[:eps]) for k, f in F.items()}
    return seed, out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10))); ap.add_argument("--models", default="models")
    ap.add_argument("--n", type=int, default=8); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eps", type=int, default=20); ap.add_argument("--out", default="results_v2/ladder.json")
    a = ap.parse_args(); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        res = dict(ex.map(one, [(s, a.models, a.n, a.eps) for s in a.seeds]))
    agents = list(next(iter(res.values()))[RUNGS[0]])
    mean = {r: {g: {k: float(np.mean([res[s][r][g][k] for s in res])) for k in KEYS} for g in agents} for r in RUNGS}
    for r in RUNGS:
        print(f"\n{r}   (fault_prob={ALL_REGIMES[r].fault_prob}, dur={ALL_REGIMES[r].dur_min}-{ALL_REGIMES[r].dur_max}, hub={ALL_REGIMES[r].hub_bias}, sim={ALL_REGIMES[r].sim_q})")
        print(f"  {'agent':16s}{'harm':>8s}{'avail':>8s}{'outage':>8s}{'reward':>8s}{'unres.':>8s}")
        for g in agents: m = mean[r][g]; print(f"  {g:16s}{m['harm']:8.2f}{m['availability']:8.3f}{m['outage_share']:8.3f}{m['reward_per_step']:8.3f}{m['unresolved']:8.2f}")
    chosen = None
    for r in ("cm1", "cm2", "cm3", "cm4"):
        best_av = max(mean[r][g]["availability"] for g in agents); best_un = min(mean[r][g]["unresolved"] for g in agents)
        gain = max(mean[r][g]["reward_per_step"] for g in agents if g != "always_noop") - mean[r]["always_noop"]["reward_per_step"]
        ok = best_av >= 0.60 and best_un < 0.80 and mean[r]["bootstrap"]["harm"] >= 0.5 and gain >= 0.02
        print(f"rule check {r}: best availability {best_av:.3f}, best unresolved {best_un:.2f}, bootstrap harm {mean[r]['bootstrap']['harm']:.2f}, best-agent reward gain over do-nothing {gain:+.3f} -> {'PASS' if ok else 'fail'}")
        if ok and chosen is None: chosen = r
    print(f"\nSELECTED combined-moderate regime: {chosen}" if chosen else "\nNo rung satisfies the rule: tell me and we will design a milder ladder.")
    json.dump({"mean": mean, "selected": chosen, "per_seed": res}, open(a.out, "w"), indent=1)
