"""Is the PPO-Lagrangian baseline strong because it is good, or weak/strong because it was untuned?
Trains are done by run_stage3.sh (configs identified by a tag). Here every config is scored on VALIDATION episodes
(seeds 30000+) and on evaluation episodes; the config is chosen on validation reward only.
  PYTHONPATH=. python scripts/tune_ppo_lag.py --configs "" _c0.25_e0.02 ... --seeds 0 1 2 3 4 5 6 7 8 9 --models models --regimes in_distribution high_rate simultaneous hub_targeted
"""
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from aegis_v2.env import MicroserviceEnvV2
from aegis_v2.evalkit import SB3Agent, load_sb3, EVAL_SEEDS
from aegis_v2.regimes import ALL_REGIMES
from aegis_v2.rollout import run_agent
VAL_SEEDS = [30_000 + i for i in range(10)]

def one(a):
    seed, tags, models, n, regimes = a
    import torch; torch.set_num_threads(1)
    out = {}
    for tag in tags:
        m = load_sb3("ppo_lag" + tag, seed, models)
        if m is None: continue
        out[tag] = {"val": {}, "eval": {}}
        for reg in regimes:
            env = MicroserviceEnvV2(n, 200, ALL_REGIMES[reg])
            out[tag]["val"][reg] = run_agent(env, lambda e: SB3Agent(m), VAL_SEEDS)
            out[tag]["eval"][reg] = run_agent(env, lambda e: SB3Agent(m), EVAL_SEEDS)
    return seed, out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=[""]); ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--models", default="models"); ap.add_argument("--n", type=int, default=8); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--regimes", nargs="+", default=["in_distribution", "high_rate", "simultaneous", "hub_targeted"])
    ap.add_argument("--out", default="results_v2/ppo_lag_tuning.json")
    a = ap.parse_args(); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex: res = dict(ex.map(one, [(s, a.configs, a.models, a.n, a.regimes) for s in a.seeds]))
    rows = []
    for tag in a.configs:
        rs = [res[s][tag] for s in res if tag in res[s]]
        if not rs: continue
        mv = lambda part, k: float(np.mean([r[part][g][k] for r in rs for g in a.regimes]))
        rows.append((tag or "(default: c1.0_e0.05)", len(rs), mv("val", "reward_per_step"), mv("eval", "reward_per_step"), mv("eval", "harm"), mv("eval", "availability")))
    print(f"{'config':26s}{'seeds':>6s}{'val reward':>12s}{'eval reward':>13s}{'eval harm':>11s}{'eval avail':>12s}")
    for r in rows: print(f"{r[0]:26s}{r[1]:6d}{r[2]:12.4f}{r[3]:13.4f}{r[4]:11.3f}{r[5]:12.4f}")
    best = max(rows, key=lambda r: r[2]); print(f"\nchosen on VALIDATION reward: {best[0]}")
    json.dump({"rows": rows, "chosen": best[0], "per_seed": res}, open(a.out, "w"), indent=1)
