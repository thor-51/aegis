"""Training of all learners. One (algorithm, seed) pair per task; tasks run in parallel with --workers.

  python -m aegis_v2.train --algos bootstrap dqn dqn_penalty ppo ppo_lag --seeds 0 1 2 --steps 150000 --workers 4
Every training episode uses a fresh random call graph (the env draws it from the training seed and an episode counter).
"""
from __future__ import annotations
import argparse, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gymnasium as gym
import numpy as np
from .env import MicroserviceEnvV2
from .regimes import TRAINING, SUITES


def make_env(n, seed, penalty=1.0, graph=None, regime=TRAINING):
    return MicroserviceEnvV2(n, 200, regime, bad_action_penalty=penalty, seed=seed, fixed_graph=graph)


class LagWrapper(gym.Wrapper):
    """Reward-Lagrangian wrapper: r' = r - lambda * cost, with cost = (1 + BR) per bad action (explicit penalty switched off)."""
    def __init__(self, env, lam_ref):
        super().__init__(env); self.lam_ref, self.ep_cost, self.done_costs = lam_ref, 0.0, []
    def reset(self, **kw): self.ep_cost = 0.0; return self.env.reset(**kw)
    def step(self, a):
        o, r, te, tr, info = self.env.step(a)
        self.ep_cost += info["cost"]
        if te or tr: self.done_costs.append(self.ep_cost)
        return o, r - self.lam_ref[0] * info["cost"], te, tr, info


def _train(task):
    algo, seed, steps, n, out, extra = task
    tag = extra.get("tag", "")
    reg = SUITES[extra.get("suite", "legacy")]["train"]
    if extra.get("tau"):
        from dataclasses import replace
        reg = replace(reg, tau_lo=extra["tau"][0], tau_hi=extra["tau"][1])
    graph = None
    if extra.get("graph"):
        from .graphs import get_graph
        n, graph = get_graph(extra["graph"])
    import torch; torch.set_num_threads(1)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if algo.startswith("bootstrap"):
        path = out / f"{algo}{tag}_seed{seed}.pt"
        if path.exists(): return str(path), 0.0
        from .ensemble import BootstrappedDQN
        env = make_env(n, seed, graph=graph, regime=reg)
        m = BootstrappedDQN(env.observation_space.shape[0], env.action_space.n, n_heads=extra.get("K", 8),
                            shared_trunk=extra.get("shared", True), seed=seed)
        m.learn(env, steps); m.save(path)
    else:
        path = out / f"{algo}{tag}_seed{seed}.zip"
        if path.exists(): return str(path), 0.0
        from stable_baselines3 import DQN, PPO
        from stable_baselines3.common.callbacks import BaseCallback
        if algo in ("dqn", "dqn_penalty"):
            env = make_env(n, seed, 3.0 if algo == "dqn_penalty" else 1.0, graph, reg)
            model = DQN("MlpPolicy", env, learning_rate=1e-3, buffer_size=50_000, learning_starts=1000, batch_size=64, gamma=0.99,
                        train_freq=4, target_update_interval=500, exploration_fraction=0.3, exploration_final_eps=0.05, seed=seed, verbose=0, device="cpu")
        elif algo == "ppo":
            env = make_env(n, seed, graph=graph, regime=reg)
            model = PPO("MlpPolicy", env, seed=seed, verbose=0, device="cpu")
        elif algo == "ppo_lag":
            lam = [extra.get("lam0", 0.5)]
            env = LagWrapper(make_env(n, seed, 0.0, graph, reg), lam)
            eta, limit = extra.get("eta", 0.05), extra.get("cost_limit", 1.0)
            class Lam(BaseCallback):
                def _on_step(self): return True
                def _on_rollout_end(self):
                    c = env.done_costs
                    if c:
                        lam[0] = max(0.0, lam[0] + eta * (float(np.mean(c)) - limit)); env.done_costs = []
            model = PPO("MlpPolicy", env, seed=seed, verbose=0, device="cpu")
            model.learn(steps, callback=Lam()); model.save(path); return str(path), time.time() - t0
        else:
            raise ValueError(algo)
        model.learn(steps); model.save(path)
    return str(path), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algos", nargs="+", default=["bootstrap", "dqn", "dqn_penalty", "ppo"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(30)))
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--models", default="models")
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--independent-trunk", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for all model names, e.g. _k16")
    ap.add_argument("--suite", default="legacy", choices=list(SUITES), help="training fault distribution: legacy (self-expiring faults) or persistent")
    ap.add_argument("--graph", default=None, choices=[None, "online_boutique", "sock_shop"], help="train on a fixed benchmark call graph")
    ap.add_argument("--tau", type=int, nargs=2, default=None, metavar=("LO", "HI"), help="restart downtime U{LO..HI-1} steps (suite live)")
    ap.add_argument("--cost-limit", type=float, default=1.0, help="PPO-Lagrangian cost limit per episode")
    ap.add_argument("--eta", type=float, default=0.05, help="PPO-Lagrangian multiplier step size")
    a = ap.parse_args()
    extra = {"K": a.heads, "shared": not a.independent_trunk, "tag": a.tag, "suite": a.suite, "graph": a.graph, "tau": a.tau, "cost_limit": a.cost_limit, "eta": a.eta}
    tasks = [(al, s, a.steps, a.n, a.models, extra) for al in a.algos for s in a.seeds]
    with ProcessPoolExecutor(a.workers) as ex:
        for path, dt in ex.map(_train, tasks):
            print(f"{path}  {dt:6.0f}s", flush=True)


if __name__ == "__main__":
    main()
