"""Episode runner and episode-level metrics (harm, availability, outage share, MTTR, downtime, ...)."""
from __future__ import annotations
import numpy as np

METRICS = ["harm", "bad_actions", "gt_bad_actions", "reward_per_step", "availability", "outage_share",
           "mttr", "unresolved", "sla_rate", "down_steps", "intervention_cost", "override_rate"]


def episode_metrics(logs: dict, n: int, T: int) -> dict:
    s = np.array(logs["sla"], dtype=float)
    outage = s > 0
    runs, run = [], 0
    for o in outage:
        if o: run += 1
        else:
            if run: runs.append(run)
            run = 0
    unresolved = bool(outage[-1])           # a still-open run is right-censored and excluded from MTTR
    return {
        "harm": float(np.sum(logs["harm"])), "bad_actions": float(np.sum(logs["bad"])),
        "gt_bad_actions": float(np.sum(logs["gt_bad"])), "reward_per_step": float(np.mean(logs["reward"])),
        "availability": float(np.mean(1.0 - s / n)), "outage_share": float(np.mean(outage)),
        "mttr": float(np.mean(runs)) if runs else float("nan"), "unresolved": float(unresolved),
        "sla_rate": float(np.mean(s / n)), "down_steps": float(np.sum(logs["down_bad"])),
        "intervention_cost": float(np.sum(logs["churn"])),
    }


def run_episode(env, agent_factory, seed: int) -> dict:
    obs, _ = env.reset(seed=seed)
    agent = agent_factory(env)
    logs = {k: [] for k in ("harm", "bad", "gt_bad", "reward", "sla", "down_bad", "churn")}
    for _ in range(env.T):
        obs, r, term, trunc, info = env.step(agent.act(obs))
        logs["harm"].append(info["harm"]); logs["bad"].append(info["bad"]); logs["gt_bad"].append(info["gt_bad"])
        logs["reward"].append(r); logs["sla"].append(info["sla_count"]); logs["down_bad"].append(info["down_bad"])
        logs["churn"].append(info["churn"])
        if trunc or term: break
    m = episode_metrics(logs, env.n, env.T)
    m["override_rate"] = float(getattr(agent, "override_rate", 0.0))
    return m


def run_agent(env, agent_factory, seeds) -> dict:
    """Mean of each metric over the given episode seeds (MTTR: mean over episodes that have a completed outage)."""
    rows = [run_episode(env, agent_factory, s) for s in seeds]
    out = {k: float(np.nanmean([r[k] for r in rows])) if not all(np.isnan(r[k]) for r in rows) else float("nan") for k in METRICS}
    return out
