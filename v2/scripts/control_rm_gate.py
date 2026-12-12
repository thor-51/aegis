"""Corrected null controls for the detector gate.

The earlier matched-random gate fired on ANY step and substituted the fallback agent, which also takes useful actions
(SCALE_UP on symptomatic services). It therefore improved availability by itself and is not a clean null for a gate that
only ever blocks RESTART/MIGRATE proposals. Here every control fires ONLY on RESTART/MIGRATE proposals, with the same
REALISED override rate as the detector gate (q starts at detector override rate / ungated RM-proposal rate and is re-scaled
once so the realised rate matches, per seed and regime). Agents compared (all share the same trained ensemble and detector):
  ungated             the ensemble as is
  detector_nobr       detector gate, override -> fallback agent            (as in the main study)
  detector_noop       detector gate, override -> NOOP                       (isolates blocking from fallback substitution)
  rm_random_fallback  RM proposals overridden with prob q -> fallback      (matched null for detector_nobr)
  rm_random_noop      RM proposals overridden with prob q -> NOOP          (matched null for detector_noop)
Reading: detector_noop vs rm_random_noop asks "does the detector choose WHICH restarts to block better than chance?"
  PYTHONPATH=. python scripts/control_rm_gate.py --suite persistent --seeds $(seq 0 29) --models models_p --workers 6
"""
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from aegis_v2.agents import ConservativeFallback, NoopAgent
from aegis_v2.ensemble import BootstrappedDQN, EnsembleAgent
from aegis_v2.env import MicroserviceEnvV2, ActionType, N_ACTION_TYPES
from aegis_v2.evalkit import get_detector, EVAL_SEEDS
from aegis_v2.gates import GatedAgent, DetectorTrigger
from aegis_v2.regimes import ALL_REGIMES, SUITES
from aegis_v2.rollout import run_agent
from aegis_v2.stats import boot_ci, signflip_p, holm

RM = (ActionType.RESTART, ActionType.MIGRATE)
KEYS = ["harm", "availability", "outage_share", "reward_per_step", "override_rate"]

class RMRandomTrigger:
    """Fires with probability q, but only on RESTART/MIGRATE proposals."""
    def __init__(self, q, seed=0): self.q, self.rng = q, np.random.default_rng(seed)
    def __call__(self, c): return c["t"] in RM and bool(self.rng.random() < self.q)

class RMCounter:
    """Ungated ensemble that reports the fraction of steps with a RESTART/MIGRATE proposal as `override_rate`."""
    def __init__(self, pol): self.pol, self.n, self.k = pol, 0, 0
    def act(self, obs):
        a = int(self.pol.act(obs)) if hasattr(self.pol, "act") else int(EnsembleAgent(self.pol).act(obs))
        self.n += 1; self.k += int(divmod(a, N_ACTION_TYPES)[1] in RM); return a
    @property
    def override_rate(self): return self.k / self.n if self.n else 0.0

def one(a):
    seed, models, n, regimes, suite = a
    import torch; torch.set_num_threads(1)
    su = SUITES[suite]
    pol = BootstrappedDQN.load(Path(models) / f"bootstrap_seed{seed}.pt"); pol.norm_mode = "range" if suite == "persistent" else "capped"
    det = get_detector(seed, n, models, pol, train_regime=su["train"])
    out = {}
    for reg in regimes:
        env = MicroserviceEnvV2(n, 200, ALL_REGIMES[reg]); fb = lambda e: ConservativeFallback(n, e.topology)
        R = {}
        R["ungated"] = run_agent(env, lambda e: EnsembleAgent(pol), EVAL_SEEDS)
        rm_rate = run_agent(env, lambda e: RMCounter(EnsembleAgent(pol)), EVAL_SEEDS)["override_rate"]
        R["detector_nobr"] = run_agent(env, lambda e: GatedAgent(pol, e.topology, DetectorTrigger(det, 0.5, None), fb(e)), EVAL_SEEDS)
        R["detector_noop"] = run_agent(env, lambda e: GatedAgent(pol, e.topology, DetectorTrigger(det, 0.5, None), NoopAgent()), EVAL_SEEDS)
        for name, d, fbk in (("rm_random_fallback", "detector_nobr", fb), ("rm_random_noop", "detector_noop", lambda e: NoopAgent())):
            q = min(1.0, R[d]["override_rate"] / rm_rate) if rm_rate > 1e-9 else 0.0
            mk = lambda q: run_agent(env, lambda e: GatedAgent(pol, e.topology, RMRandomTrigger(q, 0), fbk(e)), EVAL_SEEDS)
            r1 = mk(q)                                                   # first pass; the random gate changes the trajectory, so re-scale q once
            tgt = R[d]["override_rate"]
            if tgt > 1e-9 and r1["override_rate"] > 1e-9 and abs(r1["override_rate"] - tgt) / tgt > 0.03:
                q = min(1.0, q * tgt / r1["override_rate"]); r1 = mk(q)
            R[name] = r1; R[name]["q"] = q
        R["_rm_proposal_rate"] = rm_rate
        out[reg] = R
    return seed, out

PAIRS = [("detector_nobr", "rm_random_fallback", "detector (->fallback) vs matched RM-only random (->fallback)"),
         ("detector_noop", "rm_random_noop", "detector (->NOOP) vs matched RM-only random (->NOOP)"),
         ("detector_noop", "ungated", "detector (->NOOP) vs ungated"),
         ("detector_nobr", "detector_noop", "fallback substitution effect: detector->fallback vs detector->NOOP")]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="persistent", choices=["legacy", "persistent"]); ap.add_argument("--seeds", type=int, nargs="+", default=list(range(30)))
    ap.add_argument("--models", default="models_p"); ap.add_argument("--n", type=int, default=8); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--regimes", nargs="+", default=None); ap.add_argument("--out", default="results_v3/control_rm_gate.json")
    a = ap.parse_args(); Path(a.out).parent.mkdir(parents=True, exist_ok=True); regimes = a.regimes or SUITES[a.suite]["regimes"]
    with ProcessPoolExecutor(a.workers) as ex: res = dict(ex.map(one, [(s, a.models, a.n, regimes, a.suite) for s in a.seeds]))
    agents = ["ungated", "detector_nobr", "detector_noop", "rm_random_fallback", "rm_random_noop"]; S = {"n_seeds": len(res), "cells": {}, "paired": {}}
    for reg in regimes:
        S["cells"][reg] = {g: {m: boot_ci([res[s][reg][g][m] for s in res]) for m in KEYS} for g in agents}
        print(f"\n=== {reg} ({len(res)} seeds); RM-proposal rate of ungated ensemble {np.mean([res[s][reg]['_rm_proposal_rate'] for s in res]):.3f}")
        print(f"  {'agent':20s}{'harm':>8s}{'avail':>9s}{'reward':>9s}{'override':>10s}")
        for g in agents: c = S["cells"][reg][g]; print(f"  {g:20s}{c['harm']['mean']:8.3f}{c['availability']['mean']:9.4f}{c['reward_per_step']['mean']:9.3f}{c['override_rate']['mean']:10.3f}")
    for x, y, title in PAIRS:
        for m in ("harm", "availability", "reward_per_step"):
            rows = []
            for reg in regimes:
                xs = [res[s][reg][x][m] for s in res]; ys = [res[s][reg][y][m] for s in res]
                rows.append({"regime": reg, "mean_x": float(np.mean(xs)), "mean_y": float(np.mean(ys)), "p": signflip_p(xs, ys)})
            for r, h in zip(rows, holm([r["p"] for r in rows])): r["holm_p"] = h
            S["paired"][f"{x} vs {y} | {m}"] = rows
    for x, y, title in PAIRS:
        print(f"\n--- {title}  (Holm p over regimes)")
        print(f"  {'regime':26s}" + "".join(f"{m:>30s}" for m in ("harm", "availability", "reward")))
        for i, reg in enumerate(regimes):
            cells = []
            for m in ("harm", "availability", "reward_per_step"):
                r = S["paired"][f"{x} vs {y} | {m}"][i]; cells.append(f"{r['mean_x']:.3f} vs {r['mean_y']:.3f} (p={r['holm_p']:.3f})")
            print(f"  {reg:26s}" + "".join(f"{c:>30s}" for c in cells))
    json.dump({"summary": S, "per_seed": res}, open(a.out, "w"), indent=1)
